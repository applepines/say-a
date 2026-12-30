"""Async job bridge, off-loop event runner, guaranteed ASGI cleanup, and stateful WireEncoder."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
from typing import Any, AsyncIterator, Callable, Optional, Tuple

import numpy as np
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from ..audio import (
    AUDIO_MEDIA_TYPES,
    StreamingFfmpegPipe,
    StreamingResampler,
    apply_prosody,
    encode_audio_bytes,
    ensure_ffmpeg_on_path,
    float32_to_pcm16_bytes,
    make_streaming_wav_header,
)
from ..backends.base import (
    BackendEvent,
    BaseTTSBackend,
    CancelToken,
    Outcome,
    PCM,
    SynthesisRequest,
    collect_events,
)
from .state import ServerState

log = logging.getLogger("say_a.server.jobs")

# Dedicated bounded pool for blocking audio encoding/resampling, completely isolated from
# the default asyncio executor and synthesis threads (P1-13).
_ENCODE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="say-a-encode")


class WireEncoder:
    """Stateful streaming audio transform + wire framing encoder shared by HTTP REST and WS /v1/tts/live.

    Maintains ONE continuous resampler and (when compressed or time-stretched) ONE persistent FFmpeg
    pipe per response/session so MP3/Opus headers and resampling phase remain continuous across chunks.
    """

    def __init__(
        self,
        *,
        fmt: str = "wav",
        target_sample_rate: Optional[int] = None,
        mp3_bitrate: int = 128,
        opus_bitrate: int = -1000,
        speed: float = 1.0,
        volume_db: float = 0.0,
    ) -> None:
        fmt_l = (fmt or "wav").lower().strip()
        if fmt_l not in AUDIO_MEDIA_TYPES:
            raise ValueError(f"Unsupported audio format: {fmt!r}")
        self.fmt = fmt_l
        self.media_type = AUDIO_MEDIA_TYPES[fmt_l]
        self.target_sample_rate = int(target_sample_rate) if target_sample_rate else None
        self.mp3_bitrate = int(mp3_bitrate)
        self.opus_bitrate = int(opus_bitrate)
        self.speed = float(speed)
        self.volume_db = float(volume_db)
        self.wav_header_sent = False
        self.out_sr: int = int(target_sample_rate or (48000 if fmt_l == "opus" else 44100))
        self._lock = threading.Lock()
        self._src_sr: Optional[int] = None
        self._resampler: Optional[StreamingResampler] = None
        self._ff_pipe: Optional[StreamingFfmpegPipe] = None
        self._finalized = False

    def _apply_volume(self, audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        vol = float(self.volume_db)
        if arr.size > 0 and abs(vol) > 1e-3:
            vol = min(20.0, max(-20.0, vol))
            gain = float(10.0 ** (vol / 20.0))
            return np.clip(arr * gain, -1.0, 1.0).astype(np.float32, copy=False)
        return arr

    def _ensure_pipeline_locked(self, src_sr: int) -> None:
        if self._src_sr is not None:
            if int(src_sr) != self._src_sr:
                raise ValueError(f"WireEncoder sample rate changed mid-stream ({self._src_sr} -> {src_sr})")
            return
        self._src_sr = int(src_sr)
        dst_sr = self.target_sample_rate if self.target_sample_rate else (48000 if self.fmt == "opus" else self._src_sr)
        self.out_sr = int(dst_sr)
        needs_speed = abs(self.speed - 1.0) > 1e-3
        use_ffmpeg = self.fmt in ("mp3", "opus") or (needs_speed and ensure_ffmpeg_on_path() is not None)
        if use_ffmpeg:
            self._ff_pipe = StreamingFfmpegPipe(
                src_sr=self._src_sr,
                out_sr=self.out_sr,
                fmt=self.fmt,
                mp3_bitrate=self.mp3_bitrate,
                opus_bitrate=self.opus_bitrate,
                speed=self.speed,
            )
        else:
            self._resampler = StreamingResampler(self._src_sr, self.out_sr)

    def _wrap_wav_if_needed(self, payload: bytes) -> bytes:
        if self.fmt == "wav" and not self.wav_header_sent:
            self.wav_header_sent = True
            return make_streaming_wav_header(sample_rate=self.out_sr) + payload
        return payload

    def push(self, pcm: PCM) -> bytes:
        with self._lock:
            if self._finalized:
                raise RuntimeError("WireEncoder already finalized")
            self._ensure_pipeline_locked(pcm.sr)
            adj = self._apply_volume(pcm.audio)
            if self._ff_pipe is not None:
                raw = self._ff_pipe.push(adj)
                if not raw:
                    return b""
                return self._wrap_wav_if_needed(raw)
            # Pure-Python path (wav/pcm without ffmpeg tempo, or ffmpeg unavailable fallback)
            if abs(self.speed - 1.0) > 1e-3:
                adj = apply_prosody(adj, pcm.sr, speed=self.speed, volume_db=0.0)
            assert self._resampler is not None
            rs = self._resampler.push(adj)
            if rs.size == 0:
                return b""
            pcm_b = float32_to_pcm16_bytes(rs)
            return self._wrap_wav_if_needed(pcm_b)

    def finalize(self) -> bytes:
        with self._lock:
            if self._finalized:
                return b""
            self._finalized = True
            if self._ff_pipe is not None:
                pipe = self._ff_pipe
                self._ff_pipe = None
                tail = pipe.finalize()
                if not tail:
                    return b""
                return self._wrap_wav_if_needed(tail)
            if self._resampler is not None:
                tail_arr = self._resampler.finalize()
                if tail_arr.size > 0:
                    return self._wrap_wav_if_needed(float32_to_pcm16_bytes(tail_arr))
            return b""

    def close(self) -> None:
        with self._lock:
            self._finalized = True
            if self._ff_pipe is not None:
                pipe = self._ff_pipe
                self._ff_pipe = None
                pipe.close()

    async def push_async(self, pcm: PCM) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_ENCODE_EXECUTOR, self.push, pcm)

    async def finalize_async(self) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_ENCODE_EXECUTOR, self.finalize)

    async def close_async(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_ENCODE_EXECUTOR, self.close)

    def encode_full(self, sr: int, audio: np.ndarray) -> Tuple[bytes, str, int]:
        return encode_audio_bytes(
            audio,
            sr,
            fmt=self.fmt,
            mp3_bitrate=self.mp3_bitrate,
            opus_bitrate=self.opus_bitrate,
            target_sample_rate=self.target_sample_rate,
            speed=self.speed,
            volume_db=self.volume_db,
        )

    async def encode_full_async(self, sr: int, audio: np.ndarray) -> Tuple[bytes, str, int]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_ENCODE_EXECUTOR, self.encode_full, sr, audio)


def ensure_ready_backend(state: ServerState, backend: Any) -> None:
    """Refuse HTTP 200 synthetic dry_run audio unless explicitly enabled in ServerConfig."""
    if not getattr(backend, "loaded", False):
        raise HTTPException(status_code=503, detail="Speech backend is not loaded yet.")
    if getattr(backend, "name", "") == "dry_run" and not getattr(state.cfg, "allow_dry_run_api", False):
        raise HTTPException(
            status_code=503,
            detail="No speech engine loaded (currently in dry_run standby). Load a model first.",
        )


def _acquire_state_lease(
    state: Any,
    timeout: float,
    expected_gen: Optional[int] = None,
    cancel_ev: Optional[threading.Event] = None,
) -> Optional[Tuple[BaseTTSBackend, int]]:
    if hasattr(state, "acquire_backend_lease"):
        try:
            return state.acquire_backend_lease(
                timeout=timeout,
                expected_gen=expected_gen,
                cancel_ev=cancel_ev,
            )
        except TypeError:
            try:
                return state.acquire_backend_lease(timeout=timeout, expected_gen=expected_gen)
            except TypeError:
                return state.acquire_backend_lease(timeout=timeout)
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if cancel_ev is not None and cancel_ev.is_set():
            return None
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return None
        wait_s = min(rem, 0.05) if cancel_ev is not None else rem
        if state.sem.acquire(timeout=wait_s):
            if cancel_ev is not None and cancel_ev.is_set():
                state.sem.release()
                return None
            return (state.backend, 0)


def _release_state_lease(state: Any) -> None:
    if hasattr(state, "release_backend_lease"):
        state.release_backend_lease()
    else:
        state.sem.release()


class OwnedStreamingResponse(StreamingResponse):
    """StreamingResponse guaranteeing cleanup even if ASGI never starts iterating the body."""

    def __init__(
        self,
        content: Any,
        *,
        on_close: Callable[[], Any],
        cancel_token: Optional[CancelToken] = None,
        on_abandon: Optional[Callable[[str], None]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close
        self._cancel_token = cancel_token
        self._on_abandon = on_abandon
        self._closed = False

    async def _run_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        res = self._on_close()
        if asyncio.iscoroutine(res):
            await res

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        async def _monitored_receive() -> Any:
            msg = await receive()
            if msg.get("type") == "http.disconnect":
                if self._on_abandon is not None:
                    self._on_abandon("disconnect")
                elif self._cancel_token is not None:
                    self._cancel_token.cancel("disconnect")
            return msg

        try:
            await super().__call__(scope, _monitored_receive, send)
        finally:
            if self._on_abandon is not None:
                self._on_abandon("response_closed")
            elif self._cancel_token is not None:
                self._cancel_token.cancel("response_closed")
            await self._run_close()


class StreamJob:
    """Off-loop synthesis job streaming `PCM* Outcome EOF` into an asyncio consumer.

    Invariants:
      - Reserves 2 dedicated physical queue slots exclusively for terminal `Outcome` and `None` EOF
        so backpressure on PCM slots NEVER drops terminal events (P0-01).
      - Separates consumer abandonment (`_abandoned`) from backend `cancel` so internal backend stops
        (e.g. `silence_abort`, `cpu_dac_error`) still drain already-committed PCM and deliver the
        real terminal `Outcome` (P1-01).
    """

    def __init__(
        self,
        state: ServerState,
        backend: BaseTTSBackend,
        generation: int,
        req: SynthesisRequest,
        cancel: CancelToken,
        on_cleanup: Optional[Callable[[], None]] = None,
        queue_capacity: int = 8,
    ) -> None:
        self._state = state
        self.backend = backend
        self.backend_name = backend.name
        self.generation = generation
        self._req = req
        self.cancel = cancel
        self._on_cleanup = on_cleanup
        self._loop = asyncio.get_running_loop()
        self._capacity = max(2, int(queue_capacity))
        # Physical queue capacity reserves 2 extra slots exclusively for Outcome + EOF sentinel.
        self._queue: asyncio.Queue[Optional[BackendEvent]] = asyncio.Queue(maxsize=self._capacity + 2)
        self._put_cond = threading.Condition()
        self._pcm_in_flight = 0
        self._abandoned = threading.Event()
        self._done_ev = threading.Event()
        self._cleanup_lock = threading.Lock()
        self._cleaned = False
        self._started = False
        self._worker: Optional[threading.Thread] = None

    def abandon(self, reason: str = "consumer_closed") -> None:
        """Signal explicit consumer abandonment (HTTP disconnect / WS close / aclose)."""
        self._abandoned.set()
        self.cancel.cancel(reason)
        with self._put_cond:
            self._put_cond.notify_all()

    def _cleanup_once(self) -> None:
        with self._cleanup_lock:
            if self._cleaned:
                return
            self._cleaned = True
        try:
            _release_state_lease(self._state)
        finally:
            if self._on_cleanup is not None:
                try:
                    self._on_cleanup()
                except Exception:
                    log.exception("StreamJob cleanup callback failed")

    def _enqueue_from_worker(self, item: Optional[BackendEvent], *, terminal: bool = False) -> bool:
        with self._put_cond:
            if not terminal:
                while self._pcm_in_flight >= self._capacity and not self._abandoned.is_set():
                    self._put_cond.wait(timeout=0.05)
                if self._abandoned.is_set():
                    return False
                self._pcm_in_flight += 1

        def _put() -> None:
            try:
                self._queue.put_nowait(item)
            except asyncio.QueueFull:
                if not terminal:
                    with self._put_cond:
                        self._pcm_in_flight = max(0, self._pcm_in_flight - 1)
                        self._put_cond.notify_all()
                else:
                    log.error("Protocol error: terminal event overflowed reserved queue slots")
                    raise RuntimeError("Protocol error: terminal event overflowed reserved queue slots")

        try:
            self._loop.call_soon_threadsafe(_put)
            return True
        except RuntimeError:
            if not terminal:
                with self._put_cond:
                    self._pcm_in_flight = max(0, self._pcm_in_flight - 1)
                    self._put_cond.notify_all()
            return False

    def _worker_main(self) -> None:
        sent_outcome = False
        ev_iter = None
        try:
            ev_iter = self.backend.events(self._req, cancel=self.cancel)
            for ev in ev_iter:
                if isinstance(ev, Outcome):
                    sent_outcome = True
                    self._enqueue_from_worker(ev, terminal=True)
                    break
                if not self._enqueue_from_worker(ev, terminal=False):
                    break
        except Exception as exc:
            log.exception("Off-loop StreamJob worker failed")
            if not sent_outcome:
                sent_outcome = True
                self._enqueue_from_worker(
                    Outcome(
                        status="failed",
                        reason=f"Internal synthesis error ({type(exc).__name__})",
                        metrics={"error_kind": "internal"},
                    ),
                    terminal=True,
                )
        finally:
            if ev_iter is not None:
                close_fn = getattr(ev_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            if not sent_outcome:
                status = "cancelled" if (self._abandoned.is_set() or self.cancel.is_set()) else "failed"
                reason = (
                    self.cancel.reason
                    if (self._abandoned.is_set() or self.cancel.is_set())
                    else "stream_ended_without_outcome"
                )
                self._enqueue_from_worker(Outcome(status=status, reason=reason), terminal=True)
            # Release backend lease & temp files ONLY AFTER `events()` has completely exited.
            self._cleanup_once()
            self._done_ev.set()
            self._enqueue_from_worker(None, terminal=True)

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._worker = threading.Thread(target=self._worker_main, name="say-a-job-worker", daemon=True)
        self._worker.start()

    async def events(self) -> AsyncIterator[BackendEvent]:
        self.start()
        try:
            while True:
                item = await self._queue.get()
                if isinstance(item, PCM):
                    with self._put_cond:
                        self._pcm_in_flight = max(0, self._pcm_in_flight - 1)
                        self._put_cond.notify_all()
                if item is None:
                    break
                yield item
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        self.abandon("consumer_closed")
        if not self._started:
            self._cleanup_once()
            self._done_ev.set()
            return
        if not self._done_ev.is_set():
            loop = asyncio.get_running_loop()
            done_fut: asyncio.Future[None] = loop.create_future()

            def _waiter() -> None:
                self._done_ev.wait(timeout=10.0)
                try:
                    loop.call_soon_threadsafe(lambda: None if done_fut.done() else done_fut.set_result(None))
                except RuntimeError:
                    pass

            threading.Thread(target=_waiter, name="say-a-job-join", daemon=True).start()
            await asyncio.shield(done_fut)


class JobManager:
    """Coordinates cancellation-safe off-loop lease acquisition, execution, and teardown (P0-02, P1-04)."""

    def __init__(self, state: ServerState) -> None:
        self.state = state

    async def open_stream(
        self,
        req: SynthesisRequest,
        *,
        cancel: Optional[CancelToken] = None,
        timeout: float = 30.0,
        expected_gen: Optional[int] = None,
        on_cleanup: Optional[Callable[[], None]] = None,
        queue_capacity: int = 8,
    ) -> StreamJob:
        tok = cancel or CancelToken()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        abort_ev = threading.Event()
        handoff_lock = threading.Lock()
        caller_cancelled = False
        lease_taken = False
        acquired_lease: Optional[Tuple[BaseTTSBackend, int]] = None
        cleanup_ran = False

        def _cleanup_once() -> None:
            nonlocal cleanup_ran
            with handoff_lock:
                if cleanup_ran:
                    return
                cleanup_ran = True
            if on_cleanup is not None:
                try:
                    on_cleanup()
                except Exception:
                    log.exception("JobManager open_stream cleanup failed")

        def _acquire_worker() -> None:
            nonlocal acquired_lease
            err: Optional[BaseException] = None
            lease: Optional[Tuple[BaseTTSBackend, int]] = None
            try:
                lease = _acquire_state_lease(
                    self.state,
                    timeout=timeout,
                    expected_gen=expected_gen,
                    cancel_ev=abort_ev,
                )
            except BaseException as exc:
                err = exc

            release_now = False
            run_cleanup_now = False
            with handoff_lock:
                if caller_cancelled:
                    if lease is not None:
                        release_now = True
                    run_cleanup_now = True
                else:
                    acquired_lease = lease

            if release_now:
                _release_state_lease(self.state)
            if run_cleanup_now:
                _cleanup_once()
                return

            def _resolve() -> None:
                if fut.done():
                    return
                if err is not None:
                    fut.set_exception(err)
                else:
                    fut.set_result(lease)

            try:
                loop.call_soon_threadsafe(_resolve)
            except RuntimeError:
                # Event loop closed before delivery; release immediately.
                with handoff_lock:
                    if not lease_taken and acquired_lease is not None:
                        acquired_lease = None
                        release_now = True
                if release_now:
                    _release_state_lease(self.state)
                _cleanup_once()

        threading.Thread(target=_acquire_worker, name="say-a-lease-acq", daemon=True).start()

        try:
            lease = await fut
        except BaseException as exc:
            release_now = False
            with handoff_lock:
                caller_cancelled = True
                abort_ev.set()
                if not lease_taken and acquired_lease is not None:
                    acquired_lease = None
                    release_now = True
            if release_now:
                _release_state_lease(self.state)
            _cleanup_once()
            if isinstance(exc, RuntimeError):
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            raise

        with handoff_lock:
            lease_taken = True
            acquired_lease = None

        if lease is None:
            _cleanup_once()
            raise HTTPException(status_code=429, detail="Server busy: max concurrent synthesis slots occupied.")

        backend, gen = lease
        try:
            ensure_ready_backend(self.state, backend)
        except Exception:
            _release_state_lease(self.state)
            _cleanup_once()
            raise

        return StreamJob(
            state=self.state,
            backend=backend,
            generation=gen,
            req=req,
            cancel=tok,
            on_cleanup=_cleanup_once,
            queue_capacity=queue_capacity,
        )

    async def run_offline(
        self,
        req: SynthesisRequest,
        *,
        cancel: Optional[CancelToken] = None,
        timeout: float = 30.0,
        expected_gen: Optional[int] = None,
        on_cleanup: Optional[Callable[[], None]] = None,
    ) -> Tuple[BaseTTSBackend, int, np.ndarray, Outcome]:
        """Run acquisition + synthesis + release in ONE dedicated thread (no default-executor starvation)."""
        tok = cancel or CancelToken()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        abort_ev = threading.Event()
        cleanup_lock = threading.Lock()
        cleanup_ran = False

        def _cleanup_once() -> None:
            nonlocal cleanup_ran
            with cleanup_lock:
                if cleanup_ran:
                    return
                cleanup_ran = True
            if on_cleanup is not None:
                try:
                    on_cleanup()
                except Exception:
                    log.exception("JobManager run_offline cleanup failed")

        def _transactional_worker() -> None:
            lease: Optional[Tuple[BaseTTSBackend, int]] = None
            result: Optional[Tuple[BaseTTSBackend, int, np.ndarray, Outcome]] = None
            err: Optional[BaseException] = None
            try:
                try:
                    lease = _acquire_state_lease(
                        self.state,
                        timeout=timeout,
                        expected_gen=expected_gen,
                        cancel_ev=abort_ev,
                    )
                except RuntimeError as exc:
                    err = HTTPException(status_code=409, detail=str(exc))
                    return
                if lease is None:
                    if abort_ev.is_set() or tok.is_set():
                        err = asyncio.CancelledError()
                    else:
                        err = HTTPException(
                            status_code=429,
                            detail="Server busy: max concurrent synthesis slots occupied.",
                        )
                    return

                backend, _gen = lease
                if abort_ev.is_set() or tok.is_set():
                    err = asyncio.CancelledError()
                    return

                ensure_ready_backend(self.state, backend)
                t0 = time.perf_counter()
                sr, audio, outcome = collect_events(backend.events(req, cancel=tok))
                if "elapsed_s" not in outcome.metrics:
                    metrics = dict(outcome.metrics)
                    metrics["elapsed_s"] = time.perf_counter() - t0
                    outcome = Outcome(
                        status=outcome.status,
                        reason=outcome.reason,
                        metrics=metrics,
                        warnings=outcome.warnings,
                    )
                result = (backend, sr, audio, outcome)
            except BaseException as exc:
                err = exc
            finally:
                if lease is not None:
                    _release_state_lease(self.state)
                _cleanup_once()

                def _resolve() -> None:
                    if fut.done():
                        return
                    if err is not None:
                        fut.set_exception(err)
                    else:
                        fut.set_result(result)

                try:
                    loop.call_soon_threadsafe(_resolve)
                except RuntimeError:
                    pass

        threading.Thread(target=_transactional_worker, name="say-a-offline-job", daemon=True).start()

        try:
            return await fut
        except BaseException:
            abort_ev.set()
            tok.cancel("cancelled")
            raise

    async def run_batch(
        self,
        runner: Callable[[BaseTTSBackend, int, CancelToken], Any],
        *,
        cancel: Optional[CancelToken] = None,
        timeout: float = 30.0,
        expected_gen: Optional[int] = None,
        on_cleanup: Optional[Callable[[], None]] = None,
    ) -> Any:
        """Acquire ONE cancellation-safe BackendLease for an entire batch (eliminates P0-02 deadlock & P0-03 leak).

        `runner(backend, generation, cancel_token)` executes on a dedicated worker thread holding the
        single lease; it MUST NOT re-acquire another BackendLease inside the batch.
        """
        tok = cancel or CancelToken()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        abort_ev = threading.Event()
        cleanup_lock = threading.Lock()
        cleanup_ran = False

        def _cleanup_once() -> None:
            nonlocal cleanup_ran
            with cleanup_lock:
                if cleanup_ran:
                    return
                cleanup_ran = True
            if on_cleanup is not None:
                try:
                    on_cleanup()
                except Exception:
                    log.exception("JobManager run_batch cleanup failed")

        def _batch_worker() -> None:
            lease: Optional[Tuple[BaseTTSBackend, int]] = None
            result: Any = None
            err: Optional[BaseException] = None
            try:
                try:
                    lease = _acquire_state_lease(
                        self.state,
                        timeout=timeout,
                        expected_gen=expected_gen,
                        cancel_ev=abort_ev,
                    )
                except RuntimeError as exc:
                    err = HTTPException(status_code=409, detail=str(exc))
                    return
                if lease is None:
                    if abort_ev.is_set() or tok.is_set():
                        err = asyncio.CancelledError()
                    else:
                        err = HTTPException(
                            status_code=429,
                            detail="Server busy: max concurrent synthesis slots occupied.",
                        )
                    return

                backend, gen = lease
                if abort_ev.is_set() or tok.is_set():
                    err = asyncio.CancelledError()
                    return

                ensure_ready_backend(self.state, backend)
                result = runner(backend, gen, tok)
            except BaseException as exc:
                err = exc
            finally:
                if lease is not None:
                    _release_state_lease(self.state)
                _cleanup_once()

                def _resolve() -> None:
                    if fut.done():
                        return
                    if err is not None:
                        fut.set_exception(err)
                    else:
                        fut.set_result(result)

                try:
                    loop.call_soon_threadsafe(_resolve)
                except RuntimeError:
                    pass

        threading.Thread(target=_batch_worker, name="say-a-batch-job", daemon=True).start()

        try:
            return await fut
        except BaseException:
            abort_ev.set()
            tok.cancel("cancelled")
            raise
