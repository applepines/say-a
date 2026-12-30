"""Abstract TTS backend interface and request/response/event contracts for Say-A."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple, Union

import numpy as np

from ..hardware import GPUDeviceInfo, RuntimePlan

log = logging.getLogger("say_a.backends.base")

DRAMA3_SPEAKER_MODES = (
    "one take per line",
    "one take per line, hearing the line before",
    "one take per speaker",
    "together",
)

# Default collector safety cap (~15 min @ 44.1 kHz mono float32 ≈ 158 MiB).
DEFAULT_MAX_COLLECT_SAMPLES = 44100 * 900


class CancelToken:
    """Thread-safe cooperative cancellation token (idempotent, first reason wins)."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._reason: str = ""

    def cancel(self, reason: str = "user") -> None:
        with self._lock:
            if not self._ev.is_set():
                self._reason = str(reason or "user")
                self._ev.set()

    def is_set(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._ev.wait(timeout=timeout)

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason


@dataclass
class SpeakerRef:
    speaker_id: int
    audio_path: Optional[str] = None
    transcript: str = ""
    lang: str = "auto"
    audio_bytes: Optional[bytes] = None


@dataclass
class SynthesisRequest:
    script: str
    references: List[SpeakerRef] = field(default_factory=list)
    language: str = "auto"
    temperature: float = 0.9
    top_p: float = 0.9
    top_k: int = 4097
    max_new_tokens: int = 500
    seed: int = 42
    stream: bool = False
    speaker_mode: str = "one take per line"
    voice_guidance: float = 0.0
    batch_size: int = 1
    extra: Dict[str, object] = field(default_factory=dict)


@dataclass
class SynthesisResult:
    sample_rate: int
    audio: np.ndarray
    duration_sec: float
    elapsed_sec: float
    rtf: float
    rt_mult: float
    backend_used: str
    telemetry: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PCM:
    """Immutable, contiguous, finite, nonempty mono float32 audio chunk."""

    seq: int
    offset: int
    sr: int
    audio: np.ndarray

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError(f"PCM.seq must be >= 0 (got {self.seq})")
        if self.offset < 0:
            raise ValueError(f"PCM.offset must be >= 0 (got {self.offset})")
        if self.sr <= 0:
            raise ValueError(f"PCM.sr must be > 0 (got {self.sr})")
        # Always copy into owned contiguous storage before freezing so read-only views
        # backed by a writable parent array can never mutate PCM after validation.
        arr = np.array(self.audio, dtype=np.float32, copy=True, order="C").reshape(-1)
        if arr.size == 0:
            raise ValueError("PCM.audio must be nonempty")
        if not np.all(np.isfinite(arr)):
            raise ValueError("PCM.audio must contain only finite samples")
        arr.setflags(write=False)
        object.__setattr__(self, "audio", arr)


@dataclass(frozen=True)
class Outcome:
    """Single terminal event concluding an `events()` stream."""

    status: Literal["succeeded", "incomplete", "cancelled", "failed"]
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()


BackendEvent = Union[PCM, Outcome]


def collect_events(
    event_iter: Iterator[BackendEvent],
    *,
    default_sr: int = 44100,
    max_samples: int = DEFAULT_MAX_COLLECT_SAMPLES,
) -> Tuple[int, np.ndarray, Outcome]:
    """Drain a `PCM* Outcome EOF` iterator into a single contiguous float32 waveform."""
    chunks: List[np.ndarray] = []
    sr = int(default_sr)
    seen_sr: Optional[int] = None
    expected_seq = 0
    total_samples = 0
    outcome: Optional[Outcome] = None
    try:
        for ev in event_iter:
            if isinstance(ev, PCM):
                if outcome is not None:
                    raise RuntimeError("Protocol violation: PCM emitted after terminal Outcome")
                if ev.seq != expected_seq:
                    raise RuntimeError(
                        f"Protocol violation: non-contiguous PCM seq {ev.seq} != {expected_seq}"
                    )
                if ev.offset != total_samples:
                    raise RuntimeError(
                        f"Protocol violation: non-contiguous PCM offset {ev.offset} != {total_samples}"
                    )
                if seen_sr is not None and int(ev.sr) != seen_sr:
                    raise RuntimeError(
                        f"Protocol violation: PCM sample rate changed mid-stream ({seen_sr} -> {ev.sr})"
                    )
                seen_sr = int(ev.sr)
                sr = seen_sr
                expected_seq += 1
                if total_samples + int(ev.audio.size) > max_samples:
                    raise MemoryError(
                        f"Collected audio exceeds max admitted sample cap ({max_samples} samples)"
                    )
                chunks.append(ev.audio)
                total_samples += int(ev.audio.size)
            elif isinstance(ev, Outcome):
                if outcome is not None:
                    raise RuntimeError("Protocol violation: duplicate terminal Outcome")
                outcome = ev
            else:
                raise TypeError(f"Unexpected backend event type: {type(ev).__name__}")
    finally:
        close_fn = getattr(event_iter, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    if outcome is None:
        raise RuntimeError("Protocol violation: event stream ended without terminal Outcome")

    if not chunks:
        audio = np.zeros((0,), dtype=np.float32)
    elif len(chunks) == 1:
        audio = chunks[0].copy()
    else:
        audio = np.concatenate(chunks, axis=0)
    return sr, audio, outcome


def events_to_tuples(
    event_iter: Iterator[BackendEvent],
    *,
    backend_name: str = "backend",
    default_sr: int = 44100,
) -> Iterator[Tuple[int, np.ndarray, Dict[str, object]]]:
    """Adapt a `PCM* Outcome EOF` stream into legacy `(sr, chunk, meta)` tuples without delaying first audio."""
    t0 = time.perf_counter()
    sr = int(default_sr)
    total_samples = 0
    chunk_idx = 0
    outcome: Optional[Outcome] = None
    try:
        for ev in event_iter:
            if isinstance(ev, PCM):
                sr = int(ev.sr)
                total_samples += int(ev.audio.size)
                el_s = max(1e-6, time.perf_counter() - t0)
                dur_s = total_samples / float(sr)
                meta: Dict[str, object] = {
                    "chunk_idx": chunk_idx,
                    "is_final": False,
                    "duration_s": round(dur_s, 3),
                    "elapsed_s": round(el_s, 3),
                    "rt_mult": round(dur_s / el_s, 3),
                    "backend": backend_name,
                }
                chunk_idx += 1
                yield sr, np.array(ev.audio, dtype=np.float32, copy=True), meta
            elif isinstance(ev, Outcome):
                outcome = ev
                break
    finally:
        close_fn = getattr(event_iter, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    if outcome is None:
        raise RuntimeError("Backend event stream ended without terminal Outcome")
    if outcome.status == "failed":
        raise RuntimeError(outcome.reason or "Synthesis failed")

    el_s = max(1e-6, float(outcome.metrics.get("elapsed_s") or (time.perf_counter() - t0)))
    dur_s = total_samples / float(max(sr, 1))
    final_meta: Dict[str, object] = dict(outcome.metrics)
    final_meta.update(
        {
            "chunk_idx": chunk_idx,
            "is_final": True,
            "status": outcome.status,
            "termination_reason": outcome.reason,
            "warnings": list(outcome.warnings),
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(el_s, 3),
            "rt_mult": round(dur_s / el_s, 3),
            "backend": backend_name,
        }
    )
    yield sr, np.zeros((0,), dtype=np.float32), final_meta


class BaseTTSBackend:
    name: str = "base"
    license_tag: str = "CC-BY-NC-SA-4.0"
    supports_streaming: bool = False

    def __init__(self) -> None:
        self.loaded: bool = False
        self.model_path: str = ""
        self.device: Optional[GPUDeviceInfo] = None
        self.plan: Optional[RuntimePlan] = None

    def load(
        self,
        model_path: str,
        device: GPUDeviceInfo,
        plan: RuntimePlan,
        extra: Optional[dict] = None,
    ) -> str:
        self.model_path = model_path
        self.device = device
        self.plan = plan
        self.loaded = True
        return f"[{self.name}] loaded on {plan.device_label}"

    def unload(self) -> None:
        self.loaded = False

    def memory_info(self) -> Dict[str, Any]:
        """Return optional backend-specific VRAM/placement/cache telemetry."""
        return {}

    def clear_caches(
        self,
        *,
        clear_prefix: bool = True,
        clear_refs: bool = True,
        release_runner: bool = True,
    ) -> Dict[str, Any]:
        """Reclaim optional transient caches/buffers without unloading the model."""
        _ = (clear_prefix, clear_refs, release_runner)
        return {"cleared": False}

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        raise NotImplementedError

    def synthesize_stream(self, req: SynthesisRequest) -> Iterator[Tuple[int, np.ndarray, Dict[str, object]]]:
        """Default streaming fallback: slices full synthesis into 0.5 s frames."""
        res = self.synthesize(req)
        step = max(1, int(res.sample_rate * 0.5))
        for start in range(0, len(res.audio), step):
            chunk = res.audio[start : start + step]
            yield res.sample_rate, chunk, {
                "chunk_idx": start // step,
                "duration_s": round(min(len(res.audio), start + step) / float(res.sample_rate), 2),
                "rt_mult": res.rt_mult,
                "backend": res.backend_used,
            }

    def events(
        self,
        req: SynthesisRequest,
        *,
        cancel: Optional[CancelToken] = None,
    ) -> Iterator[BackendEvent]:
        """Legacy adapter emitting `PCM* Outcome EOF` without mutually recursing with `synthesize_stream`."""
        tok = cancel or CancelToken()
        t0 = time.perf_counter()
        seq = 0
        offset = 0
        first_pcm_s: Optional[float] = None
        last_meta: Dict[str, Any] = {}

        if tok.is_set():
            yield Outcome(
                status="cancelled",
                reason=tok.reason or "cancelled",
                metrics={"elapsed_s": 0.0, "emitted_samples": 0, "delivery": "cancelled"},
            )
            return

        has_custom_stream = type(self).synthesize_stream is not BaseTTSBackend.synthesize_stream
        if req.stream and has_custom_stream:
            gen = self.synthesize_stream(req)
            try:
                for sr, chunk, meta in gen:
                    if meta:
                        last_meta = dict(meta)
                    if tok.is_set():
                        yield Outcome(
                            status="cancelled",
                            reason=tok.reason or "cancelled",
                            metrics={
                                **last_meta,
                                "elapsed_s": time.perf_counter() - t0,
                                "first_pcm_s": first_pcm_s,
                                "emitted_samples": offset,
                                "delivery": "incremental",
                            },
                        )
                        return
                    if chunk is None:
                        continue
                    arr = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    if first_pcm_s is None:
                        first_pcm_s = time.perf_counter() - t0
                    pcm = PCM(seq=seq, offset=offset, sr=int(sr), audio=arr)
                    seq += 1
                    offset += int(pcm.audio.size)
                    yield pcm
            except GeneratorExit:
                raise
            except ValueError as ve:
                yield Outcome(
                    status="failed",
                    reason=str(ve),
                    metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset, "error_kind": "value"},
                )
                return
            except Exception as exc:
                log.exception("Backend %s streaming events() failed", self.name)
                yield Outcome(
                    status="failed",
                    reason=f"Synthesis failed ({type(exc).__name__})",
                    metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset, "error_kind": "internal"},
                )
                return
            finally:
                close_fn = getattr(gen, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

            status: Literal["succeeded", "incomplete", "cancelled", "failed"] = "succeeded"
            reason = str(last_meta.get("termination_reason") or "eos")
            if bool(last_meta.get("silence_auto_stopped", False)):
                status = "incomplete"
                reason = "silence_abort"
            yield Outcome(
                status=status,
                reason=reason,
                metrics={
                    **last_meta,
                    "elapsed_s": time.perf_counter() - t0,
                    "first_pcm_s": first_pcm_s,
                    "emitted_samples": offset,
                    "delivery": "incremental",
                },
            )
            return

        # Buffered offline path (never calls BaseTTSBackend.synthesize_stream)
        try:
            res = self.synthesize(req)
        except ValueError as ve:
            yield Outcome(
                status="failed",
                reason=str(ve),
                metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": 0, "error_kind": "value"},
            )
            return
        except Exception as exc:
            log.exception("Backend %s offline events() failed", self.name)
            yield Outcome(
                status="failed",
                reason=f"Synthesis failed ({type(exc).__name__})",
                metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": 0, "error_kind": "internal"},
            )
            return

        if tok.is_set():
            yield Outcome(
                status="cancelled",
                reason=tok.reason or "cancelled",
                metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": 0, "delivery": "buffered"},
            )
            return

        arr = np.ascontiguousarray(res.audio, dtype=np.float32).reshape(-1) if res.audio is not None else np.zeros((0,), dtype=np.float32)
        if arr.size > 0:
            first_pcm_s = time.perf_counter() - t0
            pcm = PCM(seq=0, offset=0, sr=int(res.sample_rate), audio=arr)
            offset = int(pcm.audio.size)
            yield pcm

        yield Outcome(
            status="succeeded",
            reason="eos",
            metrics={
                **(res.telemetry if isinstance(res.telemetry, dict) else {}),
                "elapsed_s": float(res.elapsed_sec or (time.perf_counter() - t0)),
                "duration_s": float(res.duration_sec),
                "rtf": float(res.rtf),
                "rt_mult": float(res.rt_mult),
                "backend_used": res.backend_used,
                "first_pcm_s": first_pcm_s,
                "emitted_samples": offset,
                "delivery": "buffered",
            },
        )
