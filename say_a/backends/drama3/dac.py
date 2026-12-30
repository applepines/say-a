"""Canonical semantic-frame DAC window cursor and exactly-once GPU/CPU decode stage."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional, Tuple

import numpy as np

from ...audio import SAMPLE_RATE
from ..base import CancelToken
from .dac_streaming import StreamingCausalDac, StreamingDacState
from .resources import ResourceManager, _is_cuda_oom

DAC_FRAME_SAMPLES = 2048


@dataclass(frozen=True)
class DacWindow:
    """One immutable causal DAC decode unit with exact context and sample offset."""

    seq: int
    semantic_offset: int      # chronological semantic frame index of first NEW frame
    context_frames: int       # number of leading causal context frames (<= C)
    new_frames: int           # number of new frames to crop & commit (<= W)
    codes: Any                # CPU contiguous int64 [10, context_frames + new_frames]
    is_final_flush: bool = False


class CanonicalDacCursor:
    """Single chronological semantic-frame cursor per request.

    Guarantees partition invariance: pushing identical `[10, F]` semantic codes split at
    1, 4, 44, 48, 49, 50, or arbitrary random chunk boundaries ALWAYS yields the EXACT same
    sequence of `DacWindow(semantic_offset, context_frames, new_frames, codes)`!
    Carries causal context across take boundaries identically to merged offline synthesis.
    """

    def __init__(self, *, window_frames: int, context_frames: int, num_codebooks: int = 10) -> None:
        self.window_frames = max(16, int(window_frames))
        self.context_frames = max(0, int(context_frames))
        self.num_codebooks = int(num_codebooks)
        self._ctx: Optional[np.ndarray] = None        # [C_cb, <= context_frames] int64
        self._pending: Optional[np.ndarray] = None    # [C_cb, < window_frames] int64
        self._semantic_offset: int = 0
        self._seq: int = 0
        self._finished: bool = False

    @property
    def committed_frames(self) -> int:
        return self._semantic_offset

    @staticmethod
    def _to_np_codes(codes: Any, num_cb: int) -> np.ndarray:
        if hasattr(codes, "detach"):
            arr = codes.detach().cpu().numpy()
        else:
            arr = np.asarray(codes)
        arr = np.ascontiguousarray(arr, dtype=np.int64)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.size == 0:
            return np.zeros((num_cb, 0), dtype=np.int64)
        if arr.shape[0] != num_cb and arr.shape[1] == num_cb:
            arr = np.ascontiguousarray(arr.T)
        return arr

    def _emit_one(self, new_slice: np.ndarray, *, is_final: bool) -> DacWindow:
        n_new = int(new_slice.shape[1])
        ctx_n = int(self._ctx.shape[1]) if (self._ctx is not None and self._ctx.shape[1] > 0) else 0
        if ctx_n > 0:
            assert self._ctx is not None
            full = np.ascontiguousarray(np.concatenate((self._ctx, new_slice), axis=1), dtype=np.int64)
        else:
            full = np.ascontiguousarray(new_slice, dtype=np.int64)

        win = DacWindow(
            seq=self._seq,
            semantic_offset=self._semantic_offset,
            context_frames=ctx_n,
            new_frames=n_new,
            codes=full,
            is_final_flush=is_final,
        )
        self._seq += 1
        self._semantic_offset += n_new
        if self.context_frames > 0:
            self._ctx = full[:, -self.context_frames :].copy()
        return win

    def push(self, codes: Any, *, end: bool = False) -> Iterator[DacWindow]:
        """Push chronological `[10, F]` semantic codes and yield all ready exact-W windows."""
        if self._finished:
            return
        arr = self._to_np_codes(codes, self.num_codebooks)
        if arr.shape[1] > 0:
            if self._pending is not None and self._pending.shape[1] > 0:
                self._pending = np.concatenate((self._pending, arr), axis=1)
            else:
                self._pending = arr

        while self._pending is not None and self._pending.shape[1] >= self.window_frames:
            chunk = self._pending[:, : self.window_frames]
            rem = self._pending[:, self.window_frames :]
            self._pending = rem if rem.shape[1] > 0 else None
            yield self._emit_one(chunk, is_final=False)

        if end:
            self._finished = True
            if self._pending is not None and self._pending.shape[1] > 0:
                rem = self._pending
                self._pending = None
                yield self._emit_one(rem, is_final=True)


def run_codec_decode(
    dec_mod: Any,
    *,
    use_decode_only: bool,
    codes_np: np.ndarray,
    device: Any,
    dac_fp16: bool,
    bucket_pad: bool,
    dac_window: int,
    dac_context: int,
) -> np.ndarray:
    """Execute one DAC window forward with optional ROCm causal right-padding + exact crop."""
    import torch
    import torch.nn.functional as F

    sub = torch.from_numpy(codes_np).unsqueeze(0).to(device)
    real_t = int(sub.shape[-1])
    sub_in = sub
    if bucket_pad and getattr(device, "type", "cpu") == "cuda":
        b1 = max(16, int(dac_window))
        b2 = b1 + max(16, int(dac_context))
        target_t = b1 if real_t <= b1 else (b2 if real_t <= b2 else real_t)
        if target_t > real_t:
            sub_in = F.pad(sub, (0, target_t - real_t))
    try:
        with torch.inference_mode():
            if use_decode_only:
                dec_dt = torch.float16 if (dac_fp16 and getattr(device, "type", "cpu") == "cuda") else torch.float32
                wav = dec_mod.decode(sub_in, dec_dt)[:, 0]
            else:
                q = dec_mod.quantizer.decode(sub_in, torch.float32)
                wav = dec_mod.decoder(q)[:, 0]
                del q
            if sub_in is not sub:
                wav = wav[:, : real_t * DAC_FRAME_SAMPLES]
            out = wav[0].float().cpu().numpy().reshape(-1)
            return np.ascontiguousarray(out, dtype=np.float32)
    finally:
        del sub_in, sub


class DacDecodeStage:
    """Exactly-once causal DAC decoder supporting inline GPU or dedicated joined CPU worker lane.

    Invariants:
      - Lazily admits DAC on the FIRST real `DacWindow` (strictly after runner capture!).
      - On verified GPU OOM, transitions `resources.on_decode_oom()` (`CPU_STICKY`), retries ONLY
        the uncommitted window once on CPU FP32, and routes all subsequent windows to the CPU lane!
      - Never moves the codec while the CPU worker lane owns it; `drain()` joins the CPU lane before
        any resource release.
    """

    def __init__(
        self,
        *,
        dec_mod: Any,
        use_decode_only: bool,
        resources: ResourceManager,
        bucket_pad: bool = False,
        on_pcm: Callable[[np.ndarray, DacWindow], None],
        cancel: CancelToken,
        allow_evict_runner: bool = False,
        evict_runner_fn: Optional[Callable[[], None]] = None,
        decode_fn: Optional[Callable[[DacWindow, Any, bool], np.ndarray]] = None,
    ) -> None:
        self._dec_mod = dec_mod
        self._use_decode_only = bool(use_decode_only)
        self._resources = resources
        self._bucket_pad = bool(bucket_pad)
        self._on_pcm = on_pcm
        self._cancel = cancel
        self._allow_evict_runner = bool(allow_evict_runner)
        self._evict_runner_fn = evict_runner_fn
        self._custom_decode_fn = decode_fn

        self._admitted: bool = False
        self._codec_dev: Any = None
        self._dac_fp16_active: bool = False
        self.dac_device: str = "unadmitted"
        self.compute_dtype: str = "fp32"
        self.admit_reason: str = ""
        self.dac_s: float = 0.0
        self.decoded_samples: int = 0
        self.downgrades: List[Tuple[int, str]] = []

        # Enable standard stateful causal streaming DAC (Option A) when placement selects it
        # and the decode-only codec passes strict topology validation; otherwise fall back cleanly.
        self._streamer: Optional[StreamingCausalDac] = None
        self._stream_state: Optional[StreamingDacState] = None
        if (
            self._custom_decode_fn is None
            and self._use_decode_only
            and getattr(self._resources.placement, "dac_mode", "windowed") == "stateful"
            and StreamingCausalDac.supports(self._dec_mod)
        ):
            self._streamer = StreamingCausalDac(self._dec_mod)
        self.dac_mode: str = "stateful" if self._streamer is not None else "windowed"

        # Dedicated single CPU worker lane (2-window bounded queue)
        self._cpu_q: Optional["queue.Queue[Optional[DacWindow]]"] = None
        self._cpu_thread: Optional[threading.Thread] = None
        self._cpu_err: List[BaseException] = []

    def _decode_raw(self, win: DacWindow, device: Any, fp16: bool) -> np.ndarray:
        if self._custom_decode_fn is not None:
            full_wav = self._custom_decode_fn(win, device, fp16)
        else:
            full_wav = run_codec_decode(
                self._dec_mod,
                use_decode_only=self._use_decode_only,
                codes_np=win.codes,
                device=device,
                dac_fp16=fp16,
                bucket_pad=self._bucket_pad,
                dac_window=self._resources.placement.dac_window,
                dac_context=self._resources.placement.dac_context,
            )
        start_s = win.context_frames * DAC_FRAME_SAMPLES
        end_s = (win.context_frames + win.new_frames) * DAC_FRAME_SAMPLES
        cropped = full_wav[start_s:end_s]
        return np.ascontiguousarray(cropped, dtype=np.float32)

    def _decode_window_transactional(
        self,
        win: DacWindow,
        device: Any,
        fp16: bool,
    ) -> Tuple[np.ndarray, Optional[StreamingDacState]]:
        """Decode one window without mutating committed `self._stream_state`."""
        if self._streamer is None:
            return self._decode_raw(win, device, fp16), None

        import torch

        dev = torch.device(device)
        target_dt = torch.float16 if (fp16 and dev.type == "cuda") else torch.float32
        cur_state = self._stream_state
        if cur_state is not None:
            st_t = cur_state.in_conv_hist
            if st_t.device != dev or st_t.dtype != target_dt:
                cur_state = self._streamer.transfer_state(cur_state, dev, target_dt)
        # In stateful mode `win.codes` has context_frames == 0; slice defensively if caller passed context.
        new_codes = win.codes[:, win.context_frames : win.context_frames + win.new_frames]
        pad_to = (
            self._resources.placement.dac_window
            if (self._bucket_pad and dev.type == "cuda" and win.is_final_flush and win.new_frames < self._resources.placement.dac_window)
            else 0
        )
        wav, next_state = self._streamer.decode_chunk(
            new_codes,
            cur_state,
            device=dev,
            dac_fp16=fp16,
            pad_to_frames=pad_to,
        )
        expected_samples = win.new_frames * DAC_FRAME_SAMPLES
        if int(wav.size) != expected_samples:
            raise RuntimeError(f"Stateful DAC sample count mismatch: {wav.size} != {expected_samples}")
        # Never carry artificial right-padded final flush state forward
        return wav, (None if win.is_final_flush else next_state)

    def _start_cpu_lane(self) -> None:
        if self._cpu_thread is not None:
            return
        import torch

        cpu_dev = torch.device("cpu")
        self._cpu_q = queue.Queue(maxsize=2)

        def _cpu_worker() -> None:
            assert self._cpu_q is not None
            try:
                while True:
                    win = self._cpu_q.get()
                    if win is None:
                        break
                    if self._cancel.is_set():
                        continue
                    t0 = time.perf_counter()
                    wav, next_state = self._decode_window_transactional(win, cpu_dev, False)
                    if self._streamer is not None:
                        self._stream_state = next_state
                    self.dac_s += time.perf_counter() - t0
                    self.decoded_samples += int(wav.size)
                    self._on_pcm(wav, win)
            except BaseException as exc:
                self._cpu_err.append(exc)
                self._cancel.cancel("cpu_dac_error")

        self._cpu_thread = threading.Thread(target=_cpu_worker, name="say-a-cpu-dac", daemon=True)
        self._cpu_thread.start()

    def _enqueue_cpu_window(self, win: DacWindow) -> None:
        assert self._cpu_q is not None
        while not self._cancel.is_set():
            if self._cpu_err:
                raise self._cpu_err[0]
            try:
                self._cpu_q.put(win, timeout=0.05)
                return
            except queue.Full:
                continue

    def reset_admission(self) -> None:
        """Reset cached GPU admission after group-boundary staging park (migrates stateful cache to CPU, P1-08)."""
        if self._cpu_thread is not None or self._resources.dac_state == "CPU_STICKY":
            return
        if self._streamer is not None and self._stream_state is not None:
            import torch

            if self._stream_state.in_conv_hist.device.type != "cpu":
                self._stream_state = self._streamer.transfer_state(self._stream_state, torch.device("cpu"), torch.float32)
        self._admitted = False
        self._codec_dev = None
        self._dac_fp16_active = False

    def _ensure_admitted(self, *, allow_evict_runner: Optional[bool] = None) -> None:
        if self._admitted:
            return
        self._admitted = True
        eff_evict = self._allow_evict_runner if allow_evict_runner is None else bool(allow_evict_runner)
        dev, dec = self._resources.admit_for_decode(
            allow_evict_runner=eff_evict,
            evict_runner_fn=self._evict_runner_fn,
        )
        self._codec_dev = dev
        self._dac_fp16_active = (dec.dac_dtype == "fp16_snake32") and (getattr(dev, "type", "cpu") == "cuda")
        self.dac_device = str(dev)
        self.compute_dtype = "fp16_snake32" if self._dac_fp16_active else "fp32"
        self.admit_reason = dec.reason
        if getattr(dev, "type", "cpu") == "cpu":
            self._start_cpu_lane()

    def submit(self, win: DacWindow, *, allow_evict_runner: Optional[bool] = None) -> None:
        """Decode one canonical `DacWindow` inline on GPU or via the dedicated CPU worker lane."""
        if self._cancel.is_set():
            return
        if self._cpu_err:
            raise self._cpu_err[0]
        self._ensure_admitted(allow_evict_runner=allow_evict_runner)

        if self._cpu_thread is not None:
            self._enqueue_cpu_window(win)
            return

        t0 = time.perf_counter()
        try:
            wav, next_state = self._decode_window_transactional(win, self._codec_dev, self._dac_fp16_active)
        except BaseException as exc:
            if getattr(self._codec_dev, "type", "cpu") != "cuda" or not _is_cuda_oom(exc):
                raise
            # Verified GPU OOM: committed `self._stream_state` is untouched; migrate to CPU FP32 and retry ONLY `win`!
            import torch

            if self._streamer is not None and self._stream_state is not None:
                self._stream_state = self._streamer.transfer_state(self._stream_state, torch.device("cpu"), torch.float32)
            self._resources.on_decode_oom()
            self._codec_dev = torch.device("cpu")
            self._dac_fp16_active = False
            self.dac_device = "cpu"
            self.compute_dtype = "fp32"
            self.admit_reason = "cpu_sticky_oom_decode"
            self.downgrades.append((self.decoded_samples, "gpu_decode_oom"))
            # Start CPU lane for this uncommitted window and all subsequent windows
            self._start_cpu_lane()
            self._enqueue_cpu_window(win)
            return

        # Commit state N+1 and publish PCM strictly OUTSIDE OOM retry boundary (no duplicate delivery on callback error!)
        if self._streamer is not None:
            self._stream_state = next_state
        self.dac_s += time.perf_counter() - t0
        self.decoded_samples += int(wav.size)
        self._on_pcm(wav, win)

    def drain(self) -> None:
        """Drain & join the CPU DAC lane (if active), propagate any CPU error, and release state + staged GPU DAC."""
        try:
            if self._cpu_thread is not None and self._cpu_q is not None:
                while True:
                    try:
                        self._cpu_q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        if self._cancel.is_set() or self._cpu_err:
                            try:
                                self._cpu_q.get_nowait()
                            except queue.Empty:
                                pass
                self._cpu_thread.join()
                self._cpu_thread = None
                self._cpu_q = None
            if self._cpu_err:
                raise self._cpu_err[0]
        finally:
            self._stream_state = None
            # Safe to park GPU_STAGED only AFTER CPU lane has completely exited!
            self._resources.release_staged_dac()
