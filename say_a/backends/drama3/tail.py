"""Non-destructive terminal silence policy (default preserve-all PCM, optional EOS trim, opt-in abort)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ...audio import SAMPLE_RATE


@dataclass(frozen=True)
class TailPolicy:
    """Explicit silence handling policy.

    - Default (`trim_eos=False, abort_silence_s=None`): preserves 100% of PCM unchanged.
    - `trim_eos=True`: holds ONLY a bounded contiguous low-energy suffix (`holdback_s`) and trims
      `>= min_dead_s` confirmed dead tail to `keep_tail_s` ONLY on verified `eos` after voice.
    - `abort_silence_s`: explicit opt-in sustained-flatline abort (yields `incomplete/silence_abort`).
    """

    trim_eos: bool = False
    abort_silence_s: Optional[float] = None
    min_dead_s: float = 2.0
    keep_tail_s: float = 0.25
    holdback_s: float = 4.0
    max_leading_dead_s: float = 10.0


@dataclass(frozen=True)
class TailStepResult:
    emit: np.ndarray
    abort: bool = False
    trimmed_samples: int = 0
    partial_trim: bool = False


class TailProcessor:
    """Chunk-boundary-invariant streaming/offline tail processor (50 ms straddling analysis windows)."""

    def __init__(self, policy: Optional[TailPolicy] = None, *, sr: int = SAMPLE_RATE) -> None:
        self.policy = policy or TailPolicy()
        self.sr = max(1, int(sr))
        self._win = max(1, int(0.05 * self.sr))
        self._holdback_cap = max(self._win * 4, int(self.policy.holdback_s * self.sr))
        self.has_voiced: bool = False
        self.voiced_peak_rms: float = 0.0
        self.trailing_dead_s: float = 0.0
        self.leading_dead_s: float = 0.0
        self._active_streak: int = 0
        self.aborted: bool = False
        self.trimmed_samples: int = 0
        self.partial_trim: bool = False
        # Remainder samples (< 50 ms) carried across chunk boundaries for window-invariant RMS analysis
        self._rms_rem = np.zeros((0,), dtype=np.float32)
        # Bounded low-energy suffix held when `trim_eos=True`
        self._held = np.zeros((0,), dtype=np.float32)

    def _dead_thresh(self) -> float:
        if not self.has_voiced:
            return 0.0010
        return min(0.0010, max(0.0003, self.voiced_peak_rms * 0.015))

    def _scan_rms_windows(self, pcm: np.ndarray) -> Tuple[bool, int, int]:
        """Advance straddling 50 ms RMS detector across `pcm`.

        Evaluates `abort_silence_s` deterministically at each 50 ms window boundary so abort
        behavior is strictly chunk-partition-invariant (P2-08).

        Returns `(saw_sustained_activity_in_chunk, last_active_sample_in_chunk, abort_end_in_chunk)`.
        `abort_end_in_chunk == -1` when no abort triggered.
        """
        combined = np.concatenate((self._rms_rem, pcm), axis=0) if self._rms_rem.size > 0 else pcm
        rem_len = int(self._rms_rem.size)
        n_full = int(combined.size) // self._win

        saw_active = False
        last_active_end = -1
        abort_end_in_chunk = -1
        win_dur = float(self._win) / float(self.sr)
        limit_s = float(self.policy.abort_silence_s) if self.policy.abort_silence_s is not None else None
        leading_limit_s = max(limit_s, self.policy.max_leading_dead_s) if limit_s is not None else None

        for i in range(n_full):
            seg = combined[i * self._win : (i + 1) * self._win]
            rms = float(np.sqrt(np.mean(seg * seg)))
            end_in_chunk = min(int(pcm.size), max(0, (i + 1) * self._win - rem_len))

            if rms >= 0.005:
                self.has_voiced = True
                if rms > self.voiced_peak_rms:
                    self.voiced_peak_rms = rms

            if self.has_voiced:
                if rms < self._dead_thresh():
                    self._active_streak = 0
                    self.trailing_dead_s += win_dur
                else:
                    self._active_streak += 1
                    # Require >= 100 ms (2 consecutive windows) or strong voiced energy (>= 0.005)
                    # so stray 50 ms clicks cannot mask a dead flatline!
                    if self._active_streak >= 2 or rms >= 0.005:
                        self.trailing_dead_s = 0.0
                        saw_active = True
                        last_active_end = end_in_chunk
                    else:
                        self.trailing_dead_s += win_dur
            else:
                if rms < 0.0010:
                    self._active_streak = 0
                    self.leading_dead_s += win_dur
                else:
                    self._active_streak += 1
                    if self._active_streak >= 2 or rms >= 0.005:
                        self.leading_dead_s = 0.0
                        saw_active = True
                        last_active_end = end_in_chunk

            if limit_s is not None:
                if (self.has_voiced and (self.trailing_dead_s + 1e-6) >= limit_s) or (
                    not self.has_voiced and leading_limit_s is not None and (self.leading_dead_s + 1e-6) >= leading_limit_s
                ):
                    abort_end_in_chunk = end_in_chunk
                    self._rms_rem = np.zeros((0,), dtype=np.float32)
                    return saw_active, last_active_end, abort_end_in_chunk

        self._rms_rem = combined[n_full * self._win :].copy()
        return saw_active, last_active_end, -1

    def push(self, pcm: np.ndarray) -> TailStepResult:
        """Process one decoded PCM float32 chunk."""
        arr = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        if self.aborted or arr.size == 0:
            return TailStepResult(emit=np.zeros((0,), dtype=np.float32), abort=self.aborted)

        # Fast exact-preservation path: default policy preserves 100% of samples untouched!
        if not self.policy.trim_eos and self.policy.abort_silence_s is None:
            self._scan_rms_windows(arr)
            return TailStepResult(emit=arr, abort=False)

        saw_active, last_active_end, abort_end = self._scan_rms_windows(arr)

        # Opt-in conservative runaway flatline abort (chunk-partition-invariant at window boundary, P2-08)
        if abort_end >= 0:
            self.aborted = True
            if self._held.size > 0:
                self._held = np.zeros((0,), dtype=np.float32)
            if self.policy.trim_eos:
                if last_active_end > 0:
                    keep = min(abort_end, last_active_end + int(self.policy.keep_tail_s * self.sr))
                    out = arr[:keep].copy()
                    fade = min(int(out.size), int(0.015 * self.sr))
                    if fade > 1:
                        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    return TailStepResult(emit=out, abort=True)
                return TailStepResult(emit=np.zeros((0,), dtype=np.float32), abort=True)
            # Non-trimming abort emits deterministically up to the exact triggering 50 ms window boundary
            out = arr[:abort_end].copy()
            return TailStepResult(emit=out, abort=True)

        if not self.policy.trim_eos:
            return TailStepResult(emit=arr, abort=False)

        # Bounded holdback mode (`trim_eos=True`):
        # If voice is active (or resumed inside this chunk!), release all previously held audio unchanged!
        if not self.has_voiced:
            return TailStepResult(emit=arr, abort=False)

        if saw_active and last_active_end >= 0:
            pieces = [self._held, arr[:last_active_end]] if self._held.size > 0 else [arr[:last_active_end]]
            emit_now = np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
            self._held = arr[last_active_end:].copy()
        else:
            emit_now = np.zeros((0,), dtype=np.float32)
            self._held = np.concatenate((self._held, arr), axis=0) if self._held.size > 0 else arr.copy()

        # Never exceed bounded holdback capacity: flush oldest samples and note partial_trim
        if self._held.size > self._holdback_cap:
            overflow = int(self._held.size) - self._holdback_cap
            flushed = self._held[:overflow]
            self._held = self._held[overflow:].copy()
            self.partial_trim = True
            emit_now = np.concatenate((emit_now, flushed), axis=0) if emit_now.size > 0 else flushed

        return TailStepResult(emit=emit_now, abort=False, partial_trim=self.partial_trim)

    def finish(self, *, verified_eos: bool) -> TailStepResult:
        """Flush any held tail on stream end; trim ONLY on verified EOS after voice & verified dead tail (P2-07)."""
        if self._held.size == 0:
            return TailStepResult(
                emit=np.zeros((0,), dtype=np.float32),
                abort=self.aborted,
                trimmed_samples=self.trimmed_samples,
                partial_trim=self.partial_trim,
            )

        held = self._held
        self._held = np.zeros((0,), dtype=np.float32)

        # Evaluate any incomplete trailing analysis window (< 50 ms) before deciding to trim (P2-07).
        residual_voiced = False
        if self._rms_rem.size > 0:
            rem_rms = float(np.sqrt(np.mean(self._rms_rem * self._rms_rem)))
            if rem_rms >= self._dead_thresh() or rem_rms >= 0.005:
                residual_voiced = True
            self._rms_rem = np.zeros((0,), dtype=np.float32)

        if (
            self.policy.trim_eos
            and verified_eos
            and not self.aborted
            and self.has_voiced
            and not residual_voiced
            and (self.trailing_dead_s + 1e-6) >= self.policy.min_dead_s
            and (float(held.size) / float(self.sr)) >= self.policy.min_dead_s
        ):
            keep_n = min(int(held.size), int(self.policy.keep_tail_s * self.sr))
            trimmed = int(held.size) - keep_n
            out = held[:keep_n].copy()
            fade = min(int(out.size), int(0.015 * self.sr))
            if fade > 1:
                out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            self.trimmed_samples += trimmed
            return TailStepResult(
                emit=out,
                abort=False,
                trimmed_samples=self.trimmed_samples,
                partial_trim=self.partial_trim,
            )

        return TailStepResult(
            emit=held,
            abort=self.aborted,
            trimmed_samples=self.trimmed_samples,
            partial_trim=self.partial_trim,
        )
