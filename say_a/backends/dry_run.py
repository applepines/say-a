"""Deterministic zero-GPU dry-run synthesizer for offline UI/API/CI verification."""
from __future__ import annotations

import time
import numpy as np

from ..audio import SAMPLE_RATE
from .base import BaseTTSBackend, SynthesisRequest, SynthesisResult


class DryRunBackend(BaseTTSBackend):
    name = "dry_run"
    license_tag = "CC-BY-NC-SA-4.0"

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        t0 = time.perf_counter()
        dur = min(3.0, max(0.8, len(req.script) * 0.04))
        t = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False, dtype=np.float32)
        env = np.minimum(1.0, np.minimum(t * 20.0, (dur - t) * 20.0))
        audio = (0.15 * env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        elapsed = time.perf_counter() - t0
        return SynthesisResult(
            sample_rate=SAMPLE_RATE, audio=audio, duration_sec=round(dur, 2),
            elapsed_sec=round(elapsed, 4), rtf=round(elapsed / dur, 4),
            rt_mult=round(dur / max(elapsed, 1e-4), 1), backend_used="dry_run",
        )
