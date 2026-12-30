"""OpenAI-compatible HTTP TTS backend (vLLM-Omni / SGLang-Omni / Irodori HTTP server)."""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

from ..audio import SAMPLE_RATE, read_wav_bytes
from ..hardware import GPUDeviceInfo, RuntimePlan
from .base import BaseTTSBackend, SynthesisRequest, SynthesisResult


class HttpOmniBackend(BaseTTSBackend):
    name = "http_omni"
    license_tag = "CC-BY-NC-SA-4.0"

    def __init__(self) -> None:
        super().__init__()
        self.endpoint: str = "http://127.0.0.1:8000"

    def load(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        super().load(model_path, device, plan, extra)
        self.endpoint = str((extra or {}).get("endpoint") or "http://127.0.0.1:8000").rstrip("/")
        return f"[Say-A · HTTP Omni] 엔드포인트 연결: {self.endpoint}"

    def _payload(self, req: SynthesisRequest, stream: bool) -> bytes:
        body: Dict[str, object] = {
            "model": self.model_path or "say-a-default",
            "input": req.script,
            "response_format": "wav",
            "stream": stream,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "seed": req.seed,
        }
        ref_paths = [r.audio_path for r in req.references if r.audio_path]
        irodori_opts: Dict[str, object] = {}
        if isinstance(req.extra, dict) and isinstance(req.extra.get("irodori"), dict):
            irodori_opts.update(req.extra["irodori"])  # type: ignore[arg-type]
        if len(ref_paths) == 1 and "ref_wav" not in irodori_opts:
            irodori_opts["ref_wav"] = ref_paths[0]
        elif len(ref_paths) > 1 and "ref_wavs" not in irodori_opts:
            irodori_opts["ref_wavs"] = ref_paths
        if irodori_opts or "irodori" in (self.model_path or "").lower():
            irodori_opts.setdefault("seed", req.seed)
            body["irodori"] = irodori_opts
        return json.dumps(body).encode("utf-8")

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        t0 = time.perf_counter()
        http_req = urllib.request.Request(
            f"{self.endpoint}/v1/audio/speech",
            data=self._payload(req, False),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=180) as resp:
            raw = resp.read()
        audio, sr = read_wav_bytes(raw)
        elapsed = time.perf_counter() - t0
        dur = len(audio) / float(sr)
        rtf = elapsed / max(dur, 1e-6)
        return SynthesisResult(
            sample_rate=sr, audio=audio, duration_sec=round(dur, 2),
            elapsed_sec=round(elapsed, 2), rtf=round(rtf, 3),
            rt_mult=round(1.0 / max(rtf, 1e-6), 2), backend_used="http_omni",
        )

    def synthesize_stream(self, req: SynthesisRequest) -> Iterator[Tuple[int, np.ndarray, Dict[str, object]]]:
        http_req = urllib.request.Request(
            f"{self.endpoint}/v1/audio/speech",
            data=self._payload(req, True),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        total_samples = 0
        header_skipped = False
        carry = b""
        with urllib.request.urlopen(http_req, timeout=180) as resp:
            while True:
                buf = resp.read(32768)
                if not buf:
                    break
                carry += buf
                if not header_skipped:
                    if len(carry) < 44:
                        continue
                    carry = carry[44:] if carry[:4] == b"RIFF" else carry
                    header_skipped = True
                usable = len(carry) - (len(carry) % 2)
                if usable <= 0:
                    continue
                pcm = np.frombuffer(carry[:usable], dtype="<i2").astype(np.float32) / 32767.0
                carry = carry[usable:]
                total_samples += len(pcm)
                dur = total_samples / float(SAMPLE_RATE)
                elapsed = max(time.perf_counter() - t0, 1e-6)
                yield SAMPLE_RATE, pcm, {
                    "duration_s": round(dur, 2),
                    "rt_mult": round(dur / elapsed, 2),
                    "backend": "http_omni",
                }
