"""MIT-compatible GPT-SoVITS (`api_v2.py` POST /tts) HTTP bridge adapter.
Endpoint URL is strictly admin-configured via server CLI/env (never from web clients) to prevent SSRF.
"""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Dict, Optional

from ..audio import read_wav_bytes
from ..hardware import GPUDeviceInfo, RuntimePlan
from .base import BaseTTSBackend, SynthesisRequest, SynthesisResult


def _detect_lang(text: str, hint: str = "auto") -> str:
    if hint and hint != "auto":
        return hint
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            return "ko"
        if (0x3040 <= code <= 0x30FF) or (0x4E00 <= code <= 0x9FFF):
            return "ja"
    return "en"


class GPTSoVITSHttpBackend(BaseTTSBackend):
    name = "gptsovits_http"
    license_tag = "CC-BY-NC-SA-4.0 (MIT upstream api_v2)"

    def __init__(self) -> None:
        super().__init__()
        self.endpoint: str = "http://127.0.0.1:9880"

    def load(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        super().load(model_path, device, plan, extra)
        self.endpoint = str((extra or {}).get("gptsovits_url") or "http://127.0.0.1:9880").rstrip("/")
        return f"[Say-A · GPT-SoVITS HTTP] 엔드포인트 연결: {self.endpoint}"

    def build_payload(self, req: SynthesisRequest) -> Dict[str, object]:
        ref_path = ""
        ref_text = ""
        ref_lang = "auto"
        for r in req.references:
            if r.audio_path:
                ref_path = r.audio_path
                ref_text = r.transcript.strip()
                ref_lang = _detect_lang(ref_text, r.lang) if ref_text else "auto"
                break
        return {
            "text": req.script,
            "text_lang": _detect_lang(req.script, req.language),
            "ref_audio_path": ref_path,
            "prompt_text": ref_text,
            "prompt_lang": ref_lang,
            "top_k": max(1, min(100, int(req.top_k if req.top_k <= 100 else 15))),
            "top_p": float(req.top_p),
            "temperature": float(req.temperature),
            "seed": int(req.seed),
            "media_type": "wav",
            "streaming_mode": False,
        }

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        t0 = time.perf_counter()
        payload = self.build_payload(req)
        if not payload["ref_audio_path"]:
            raise RuntimeError("GPT-SoVITS는 참조 음성(ref)이 필요합니다. 내장 샘플 또는 WAV 파일을 지정해 주세요.")
        body = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.endpoint}/tts",
            data=body,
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
            sample_rate=sr,
            audio=audio,
            duration_sec=round(dur, 2),
            elapsed_sec=round(elapsed, 2),
            rtf=round(rtf, 3),
            rt_mult=round(1.0 / max(rtf, 1e-6), 2),
            backend_used="gptsovits_http",
            telemetry={"endpoint": self.endpoint, "text_lang": payload["text_lang"]},
        )
