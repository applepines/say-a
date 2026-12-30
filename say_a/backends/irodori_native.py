# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
# Licensed under CC BY-NC-SA 4.0 (see repository root LICENSE and NOTICE).
"""First-class native Irodori-TTS backend for Say-A (v5 MeanFlow 4-step / v5 RF 40-step / v4.1).

Supports:
  - HuggingFace checkpoints (e.g. `Aratako/Irodori-TTS-v5-Small-MF`, `Aratako/Irodori-TTS-v5-Small`)
    or local `.safetensors` / `.pt` checkpoint files.
  - Automatic MeanFlow (4-step) vs RF (40-step) sampler selection.
  - Single-reference & multi-reference voice cloning (`ref_wav` / `ref_wavs`).
  - Multi-speaker `<|speaker:N|>` script parsing: automatically maps each speaker tag
    to its matching `SpeakerRef(speaker_id=N)` and joins lines seamlessly.
  - Zero-PyTorch import safety (lazy-imports torch & irodori_tts inside `load()`).
"""
from __future__ import annotations

import gc
import math
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..hardware import GPUDeviceInfo, RuntimePlan
from .base import BaseTTSBackend, SpeakerRef, SynthesisRequest, SynthesisResult

DEFAULT_IRODORI_HF_REPO = "Aratako/Irodori-TTS-v5-Small-MF"
DEFAULT_IRODORI_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
_SPEAKER_TAG_RE = re.compile(r"<\|speaker:([0-9]+)\|>")


def parse_irodori_speaker_segments(script: str) -> List[Tuple[int, str]]:
    """Split optional `<|speaker:N|>` dialogue script into ordered `(speaker_id, text)` turns."""
    text = (script or "").strip()
    if not text:
        return []
    if _SPEAKER_TAG_RE.search(text) is None:
        return [(0, text)]
    parts = _SPEAKER_TAG_RE.split(text)
    segments: List[Tuple[int, str]] = []
    if parts[0].strip():
        segments.append((0, parts[0].strip()))
    for spk_str, body in zip(parts[1::2], parts[2::2]):
        cleaned = body.replace("<|audio_separator|>", " ").strip()
        if cleaned:
            segments.append((int(spk_str), cleaned))
    return segments


class IrodoriNativeBackend(BaseTTSBackend):
    """In-process Irodori-TTS v5/v4.1 backend (MeanFlow 4-step & RF 40-step, multi-ref cloning)."""

    name = "irodori_native"
    license_tag = "CC-BY-NC-SA-4.0"

    def __init__(self) -> None:
        super().__init__()
        self._infer_lock = threading.RLock()
        self._runtime: Any = None
        self._checkpoint_path: str = ""
        self._precision: str = "bf16"
        self._device_str: str = "cpu"

    def load(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        with self._infer_lock:
            return self._load_locked(model_path, device, plan, extra)

    def _load_locked(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        ext = extra or {}

        import torch
        from irodori_tts.inference_runtime import (
            InferenceRuntime,
            RuntimeKey,
            default_runtime_device,
            download_hf_checkpoint,
        )

        # Resolve checkpoint: local file OR HF repo id
        raw_target = str(model_path or ext.get("hf_checkpoint") or os.environ.get("IRODORI_CHECKPOINT") or DEFAULT_IRODORI_HF_REPO).strip()
        cand_path = Path(raw_target).expanduser()
        if cand_path.is_file():
            ckpt_path = str(cand_path)
        else:
            ckpt_path = str(download_hf_checkpoint(raw_target))
        self._checkpoint_path = ckpt_path

        # P1-21 fix: honor explicit GPU index on BOTH NVIDIA CUDA and AMD ROCm (`device.backend == "rocm"`).
        dev_str = str(ext.get("model_device") or "").strip()
        if not dev_str:
            backend_l = str(device.backend).lower() if device else ""
            if device and (backend_l.startswith("cuda") or backend_l == "rocm") and torch.cuda.is_available():
                idx = device.index if (device.index >= 0 and device.index < torch.cuda.device_count()) else 0
                dev_str = f"cuda:{idx}"
            elif device and backend_l == "cpu":
                dev_str = "cpu"
            else:
                dev_str = default_runtime_device()
        self._device_str = dev_str

        prec = str(ext.get("model_precision") or "").strip().lower()
        if not prec:
            if dev_str.startswith("cuda") and torch.cuda.is_available():
                with torch.cuda.device(torch.device(dev_str)):
                    try:
                        bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
                    except TypeError:
                        bf16_ok = bool(torch.cuda.is_bf16_supported())
                prec = "bf16" if bf16_ok else "fp32"
            elif dev_str.startswith("xpu"):
                prec = "bf16"
            else:
                prec = "fp32"
        self._precision = prec

        codec_device = str(ext.get("codec_device") or "").strip()
        if not codec_device:
            free_ok = True
            if dev_str.startswith("cuda") and torch.cuda.is_available():
                try:
                    free_gib = float(torch.cuda.mem_get_info(torch.device(dev_str))[0]) / (1024.0 ** 3)
                    free_ok = free_gib >= 4.0
                except Exception:
                    free_ok = (not device) or (device.vram_gib >= 6.0)
            codec_device = dev_str if (dev_str.startswith("cuda") and free_ok) else "cpu"
        codec_precision = str(ext.get("codec_precision") or ("fp32" if codec_device == "cpu" else prec))
        codec_repo = str(ext.get("codec_repo") or os.environ.get("IRODORI_CODEC_REPO") or DEFAULT_IRODORI_CODEC_REPO)

        t0 = time.perf_counter()
        try:
            self._runtime = InferenceRuntime.from_key(
                RuntimeKey(
                    checkpoint=ckpt_path,
                    model_device=dev_str,
                    codec_repo=codec_repo,
                    model_precision=prec,
                    codec_device=codec_device,
                    codec_precision=codec_precision,
                    codec_deterministic_encode=True,
                    codec_deterministic_decode=True,
                )
            )
            if dev_str.startswith("cuda") and torch.cuda.is_available():
                with torch.cuda.device(torch.device(dev_str)):
                    torch.cuda.empty_cache()

            super().load(ckpt_path, device, plan, extra)
            dt = time.perf_counter() - t0
            return f"[Say-A · Irodori-TTS Native] 로드 완료 ({dt:.1f}s · {Path(ckpt_path).name} · {dev_str}/{prec})"
        except BaseException:
            self._unload_locked()
            raise

    def unload(self) -> None:
        with self._infer_lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        prev_dev = self._device_str
        self._runtime = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                if prev_dev.startswith("cuda"):
                    with torch.cuda.device(torch.device(prev_dev)):
                        torch.cuda.empty_cache()
                else:
                    torch.cuda.empty_cache()
        except Exception:
            pass
        super().unload()

    def _refs_for_speaker(self, references: List[SpeakerRef], speaker_id: int, *, multi_speaker: bool = False) -> List[str]:
        matched = [r.audio_path for r in references if int(r.speaker_id) == speaker_id and r.audio_path and os.path.isfile(r.audio_path)]
        if matched:
            return matched
        # P1-20 fix: NEVER leak speaker 1's reference onto speaker 0 in multi-speaker scripts!
        if speaker_id == 0 and not multi_speaker:
            return [r.audio_path for r in references if r.audio_path and os.path.isfile(r.audio_path)]
        return []

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        with self._infer_lock:
            if not self.loaded or self._runtime is None:
                raise RuntimeError("IrodoriNativeBackend is not loaded.")

            from irodori_tts.inference_runtime import SamplingRequest

            t0 = time.perf_counter()
            ext = req.extra or {}
            # Accept either flat keys or nested ext["irodori"] (P2-10 normalization)
            iro_nested = ext.get("irodori") if isinstance(ext.get("irodori"), dict) else {}
            merged_ext = {**iro_nested, **ext}
            segments = parse_irodori_speaker_segments(req.script)
            if not segments:
                raise ValueError("Empty script for Irodori-TTS synthesis.")

            multi_spk = len({spk_id for spk_id, _ in segments}) > 1
            raw_seed = -1 if req.seed is None else int(req.seed)
            base_seed = secrets.randbelow(2_147_483_647) if raw_seed < 0 else (raw_seed & 0x7FFFFFFF)
            raw_gap = float(merged_ext.get("speaker_gap_s", 0.14))
            gap_s = 0.14 if (not math.isfinite(raw_gap)) else max(0.0, min(5.0, raw_gap))

            pieces: List[np.ndarray] = []
            sr_out = 44100

            for seg_idx, (spk_id, text) in enumerate(segments):
                ref_paths = self._refs_for_speaker(req.references, spk_id, multi_speaker=multi_spk)
                s_kwargs: Dict[str, Any] = {
                    "text": text,
                    "seed": (base_seed + seg_idx) & 0x7FFFFFFF,
                }
                if len(ref_paths) == 1:
                    s_kwargs["ref_wav"] = ref_paths[0]
                elif len(ref_paths) > 1:
                    s_kwargs["ref_wavs"] = ref_paths

                for k in (
                    "num_steps", "seconds", "duration_scale", "min_seconds", "max_seconds",
                    "voice_caption", "style_caption", "cfg_scale_text", "cfg_scale_speaker",
                    "cfg_scale_voice", "cfg_scale_style", "cfg_scale_tag", "trim_tail",
                ):
                    if k in merged_ext and merged_ext[k] is not None:
                        s_kwargs[k] = merged_ext[k]

                res = self._runtime.synthesize(SamplingRequest(**s_kwargs))
                sr_out = int(res.sample_rate)
                wav_t = res.audio
                if hasattr(wav_t, "detach"):
                    wav_np = wav_t.detach().float().cpu().numpy()
                else:
                    wav_np = np.asarray(wav_t, dtype=np.float32)
                if wav_np.ndim > 1:
                    wav_np = wav_np.mean(axis=0) if wav_np.shape[0] <= 4 else wav_np.reshape(-1)
                wav_np = wav_np.astype(np.float32).reshape(-1)
                pieces.append(wav_np)
                if seg_idx + 1 < len(segments) and gap_s > 0.0:
                    pieces.append(np.zeros((int(sr_out * gap_s),), dtype=np.float32))

            audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            elapsed = time.perf_counter() - t0
            dur = len(audio) / float(sr_out)
            rtf = elapsed / max(dur, 1e-6)
            return SynthesisResult(
                sample_rate=sr_out,
                audio=audio,
                duration_sec=round(dur, 2),
                elapsed_sec=round(elapsed, 2),
                rtf=round(rtf, 3),
                rt_mult=round(1.0 / max(rtf, 1e-6), 2),
                backend_used=f"irodori_native:{self._precision}",
                telemetry={
                    "checkpoint": Path(self._checkpoint_path).name,
                    "device": self._device_str,
                    "precision": self._precision,
                    "segments": len(segments),
                },
            )
