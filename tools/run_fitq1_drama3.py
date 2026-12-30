#!/usr/bin/env python3
"""Standalone FITQ 1.0 Drama 3 Python CLI Runner & Benchmark Harness (CC BY-NC-SA 4.0).

Uses Say-A's zero-GPL standalone backend (`say_a.backends.fitq_drama3`) with:
  - Standalone FITQ 1.0 binary container reader + SHA-256 signature verification
  - Standalone 40L GatedDeltaNet/FullAttn MoE Backbone + 13L Audio Tower + Modded-DAC Codec
  - Full-VRAM CUDA Super-Graph or 6G/8G/12G/16G PCIe Offload Split-CUDA-Graph
  - Real causal chunked streaming (TTFA) or 4-mode multi-speaker dialogue synthesis
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from say_a.backends import SpeakerRef, SynthesisRequest, make_backend
from say_a.hardware import GPUDeviceInfo, build_runtime_plan, infer_format_from_filename


def _save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(audio.reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def main() -> None:
    ap = argparse.ArgumentParser(description="Say-A Standalone FITQ 1.0 Drama 3 Python CLI")
    ap.add_argument("--model-dir", required=True, help="Directory containing model.fitq and config/tokenizer")
    ap.add_argument("--codec", default="", help="Path to drama3_codec.safetensors (auto-discovered in model-dir if omitted)")
    ap.add_argument("--text", required=True, help="Script text to synthesize")
    ap.add_argument("--ref-wav", default="", help="Optional reference audio WAV path")
    ap.add_argument("--ref-text", default="", help="Optional reference transcript")
    ap.add_argument("--out", required=True, help="Output WAV path")
    ap.add_argument("--vram-budget", type=float, default=0.0, help="VRAM budget cap in GiB (0 = auto GPU VRAM)")
    ap.add_argument(
        "--w8a8-tower",
        default="auto",
        choices=("auto", "on", "off"),
        help="Per-row W8A8 Audio Tower (-908.6 MiB): 'auto' (backend default), 'on', or 'off'",
    )
    ap.add_argument("--stream", action="store_true", help="Run real causal chunked streaming and report TTFA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    budget = args.vram_budget if args.vram_budget > 0 else vram_gib
    fmt = infer_format_from_filename(args.model_dir)
    dev = GPUDeviceInfo(index=0, vendor="nvidia", backend="cuda", name=gpu_name, vram_gib=budget)
    plan = build_runtime_plan(dev, fmt, "fitq_drama3", vram_cap_gib=budget if budget > 0 else None)

    be = make_backend("fitq_drama3")
    t_load0 = time.perf_counter()
    msg = be.load(
        args.model_dir,
        dev,
        plan,
        extra={
            "codec_path": args.codec,
            "vram_budget_gib": budget,
            "w8a8_tower": ("auto" if args.w8a8_tower == "auto" else (args.w8a8_tower == "on")),
        },
    )
    load_s = round(time.perf_counter() - t_load0, 2)
    print(msg, flush=True)

    refs = [SpeakerRef(0, args.ref_wav, args.ref_text)] if args.ref_wav else []
    req = SynthesisRequest(
        script=args.text,
        references=refs,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_frames,
        seed=args.seed,
        stream=args.stream,
    )

    if args.stream:
        t0 = time.perf_counter()
        ttfa_s = None
        chunks = []
        sr_out = 44100
        for sr, ch, _meta in be.synthesize_stream(req):
            sr_out = sr
            if ttfa_s is None and len(ch) > 0:
                ttfa_s = round(time.perf_counter() - t0, 3)
            if len(ch) > 0:
                chunks.append(ch)
        elapsed_s = round(time.perf_counter() - t0, 2)
        wav = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float32)
        dur_s = round(len(wav) / float(sr_out), 2)
        _save_wav(Path(args.out), wav, sr_out)
        print(json.dumps({
            "mode": "stream", "load_s": load_s, "ttfa_s": ttfa_s,
            "elapsed_s": elapsed_s, "dur_s": dur_s,
            "e2e_rt": round(dur_s / max(elapsed_s, 1e-6), 2),
            "out": args.out,
        }, ensure_ascii=False))
    else:
        res = be.synthesize(req)
        _save_wav(Path(args.out), res.audio, res.sample_rate)
        print(json.dumps({
            "mode": "offline", "load_s": load_s, "elapsed_s": res.elapsed_sec,
            "dur_s": res.duration_sec, "e2e_rt": res.rt_mult, "out": args.out,
        }, ensure_ascii=False))

    be.unload()


if __name__ == "__main__":
    main()
