#!/usr/bin/env python3
"""Say-A Reproducible Audio Generation & Systems Benchmark Harness for audio.cpp (CC BY-NC-SA 4.0).

Features:
  - Fixed prompt suite (.jsonl) + multi-seed execution (e.g. --seeds 42,101)
  - Explicit warmup run separated from steady-state measurements
  - Live GPU VRAM polling subtracting idle baseline (delta Peak VRAM)
  - Records EVERY attempt including failures (rc != 0) to prevent survivorship bias
  - Outputs JSON directly consumable by benchmarks/scripts/score_audio.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from say_a.backends.audiocpp import AudioCppBackend, infer_family_from_filename
from say_a.backends.base import SpeakerRef, SynthesisRequest
from say_a.hardware import build_runtime_plan, detect_gpus, infer_format_from_filename


def _query_gpu_mib(gpu_index: int) -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=2,
        ).strip()
        return int(out.splitlines()[0]) if out else None
    except Exception:
        return None


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(max(wf.getframerate(), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Say-A Reproducible audio.cpp Benchmark Generator")
    ap.add_argument("--audiocpp-bin", required=True, help="Path to audiocpp_cli or audiocpp_server")
    ap.add_argument("--model", required=True, help="Path to .gguf model")
    ap.add_argument("--model-tag", default="", help="Label for this model in output JSON")
    ap.add_argument("--prompts", required=True, help="Path to prompts .jsonl (e.g. benchmarks/suites/public_v1_prompts.jsonl)")
    ap.add_argument("--ref-manifest", default="", help="Optional JSON mapping lang/default -> {path, text}")
    ap.add_argument("--seeds", default="42,101", help="Comma-separated integer seeds")
    ap.add_argument("--backend", default="auto", choices=("auto", "cuda", "vulkan", "rocm", "metal", "cpu"))
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--nvml-gpu-index", type=int, default=-1, help="Physical nvidia-smi GPU index (-1 uses --device-index)")
    ap.add_argument("--memory-mode", default="auto")
    ap.add_argument("--cpu-expert-layers", type=int, default=-1, help="Optional explicit override (-1 uses planner)")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=4097)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out-dir", required=True, help="Directory to write generated .wav files")
    ap.add_argument("--out-json", required=True, help="Output samples JSON path for score_audio.py")
    args = ap.parse_args()

    model_path = Path(args.model).resolve()
    model_tag = args.model_tag or model_path.stem
    prompts = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    refs_cfg: Dict[str, Any] = {}
    ref_base_dir: Optional[Path] = None
    if args.ref_manifest:
        rm_path = Path(args.ref_manifest).resolve()
        if not rm_path.is_file():
            raise SystemExit(f"Reference manifest not found: {rm_path}")
        ref_base_dir = rm_path.parent
        raw_manifest = json.loads(rm_path.read_text(encoding="utf-8"))
        refs_cfg = raw_manifest.get("speakers") if isinstance(raw_manifest.get("speakers"), dict) else raw_manifest

    devs = detect_gpus(audiocpp_bin=args.audiocpp_bin)
    chosen = None
    for d in devs:
        if args.backend != "auto" and d.backend == args.backend and d.index == args.device_index:
            chosen = d
            break
        if args.backend == "auto" and d.index == args.device_index:
            chosen = d
            break
    if chosen is None:
        raise SystemExit(
            f"Requested device backend={args.backend!r} index={args.device_index} not found in detected devices: "
            + ", ".join(f"{d.backend}:{d.index}({d.name})" for d in devs)
        )

    fmt = infer_format_from_filename(model_path.name)
    plan = build_runtime_plan(chosen, fmt, backend_override="audiocpp", memory_mode=args.memory_mode)
    extra: Dict[str, Any] = {
        "audiocpp_bin": args.audiocpp_bin,
        "family": infer_family_from_filename(model_path.name),
        "enable_live_server": True,
    }
    if args.cpu_expert_layers >= 0:
        extra["cpu_expert_layers"] = args.cpu_expert_layers

    be = AudioCppBackend()
    status = be.load(str(model_path), chosen, plan, extra=extra)
    print(f"[generate_audiocpp] {status}", flush=True)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    poll_idx = args.device_index if args.nvml_gpu_index < 0 else args.nvml_gpu_index
    idle_vram = _query_gpu_mib(poll_idx) if chosen.backend == "cuda" else None

    try:
        # Warmup (excluded from steady-state metrics)
        for wi in range(max(0, args.warmup)):
            print(f"[generate_audiocpp] Warmup {wi + 1}/{args.warmup}...", flush=True)
            t_w = time.perf_counter()
            try:
                be.synthesize(SynthesisRequest(script="Warmup check.", max_new_tokens=64, seed=1))
                print(f"[generate_audiocpp] Warmup done in {time.perf_counter() - t_w:.2f}s", flush=True)
            except Exception as exc:
                print(f"[generate_audiocpp] Warmup warning: {exc}", flush=True)

        rows: List[Dict[str, Any]] = []
        total_jobs = len(prompts) * len(seeds)
        done = 0
        for p in prompts:
            cid = str(p["case_id"])
            lang = str(p["lang"]).lower()
            text = str(p["text"])
            cat = str(p.get("category", "plain"))
            raw_ref_key = p.get("ref_key")
            ref_key = str(raw_ref_key).strip() if raw_ref_key is not None else ""
            has_ref_key = bool(ref_key) and ref_key.lower() != "none"
            if "use_ref" in p and p.get("use_ref") is not None:
                use_ref = bool(p.get("use_ref")) and (has_ref_key if raw_ref_key is not None else True)
            elif "ref_key" in p and raw_ref_key is not None:
                use_ref = has_ref_key
            else:
                use_ref = bool(refs_cfg.get(lang) or refs_cfg.get("default"))
            ref_info = (refs_cfg.get(ref_key or lang) or refs_cfg.get("default") or {}) if use_ref else {}
            raw_ref_file = str(ref_info.get("path") or ref_info.get("file") or "").strip()
            ref_path = ""
            if raw_ref_file:
                cand = Path(raw_ref_file)
                if not cand.is_absolute() and ref_base_dir is not None:
                    cand = (ref_base_dir / cand).resolve()
                ref_path = str(cand)
            ref_text = str(ref_info.get("text", "")).strip()
            if use_ref and (not ref_path or not Path(ref_path).is_file()):
                raise SystemExit(
                    f"Reference audio for case_id={cid!r} (ref_key={ref_key or lang!r}) could not be resolved: {ref_path!r}"
                )
            ref_list = [SpeakerRef(0, ref_path, ref_text, lang)] if (use_ref and ref_path) else []

            for seed in seeds:
                done += 1
                out_wav = out_dir / f"{model_tag}_{cid}_s{seed}.wav"
                peak_mib = [idle_vram or 0]
                stop_ev = threading.Event()

                def _poll():
                    while not stop_ev.is_set():
                        m = _query_gpu_mib(poll_idx)
                        if m is not None and m > peak_mib[0]:
                            peak_mib[0] = m
                        time.sleep(0.05)

                th = threading.Thread(target=_poll, daemon=True) if chosen.backend == "cuda" else None
                if th:
                    th.start()

                rc = 0
                err_msg = ""
                ttfa_s: Optional[float] = None
                x_rt: Optional[float] = None
                dur_s: Optional[float] = None
                try:
                    sreq = SynthesisRequest(
                        script=text,
                        references=ref_list,
                        language=lang,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_new_tokens=args.max_tokens,
                        seed=seed,
                        stream=True,
                    )
                    res = be.synthesize(sreq)
                    from say_a.audio import encode_wav_bytes
                    out_wav.write_bytes(encode_wav_bytes(res.audio, res.sample_rate))
                    dur_s = round(_wav_duration(out_wav), 3)
                    x_rt = res.rt_mult
                    ttfa_s = res.telemetry.get("ttfa_s") if isinstance(res.telemetry, dict) else None
                except Exception as exc:
                    rc = 1
                    err_msg = str(exc)[:300]
                finally:
                    if th:
                        stop_ev.set()
                        th.join(timeout=2)

                delta_vram_gib = (
                    round(max(0, peak_mib[0] - (idle_vram or 0)) / 1024.0, 2)
                    if chosen.backend == "cuda"
                    else None
                )
                rows.append({
                    "model": model_tag,
                    "case_id": cid,
                    "lang": lang,
                    "category": cat,
                    "seed": seed,
                    "ref": os.path.basename(ref_path) if ref_path else "none",
                    "text": text,
                    "wav": str(out_wav) if rc == 0 else "",
                    "rc": rc,
                    "error": err_msg or None,
                    "dur_s": dur_s,
                    "x_rt": x_rt,
                    "ttfa_s": ttfa_s,
                    "peak_vram_gib": delta_vram_gib,
                })
                print(
                    f"[{done}/{total_jobs}] {model_tag}/{cid}#s{seed} rc={rc} dur={dur_s}s xRT={x_rt} TTFA={ttfa_s}s dVRAM={delta_vram_gib} GiB",
                    flush=True,
                )
    finally:
        be.unload()

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"model": model_tag, "samples": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[generate_audiocpp] DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
