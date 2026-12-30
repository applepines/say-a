# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
# Licensed under CC BY-NC-SA 4.0 (see repository root LICENSE and NOTICE).
"""Thin Say-A backend facade for Native Compressed FITQ 1.0 Drama 3 (v4.0 single pipeline).

Lazy-imports torch/triton/tokenizers/safetensors inside `load()` so Say-A's 0-PyTorch `audiocpp` mode
remains runnable without PyTorch installed.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

from ..audio import SAMPLE_RATE
from ..hardware import GPUDeviceInfo, RuntimePlan, get_system_ram_gib
from .base import (
    BackendEvent,
    BaseTTSBackend,
    CancelToken,
    Outcome,
    PCM,
    SynthesisRequest,
    SynthesisResult,
    collect_events,
)
from .drama3.budget import DEFAULT_CODEC_LOAD_OVERHEAD_BYTES, GIB, Placement, compute_fitq_offload_plan
from .drama3.pipeline import run_pipeline
from .drama3.prefix import PrefixCacheStore
from .drama3.refs import ReferenceEncoderCache
from .drama3.resources import ResourceManager, probe_memory_snapshot
from .drama3.stream import run_events_stream
from .drama3.weights import load_fitq_compressed_drama3 as _load_fitq_compressed_drama3_v4
from .drama3.weights import validate_within_root as _validate_within_root


def load_fitq_compressed_drama3(*args: Any, **kwargs: Any):
    drama, load_meta, _placement = _load_fitq_compressed_drama3_v4(*args, **kwargs)
    return drama, load_meta


def _probe_host_avail_bytes() -> int:
    try:
        _, avail_gib = get_system_ram_gib()
        return max(0, int(avail_gib * GIB))
    except Exception:
        return 0


class FitqDrama3Backend(BaseTTSBackend):
    """Native Compressed FITQ 1.0 Drama 3 backend (`events()` is primary; `synthesize` = `collect(events)`)."""

    name = "fitq_drama3"
    license_tag = "CC-BY-NC-SA-4.0"
    supports_streaming: bool = True

    def __init__(self) -> None:
        super().__init__()
        self._infer_lock = threading.Lock()
        self._drama: Any = None
        self._codec: Any = None
        self._decode_codec: Any = None
        self._torch_device: Any = None
        self._placement: Optional[Placement] = None
        self._resources: Optional[ResourceManager] = None
        self._prefix_store: Optional[PrefixCacheStore] = None
        self._ref_encoder = ReferenceEncoderCache()
        self._generation: int = 0
        self._w8a8_tower: bool = True
        self._dac_use_buckets: bool = False
        self._tidy_ref: bool = True
        self._load_meta: Dict[str, Any] = {}
        self._last_llm_rt_x: Optional[float] = None

    @property
    def last_llm_rt_x(self) -> Optional[float]:
        return self._last_llm_rt_x

    @property
    def last_decode_device(self) -> str:
        res = self._resources
        if res is None:
            return ""
        dev = getattr(res, "last_decode_device", "")
        return "" if dev == "unadmitted" else str(dev)

    @property
    def last_decode_dtype(self) -> str:
        res = self._resources
        if res is None:
            return "fp32"
        return str(getattr(res, "last_decode_dtype", "fp32"))

    def load(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        with self._infer_lock:
            return self._load_locked(model_path, device, plan, extra)

    def _load_locked(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        ext = extra or {}
        if device and device.backend == "cpu":
            raise ValueError(
                "FITQ Drama 3 엔진은 GPU(NVIDIA CUDA / AMD ROCm)가 필요합니다. "
                "CPU 전용 환경에서는 Irodori-TTS 또는 AudioCpp 백엔드를 사용해 주세요."
            )
        allowed_root_raw = str(ext.get("allowed_model_root") or "").strip()
        allowed_root: Optional[Path] = Path(allowed_root_raw).expanduser().resolve() if allowed_root_raw else None

        raw_model_sel = (model_path or "").strip()
        if allowed_root is not None:
            if not raw_model_sel:
                raise ValueError("허용된 모델 디렉터리 모드에서는 비어 있는 FITQ 모델 경로를 열 수 없습니다.")
            raw_path = Path(raw_model_sel)
        else:
            env_dir = os.environ.get("SAY_A_FITQ_DIR", "").strip()
            if not raw_model_sel and not env_dir:
                raise ValueError("FITQ 모델 경로가 지정되지 않았습니다 (model_path 또는 SAY_A_FITQ_DIR).")
            raw_path = Path(raw_model_sel or env_dir)

        resolved_target = _validate_within_root(raw_path, allowed_root, "FITQ model")
        fitq_dir = resolved_target.parent if resolved_target.is_file() else resolved_target
        fitq_dir = _validate_within_root(fitq_dir, allowed_root, "FITQ directory")
        for req_name in ("model.fitq", "config.json", "tokenizer.json"):
            req_p = _validate_within_root(fitq_dir / req_name, allowed_root, req_name)
            if not req_p.is_file():
                raise FileNotFoundError(f"FITQ checkpoint file not found: {req_p}")

        if allowed_root is not None:
            codec_raw = str(ext.get("codec_path") or "").strip()
        else:
            codec_raw = str(ext.get("codec_path") or os.environ.get("SAY_A_DRAMA3_CODEC", "")).strip()
        if not codec_raw:
            sibling_codec = fitq_dir / "drama3_codec.safetensors"
            if sibling_codec.exists() or sibling_codec.is_symlink():
                codec_raw = str(sibling_codec)
        if not codec_raw:
            raise FileNotFoundError(
                "Drama 3 codec not found (place drama3_codec.safetensors in model dir or set extra['codec_path'])"
            )
        codec_file = _validate_within_root(Path(codec_raw), allowed_root, "Drama 3 codec")
        if not codec_file.is_file():
            raise FileNotFoundError(f"Drama 3 codec not found: {codec_file}")
        codec_path = str(codec_file)

        if ext.get("kernel_mode") and ext["kernel_mode"] != "auto":
            os.environ["FITQ_KERNEL_MODE"] = str(ext["kernel_mode"])

        import torch
        from .drama3_codec_standalone import load_standalone_codec

        backend_l = str(device.backend).lower() if device else ""
        if device and (backend_l.startswith("cuda") or backend_l == "rocm") and device.index >= 0 and torch.cuda.is_available() and device.index < torch.cuda.device_count():
            dev_str = f"cuda:{device.index}"
        elif torch.cuda.is_available():
            dev_str = "cuda:0"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            dev_str = "xpu:0"
        else:
            raise RuntimeError("사용 가능한 GPU(CUDA/ROCm/XPU)를 찾을 수 없습니다.")
        self._torch_device = torch.device(dev_str)

        vram_budget = float(
            ext.get("vram_budget_gib")
            or (plan.vram_gib if (plan and plan.vram_gib > 0) else 0.0)
            or (device.vram_gib if (device and device.vram_gib > 0) else 0.0)
        )
        raw_tw = ext.get("w8a8_tower", "auto")
        if isinstance(raw_tw, str) and raw_tw.lower() == "auto":
            actual_vram = (
                torch.cuda.get_device_properties(self._torch_device).total_memory / (1024 ** 3)
                if (self._torch_device.type == "cuda" and torch.cuda.is_available())
                else 0.0
            )
            eff_b = vram_budget if vram_budget > 0.0 else actual_vram
            self._w8a8_tower = (eff_b > 0.0 and eff_b <= 26.0)
        else:
            self._w8a8_tower = bool(raw_tw)
        self._tidy_ref = bool(ext.get("tidy_ref", True))

        codec_file_bytes = int(codec_file.stat().st_size) if codec_file.is_file() else 0
        t0 = time.perf_counter()
        try:
            self._drama, meta, placement = _load_fitq_compressed_drama3_v4(
                fitq_dir,
                self._torch_device,
                vram_budget_gib=vram_budget,
                w8a8_tower=self._w8a8_tower,
                moe_gpu_layers=ext.get("moe_gpu_layers"),
                moe_cache_slots=ext.get("moe_cache_slots"),
                cpu_embedding=ext.get("cpu_embedding"),
                offload_codec=ext.get("offload_codec"),
                codec_on_cpu=ext.get("codec_on_cpu"),
                dac_window=ext.get("dac_window"),
                dac_context=ext.get("dac_context"),
                pin_experts=ext.get("pin_experts"),
                allowed_model_root=allowed_root,
                codec_host_bytes=codec_file_bytes or None,
            )
            self._placement = placement
            self._resources = ResourceManager(self._torch_device, placement)
            self._prefix_store = PrefixCacheStore(host_avail_probe=_probe_host_avail_bytes, save_ram=True)
            bkt_env = os.environ.get("SAY_A_DAC_BUCKETS", "auto").strip().lower()
            is_hip = getattr(torch.version, "hip", None) is not None
            self._dac_use_buckets = (bkt_env == "1") or (bkt_env == "auto" and is_hip)

            # Reprobe available host RAM before loading standalone codec (P1-07).
            pre_codec_snap = probe_memory_snapshot(self._torch_device, include_host=True)
            if pre_codec_snap.host_available_bytes is not None and codec_file_bytes > 0:
                min_codec_host = codec_file_bytes + DEFAULT_CODEC_LOAD_OVERHEAD_BYTES + int(0.50 * GIB)
                if pre_codec_snap.host_available_bytes < min_codec_host:
                    raise RuntimeError(
                        f"Host RAM insufficient to install Drama 3 codec "
                        f"(available={pre_codec_snap.host_available_bytes / GIB:.2f} GiB < "
                        f"required={min_codec_host / GIB:.2f} GiB)."
                    )

            self._codec = load_standalone_codec(codec_path, device="cpu")
            self._decode_codec = (
                self._codec.get_decode_only(prune_master=True) if hasattr(self._codec, "get_decode_only") else None
            )
            gc.collect()
            dec_mod = self._decode_codec if self._decode_codec is not None else self._codec.model
            self._resources.attach_decode_codec(dec_mod, use_decode_only=(self._decode_codec is not None))
            res_dac = self._resources.dac_state == "GPU_RESIDENT"
            meta["resident_decode_codec"] = res_dac
            meta["offload_codec"] = not res_dac
            meta["tidy_ref"] = self._tidy_ref
            meta["dac_fp16"] = placement.dac_fp16 and (self._torch_device.type == "cuda")
            meta["dac_mode"] = placement.dac_mode
            meta["dac_use_buckets"] = self._dac_use_buckets
            self._generation += 1
            self._ref_encoder.clear()
            self._load_meta = meta
            super().load(str(fitq_dir), device, plan, extra)
            dt = time.perf_counter() - t0
            dac_tag = "fp16" if meta["dac_fp16"] else "fp32"
            return (
                f"[Say-A · FITQ v4.0 Drama 3] 로드 완료 ({dt:.1f}s · mode={meta.get('mode')} · "
                f"gpu_layers={meta.get('moe_gpu_layers')}/40 · lru={meta.get('moe_cache_slots')} · "
                f"res_dac={res_dac}/{dac_tag}/{placement.dac_mode} · vram={meta.get('model_vram_gib'):.2f}G · "
                f"kernel={meta.get('dot_mode')} · device={dev_str})"
            )
        except BaseException:
            self._unload_locked()
            raise

    def unload(self) -> None:
        with self._infer_lock:
            self._unload_locked()

    def memory_info(self) -> Dict[str, Any]:
        """Report live placement, VRAM snapshot, and transient cache usage."""
        pl = self._placement
        res = self._resources
        ps = self._prefix_store
        info: Dict[str, Any] = {
            "loaded": bool(self.loaded),
            "device": str(self._torch_device) if self._torch_device is not None else "cpu",
        }
        if pl is not None:
            info["placement"] = {
                "mode": pl.mode,
                "moe_gpu_layers": int(pl.moe_gpu_layers),
                "moe_cache_slots": int(pl.moe_cache_slots),
                "cpu_embedding": bool(pl.cpu_embedding),
                "pin_host_streams": bool(pl.pin_host_streams),
                "dac_policy": pl.dac_policy,
                "dac_mode": pl.dac_mode,
                "dac_window": int(pl.dac_window),
                "dac_context": int(pl.dac_context),
                "dac_dtype": pl.dac_dtype,
                "est_model_vram_gib": round(float(pl.est_model_vram_bytes) / float(GIB), 3),
                "est_host_ram_offload_gib": round(float(pl.est_host_ram_offload_bytes) / float(GIB), 3),
            }
        if res is not None:
            info["dac_state"] = res.dac_state
            info["last_decode_device"] = res.last_decode_device
            info["last_decode_dtype"] = res.last_decode_dtype
            snap = res.probe()
            if snap.total_bytes > 0 and snap.free_bytes is not None:
                info["vram"] = {
                    "total_gib": round(float(snap.total_bytes) / float(GIB), 3),
                    "free_gib": round(float(snap.free_bytes) / float(GIB), 3),
                    "allocated_gib": round(float(snap.allocated_bytes) / float(GIB), 3),
                    "reserved_gib": round(float(snap.reserved_bytes) / float(GIB), 3),
                }
        info["caches"] = {
            "prefix_entries": len(ps) if ps is not None else 0,
            "prefix_bytes": int(ps.total_bytes) if ps is not None else 0,
            "prefix_budget_bytes": int(ps.current_limit_bytes()) if ps is not None else 0,
            "prefix_save_ram": bool(ps.save_ram) if ps is not None else True,
            "ref_entries": len(self._ref_encoder),
            "persistent_runner_active": bool(
                self._drama is not None and getattr(self._drama, "_persistent_runner", None) is not None
            ),
        }
        return info

    def clear_caches(
        self,
        *,
        clear_prefix: bool = True,
        clear_refs: bool = True,
        release_runner: bool = True,
    ) -> Dict[str, Any]:
        """Reclaim optional transient caches/CUDA graph runner/staged DAC without unloading weights."""
        with self._infer_lock:
            before = self.memory_info()
            cleared_items: list[str] = []
            if clear_prefix and self._prefix_store is not None:
                self._prefix_store.clear()
                cleared_items.append("prefix_cache")
            if clear_prefix and self._drama is not None and hasattr(self._drama, "clear_prefix_cache"):
                self._drama.clear_prefix_cache()
            if clear_refs:
                self._ref_encoder.clear()
                cleared_items.append("ref_encoder_cache")
            if release_runner and self._drama is not None and hasattr(self._drama, "clear_persistent_runner"):
                self._drama.clear_persistent_runner()
                cleared_items.append("persistent_runner")
            if self._resources is not None:
                if self._placement is not None and self._placement.dac_policy == "staged_gpu":
                    self._resources.release_staged_dac()
                    cleared_items.append("staged_dac")
                self._resources._empty_cache()
                cleared_items.append("cuda_empty_cache")
            gc.collect()
            after = self.memory_info()
            return {
                "cleared": True,
                "items": cleared_items,
                "before_vram": before.get("vram"),
                "after_vram": after.get("vram"),
                "after_caches": after.get("caches"),
            }

    def _unload_locked(self) -> None:
        if self._drama is not None:
            if hasattr(self._drama, "clear_persistent_runner"):
                self._drama.clear_persistent_runner()
            if hasattr(self._drama, "clear_prefix_cache"):
                self._drama.clear_prefix_cache()
        if self._prefix_store is not None:
            self._prefix_store.clear()
            self._prefix_store = None
        self._drama = None
        self._decode_codec = None
        self._codec = None
        if self._resources is not None:
            self._resources.close()
            self._resources = None
        self._placement = None
        self._dac_use_buckets = False
        self._last_llm_rt_x = None
        self._ref_encoder.clear()
        gc.collect()
        super().unload()

    def _encode_refs(self, references):
        assert self._resources is not None
        return self._ref_encoder.encode_refs(
            references,
            codec=self._codec,
            resources=self._resources,
            tidy=self._tidy_ref,
            generation=self._generation,
        )

    def events(
        self,
        req: SynthesisRequest,
        *,
        cancel: Optional[CancelToken] = None,
    ) -> Iterator[BackendEvent]:
        """Primary single-pipeline event stream (`PCM* Outcome EOF`)."""
        def _run(emit_pcm, tok: CancelToken) -> Outcome:
            if not self.loaded or self._drama is None or self._codec is None or self._resources is None:
                raise RuntimeError("FitqDrama3Backend is not loaded.")
            out = run_pipeline(
                req,
                drama3=self._drama,
                codec=self._codec,
                decode_codec=self._decode_codec,
                resources=self._resources,
                ref_encoder=self._ref_encoder,
                prefix_store=self._prefix_store,
                cancel=tok,
                emit_pcm=emit_pcm,
                generation=self._generation,
                w8a8_tower=self._w8a8_tower,
                tidy_ref=self._tidy_ref,
                bucket_pad=self._dac_use_buckets,
            )
            rt = out.metrics.get("llm_rt_x")
            if isinstance(rt, (int, float)) and rt > 0.0:
                self._last_llm_rt_x = float(rt)
            return out

        return run_events_stream(infer_lock=self._infer_lock, worker_fn=_run, cancel=cancel)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        """Offline synthesis = collecting the exact same `events()` stream."""
        sr, audio, outcome = collect_events(self.events(req))
        if outcome.status == "failed":
            if outcome.metrics.get("error_kind") == "value":
                raise ValueError(outcome.reason)
            raise RuntimeError(outcome.reason or "Synthesis failed")
        dur = len(audio) / float(max(sr, 1))
        elapsed = max(1e-6, float(outcome.metrics.get("elapsed_s") or 1e-6))
        rtf = elapsed / max(dur, 1e-6)
        mode = str(outcome.metrics.get("speaker_mode") or req.speaker_mode or "one take per line")
        return SynthesisResult(
            sample_rate=sr,
            audio=audio,
            duration_sec=round(dur, 2),
            elapsed_sec=round(elapsed, 2),
            rtf=round(rtf, 3),
            rt_mult=round(1.0 / max(rtf, 1e-6), 2),
            backend_used=f"fitq_drama3:{mode}",
            telemetry={
                **self._load_meta,
                **outcome.metrics,
                "status": outcome.status,
                "warnings": list(outcome.warnings),
            },
        )

    def synthesize_stream(self, req: SynthesisRequest) -> Iterator[Tuple[int, np.ndarray, Dict[str, object]]]:
        """Legacy tuple stream = direct projection of `events()` with live DAC/speed metadata."""
        t0 = time.perf_counter()
        raw_txt = req.script or ""
        n_cjk = sum(1 for ch in raw_txt if ord(ch) >= 0x1100)
        n_ascii = sum(1 for ch in raw_txt if ch.isascii() and ch.isalnum())
        est_total_audio_s = round(max(4.0, min(60.0, n_cjk * 0.21 + n_ascii * 0.07 + 1.0)), 2)

        sr = SAMPLE_RATE
        total_samples = 0
        chunk_idx = 0
        t_prev_chunk: Optional[float] = None
        ema_chunk_rt: Optional[float] = None
        outcome: Optional[Outcome] = None
        ev_iter = self.events(req)
        try:
            for ev in ev_iter:
                if isinstance(ev, PCM):
                    now = time.perf_counter()
                    sr = int(ev.sr)
                    c_dur_s = float(ev.audio.size) / float(sr)
                    total_samples += int(ev.audio.size)
                    el_s = max(1e-6, now - t0)
                    dur_s = total_samples / float(sr)
                    rt_x = dur_s / el_s
                    if t_prev_chunk is not None:
                        inst_rt = c_dur_s / max(now - t_prev_chunk, 1e-6)
                        ema_chunk_rt = inst_rt if ema_chunk_rt is None else (0.6 * inst_rt + 0.4 * ema_chunk_rt)
                    t_prev_chunk = now
                    steady_rt = ema_chunk_rt if ema_chunk_rt is not None else self._last_llm_rt_x
                    cdev = self.last_decode_device
                    cdtype = self.last_decode_dtype
                    meta: Dict[str, object] = {
                        "chunk_idx": chunk_idx,
                        "is_final": False,
                        "duration_s": round(dur_s, 3),
                        "elapsed_s": round(el_s, 3),
                        "rt_mult": round(rt_x, 3),
                        "gen_rt_x": round(steady_rt, 3) if steady_rt is not None else None,
                        "est_total_audio_s": est_total_audio_s,
                        "codec_device": cdev,
                        "dac_fp16": (cdtype == "fp16_snake32") and cdev.startswith("cuda"),
                        "backend": "fitq_drama3:stream",
                    }
                    chunk_idx += 1
                    yield sr, np.array(ev.audio, dtype=np.float32, copy=True), meta
                elif isinstance(ev, Outcome):
                    outcome = ev
                    break
        finally:
            close_fn = getattr(ev_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        if outcome is None:
            raise RuntimeError("FitqDrama3Backend event stream ended without terminal Outcome")
        if outcome.status == "failed":
            if outcome.metrics.get("error_kind") == "value":
                raise ValueError(outcome.reason)
            raise RuntimeError(outcome.reason or "Synthesis failed")

        el_s = max(1e-6, float(outcome.metrics.get("elapsed_s") or (time.perf_counter() - t0)))
        dur_s = total_samples / float(max(sr, 1))
        cdev = str(outcome.metrics.get("dac_device") or "")
        final_meta: Dict[str, object] = {
            **self._load_meta,
            **outcome.metrics,
            "chunk_idx": chunk_idx,
            "is_final": True,
            "status": outcome.status,
            "warnings": list(outcome.warnings),
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(el_s, 3),
            "rt_mult": round(dur_s / el_s, 3),
            "gen_rt_x": round(float(outcome.metrics.get("llm_rt_x") or (dur_s / el_s)), 3),
            "est_total_audio_s": est_total_audio_s,
            "codec_device": cdev,
            "dac_fp16": outcome.metrics.get("dac_compute_dtype") == "fp16_snake32" and cdev.startswith("cuda"),
            "backend": "fitq_drama3:stream",
        }
        yield sr, np.zeros((0,), dtype=np.float32), final_meta


__all__ = [
    "FitqDrama3Backend",
    "compute_fitq_offload_plan",
    "load_fitq_compressed_drama3",
]
