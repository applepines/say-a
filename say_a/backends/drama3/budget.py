"""Pure integer-byte VRAM & Host RAM placement budgeter and DAC admission state machine."""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

DacPolicy = Literal["resident_gpu", "staged_gpu", "cpu"]
DacDtype = Literal["fp16_snake32", "fp32"]
DacMode = Literal["stateful", "windowed"]
DacState = Literal["CPU_READY", "GPU_STAGED", "GPU_RESIDENT", "CPU_STICKY"]
AdmitAction = Literal["admit", "park", "cpu", "reject"]


DEFAULT_CODEC_HOST_BYTES = int(1.46 * GIB)
DEFAULT_CODEC_LOAD_OVERHEAD_BYTES = int(0.45 * GIB)
DEFAULT_HOST_RUNTIME_WORKSPACE_BYTES = int(0.50 * GIB)


def estimate_dac_weights_bytes(*, fp16: bool) -> int:
    """Decode-only DAC weight footprint on GPU (`fp16_snake32` vs `fp32`)."""
    return int(0.36 * GIB) if fp16 else int(0.71 * GIB)


def estimate_dac_workspace_bytes(
    dac_window: int,
    dac_context: int,
    *,
    fp16: bool,
    stateful: bool = False,
) -> int:
    """Window/mode-proportional GPU activation workspace for causal DAC decode.

    - `stateful=True`: fixed-quantum incremental decode (`StreamingCausalDac`, ~4-9 MiB
      persistent KV/conv state + small `dac_window` activations). Real measured peaks at
      `q=16`: ~142 MiB (FP16) / ~181 MiB (FP32) above weights; returns conservative 2x+ budget.
    - `stateful=False`: legacy overlapping windowed decode (`dac_window + dac_context` frames).
    """
    if stateful:
        q = max(16, int(dac_window))
        if fp16:
            return int(0.18 * GIB) + q * int(5.4 * MIB)
        return int(0.28 * GIB) + q * int(8.2 * MIB)
    total_frames = max(16, int(dac_window) + int(dac_context))
    if fp16:
        return int(0.24 * GIB) + total_frames * int(5.4 * MIB)
    return int(0.38 * GIB) + total_frames * int(8.2 * MIB)


@dataclass(frozen=True)
class ModelLayout:
    num_layers: int
    num_experts: int
    top_k: int
    primary_code: str
    attn_is_w8: bool
    emb_is_int8: bool
    non_moe_linear_bytes: Optional[int] = None
    shared_fused: Optional[bool] = None
    hidden: int = 2048
    moe_inter: int = 512
    codec_host_bytes: int = DEFAULT_CODEC_HOST_BYTES

    @property
    def is_shared_fused(self) -> bool:
        return (not self.attn_is_w8) if self.shared_fused is None else bool(self.shared_fused)

    @property
    def expert_bytes(self) -> int:
        # Exact bn128 packed streams (gate_up + down): t2 = 0.75 MiB, t3p5 = 1.3125 MiB
        return (3 * MIB) // 4 if self.primary_code == "t2" else (21 * MIB) // 16

    @property
    def experts_per_layer(self) -> int:
        return self.num_experts + (1 if self.is_shared_fused else 0)

    @property
    def layer_streams_bytes(self) -> int:
        return self.experts_per_layer * self.expert_bytes


@dataclass(frozen=True)
class MemorySnapshot:
    device: str
    total_bytes: int
    free_bytes: Optional[int] = None
    allocated_bytes: Optional[int] = None
    reserved_bytes: Optional[int] = None
    inactive_split_bytes: Optional[int] = None
    host_available_bytes: Optional[int] = None
    pinned_available_bytes: Optional[int] = None
    monotonic_ns: int = 0

    @property
    def reclaimable_cache_bytes(self) -> int:
        if self.reserved_bytes is None or self.allocated_bytes is None:
            return 0
        return max(0, self.reserved_bytes - self.allocated_bytes)


@dataclass(frozen=True)
class PlacementOverrides:
    w8a8_tower: bool = True
    moe_gpu_layers: Optional[int] = None
    moe_cache_slots: Optional[int] = None
    cpu_embedding: Optional[bool] = None
    offload_codec: Optional[bool] = None
    codec_on_cpu: Optional[bool] = None
    dac_window: Optional[int] = None
    dac_context: Optional[int] = None
    dac_mode: Optional[DacMode] = None
    pin_experts: Optional[bool] = None
    dac_fp16: Optional[bool] = None
    repack_workers: Optional[int] = None


@dataclass(frozen=True)
class Placement:
    mode: Literal["full_vram", "pcie_offload"]
    feasible: bool
    vram_budget_bytes: int
    moe_gpu_layers: int
    moe_offload_layers: int
    moe_cache_slots: int
    moe_routed_slots: int
    shared_fused: bool
    cpu_embedding: bool
    dac_policy: DacPolicy
    dac_dtype: DacDtype
    dac_window: int
    dac_context: int
    pin_host_streams: bool
    repack_workers: int
    est_model_vram_bytes: int
    est_host_ram_offload_bytes: int
    runtime_reserve_bytes: int
    rejection_reason: str = ""
    dac_mode: DacMode = "windowed"

    @property
    def codec_on_cpu(self) -> bool:
        return self.dac_policy == "cpu"

    @property
    def offload_codec(self) -> bool:
        return self.dac_policy != "resident_gpu"

    @property
    def resident_decode_codec(self) -> bool:
        return self.dac_policy == "resident_gpu"

    @property
    def dac_fp16(self) -> bool:
        return self.dac_dtype == "fp16_snake32" and self.dac_policy != "cpu"


@dataclass(frozen=True)
class AdmitDecision:
    action: AdmitAction
    incremental_bytes: int
    reason: str
    dac_dtype: DacDtype
    flush_recommended: bool = False


def _static_component_bytes(layout: ModelLayout, w8a8_tower: bool) -> tuple[int, int, int, int]:
    """Return `(attn_shared_b, tower_b, emb_gpu_b, meta_b)` in exact integer bytes."""
    if layout.non_moe_linear_bytes is not None and layout.non_moe_linear_bytes > 0:
        shared_sub = (layout.num_layers * layout.expert_bytes) if layout.is_shared_fused else 0
        attn_shared = max(int(0.35 * GIB), int(layout.non_moe_linear_bytes) - shared_sub)
    else:
        attn_shared = int(1.31 * GIB) if layout.attn_is_w8 else int(0.57 * GIB)
    tower_b = int(1.40 * GIB) if w8a8_tower else int(2.30 * GIB)
    emb_b = int(0.48 * GIB) if layout.emb_is_int8 else int(0.96 * GIB)
    meta_b = int(0.28 * GIB)
    return attn_shared, tower_b, emb_b, meta_b


@dataclass(frozen=True)
class GroupAdmitDecision:
    """Batch- and capacity-aware per-group VRAM admission result (P1-05, P1-08)."""

    admitted: bool
    required_bytes: int
    available_bytes: int
    cache_bytes: int
    ragged_snapshot_bytes: int
    workspace_bytes: int
    park_staged_dac: bool = False
    evict_idle_runner: bool = False
    flush_recommended: bool = False
    reason: str = "ok"


def estimate_group_runtime_vram_bytes(
    *,
    physical_batch: int,
    capacity: int,
    max_prompt: int = 0,
    ragged: bool = False,
    n_full_attn: int = 10,
    n_linear_attn: int = 30,
    n_tower_attn: int = 13,
    n_kv_heads: int = 2,
    head_dim: int = 256,
    dtype_bytes: int = 2,
    conv_dim: int = 8192,
    conv_kernel: int = 4,
    n_v_heads: int = 32,
    k_head_dim: int = 128,
    v_head_dim: int = 128,
    reusing_existing_runner: bool = False,
) -> tuple[int, int, int]:
    """Return `(cache_bytes, ragged_snapshot_bytes, workspace_bytes)` in exact integer bytes (P1-05)."""
    B = max(1, int(physical_batch))
    cap = max(1, int(capacity))
    # Full attention (backbone + tower) KV caches: 2 (K,V) * n_kv_heads * cap * head_dim * dtype_bytes
    kv_per_row = (int(n_full_attn) + int(n_tower_attn)) * 2 * int(n_kv_heads) * cap * int(head_dim) * int(dtype_bytes)
    # DeltaNet conv_state (dtype) + FP32 ssm_state per recurrent layer
    rec_per_layer = (
        int(conv_dim) * max(1, int(conv_kernel) - 1) * int(dtype_bytes)
        + int(n_v_heads) * int(k_head_dim) * int(v_head_dim) * 4
    )
    rec_per_row = int(n_linear_attn) * rec_per_layer
    cache_bytes = 0 if reusing_existing_runner else B * (kv_per_row + rec_per_row)
    ragged_bytes = ((B - 1) * rec_per_row) if (ragged and B > 1) else 0
    # Prefill activations + MoE scratch + CUDA graph capture/sampling pool
    prefill_act = min(512 * MIB, B * max(1, int(max_prompt)) * 16 * 1024)
    workspace_bytes = int(0.32 * GIB) + B * (48 * MIB) + prefill_act
    return cache_bytes, ragged_bytes, workspace_bytes


def admit_group_runtime(
    *,
    physical_batch: int,
    capacity: int,
    max_prompt: int,
    ragged: bool,
    snap: MemorySnapshot,
    is_cuda: bool,
    dac_state: DacState,
    dac_fp16: bool = True,
    reusing_existing_runner: bool = False,
    reclaimable_idle_runner_bytes: int = 0,
    n_full_attn: int = 10,
    n_linear_attn: int = 30,
    n_tower_attn: int = 13,
    n_kv_heads: int = 2,
    head_dim: int = 256,
    dtype_bytes: int = 2,
) -> GroupAdmitDecision:
    """Batch/capacity-aware pre-allocation VRAM admission before runner checkout (P1-05, P1-08)."""
    cache_b, ragged_b, ws_b = estimate_group_runtime_vram_bytes(
        physical_batch=physical_batch,
        capacity=capacity,
        max_prompt=max_prompt,
        ragged=ragged,
        n_full_attn=n_full_attn,
        n_linear_attn=n_linear_attn,
        n_tower_attn=n_tower_attn,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        reusing_existing_runner=reusing_existing_runner,
    )
    req_b = cache_b + ragged_b + ws_b
    if not is_cuda or snap.free_bytes is None:
        return GroupAdmitDecision(
            admitted=True,
            required_bytes=req_b,
            available_bytes=0,
            cache_bytes=cache_b,
            ragged_snapshot_bytes=ragged_b,
            workspace_bytes=ws_b,
            reason="non_cuda_or_unmeasured",
        )

    free_b = max(0, int(snap.free_bytes))
    reclaim_cache_b = snap.reclaimable_cache_bytes
    staged_dac_reclaim_b = (int(0.38 * GIB) if dac_fp16 else int(0.75 * GIB)) if dac_state == "GPU_STAGED" else 0
    runner_reclaim_b = max(0, int(reclaimable_idle_runner_bytes)) if not reusing_existing_runner else 0

    if free_b >= req_b:
        return GroupAdmitDecision(
            admitted=True,
            required_bytes=req_b,
            available_bytes=free_b,
            cache_bytes=cache_b,
            ragged_snapshot_bytes=ragged_b,
            workspace_bytes=ws_b,
            reason="admitted_direct",
        )

    avail_after_flush = free_b + reclaim_cache_b
    if avail_after_flush >= req_b:
        return GroupAdmitDecision(
            admitted=True,
            required_bytes=req_b,
            available_bytes=avail_after_flush,
            cache_bytes=cache_b,
            ragged_snapshot_bytes=ragged_b,
            workspace_bytes=ws_b,
            flush_recommended=True,
            reason="admitted_after_flush",
        )

    avail_after_park = avail_after_flush + staged_dac_reclaim_b
    if staged_dac_reclaim_b > 0 and avail_after_park >= req_b:
        return GroupAdmitDecision(
            admitted=True,
            required_bytes=req_b,
            available_bytes=avail_after_park,
            cache_bytes=cache_b,
            ragged_snapshot_bytes=ragged_b,
            workspace_bytes=ws_b,
            park_staged_dac=True,
            flush_recommended=True,
            reason="admitted_after_park_staged_dac",
        )

    avail_total = avail_after_park + runner_reclaim_b
    if runner_reclaim_b > 0 and avail_total >= req_b:
        return GroupAdmitDecision(
            admitted=True,
            required_bytes=req_b,
            available_bytes=avail_total,
            cache_bytes=cache_b,
            ragged_snapshot_bytes=ragged_b,
            workspace_bytes=ws_b,
            park_staged_dac=staged_dac_reclaim_b > 0,
            evict_idle_runner=True,
            flush_recommended=True,
            reason="admitted_after_evict_runner",
        )

    return GroupAdmitDecision(
        admitted=False,
        required_bytes=req_b,
        available_bytes=avail_total,
        cache_bytes=cache_b,
        ragged_snapshot_bytes=ragged_b,
        workspace_bytes=ws_b,
        park_staged_dac=staged_dac_reclaim_b > 0,
        evict_idle_runner=runner_reclaim_b > 0,
        flush_recommended=reclaim_cache_b >= 50 * MIB,
        reason=(
            f"group_vram_exceeded (B={physical_batch}, cap={capacity}, need={req_b / GIB:.2f} GiB "
            f"[cache={cache_b / GIB:.2f}, ragged={ragged_b / GIB:.2f}, ws={ws_b / GIB:.2f}] > "
            f"avail={avail_total / GIB:.2f} GiB)"
        ),
    )


def _compute_repack_workers(
    layout: ModelLayout,
    host_avail_bytes: Optional[int],
    host_offload_bytes: int,
    forced_workers: Optional[int],
    cpu_count: Optional[int] = None,
) -> tuple[int, bool, str]:
    """Choose RAM-bounded parallel repack window size using phase-specific host peaks including codec (P1-07)."""
    default_w = min(4, max(1, (cpu_count or os.cpu_count() or 4) // 2))
    target_w = int(forced_workers) if forced_workers is not None else default_w
    if target_w < 1:
        return 1, False, f"Invalid repack_workers={target_w} (must be >= 1)"
    if host_avail_bytes is None:
        return min(4, target_w), True, ""

    # Phase-specific host peaks (P1-07):
    #   Phase 1: persistent offload + repack window temporaries (~1.25x layer streams/worker)
    #   Phase 2: persistent offload + standalone codec load peak (codec + decode-only clone overhead)
    #   Phase 3: persistent offload + codec + runtime/reference decode workspace
    per_worker_peak = int(layout.layer_streams_bytes * 5 // 4)
    host_margin = int(1.0 * GIB)
    codec_bytes = max(0, int(layout.codec_host_bytes))
    codec_load_peak = host_offload_bytes + codec_bytes + DEFAULT_CODEC_LOAD_OVERHEAD_BYTES
    runtime_host_peak = host_offload_bytes + codec_bytes + DEFAULT_HOST_RUNTIME_WORKSPACE_BYTES
    min_non_repack_req = max(codec_load_peak, runtime_host_peak) + host_margin

    if host_avail_bytes < min_non_repack_req:
        return (
            1,
            False,
            f"Host RAM insufficient for offload+codec+runtime "
            f"(available={host_avail_bytes / GIB:.2f} GiB, required>={min_non_repack_req / GIB:.2f} GiB)",
        )

    repack_headroom = host_avail_bytes - host_offload_bytes - host_margin
    if repack_headroom < per_worker_peak:
        return (
            1,
            False,
            f"Host RAM insufficient for offload+repack "
            f"(available={host_avail_bytes / GIB:.2f} GiB, required>={(host_offload_bytes + per_worker_peak + host_margin) / GIB:.2f} GiB)",
        )
    max_fit = max(1, min(4, int(repack_headroom // max(per_worker_peak, 1))))
    if forced_workers is not None and forced_workers > max_fit:
        return (
            max_fit,
            False,
            f"Forced repack_workers={forced_workers} exceeds host RAM window capacity ({max_fit})",
        )
    return min(target_w, max_fit), True, ""


def _reject_placement(
    layout: ModelLayout,
    vram_budget_bytes: int,
    reason: str,
    *,
    est_model_bytes: int = 0,
    est_host_bytes: int = 0,
    n_gpu: int = 0,
    slots: int = 0,
    use_cpu_emb: bool = True,
    dac_policy: DacPolicy = "cpu",
    dac_dtype: DacDtype = "fp32",
    win: int = 48,
    ctx: int = 48,
    runtime_reserve: int = 0,
) -> Placement:
    n_off = max(0, layout.num_layers - n_gpu)
    shared_extra = 1 if layout.is_shared_fused else 0
    return Placement(
        mode="pcie_offload" if n_off > 0 else "full_vram",
        feasible=False,
        vram_budget_bytes=vram_budget_bytes,
        moe_gpu_layers=n_gpu,
        moe_offload_layers=n_off,
        moe_cache_slots=slots,
        moe_routed_slots=max(0, slots - shared_extra) if n_off > 0 else 0,
        shared_fused=layout.is_shared_fused,
        cpu_embedding=use_cpu_emb,
        dac_policy=dac_policy,
        dac_dtype=dac_dtype,
        dac_window=win,
        dac_context=ctx,
        pin_host_streams=False,
        repack_workers=1,
        est_model_vram_bytes=est_model_bytes,
        est_host_ram_offload_bytes=est_host_bytes,
        runtime_reserve_bytes=runtime_reserve,
        rejection_reason=reason,
    )


def choose_placement(
    layout: ModelLayout,
    snap: MemorySnapshot,
    *,
    vram_budget_bytes: int = 0,
    overrides: Optional[PlacementOverrides] = None,
) -> Placement:
    """Single integer-byte feasibility & placement decision (zero silent clamping of forced overrides!)."""
    ov = overrides or PlacementOverrides()

    # 1. Validate override consistency before any arithmetic
    if ov.codec_on_cpu is True and ov.offload_codec is False:
        return _reject_placement(
            layout, vram_budget_bytes, "Contradictory overrides: codec_on_cpu=True and offload_codec=False"
        )
    if ov.moe_gpu_layers is not None and not (0 <= int(ov.moe_gpu_layers) <= layout.num_layers):
        return _reject_placement(
            layout,
            vram_budget_bytes,
            f"moe_gpu_layers={ov.moe_gpu_layers} out of range 0..{layout.num_layers}",
        )
    if ov.dac_window is not None and int(ov.dac_window) < 16:
        return _reject_placement(layout, vram_budget_bytes, f"dac_window={ov.dac_window} must be >= 16")
    if ov.dac_context is not None and int(ov.dac_context) < 0:
        return _reject_placement(layout, vram_budget_bytes, f"dac_context={ov.dac_context} must be >= 0")

    raw_dac_mode = (
        ov.dac_mode
        if ov.dac_mode is not None
        else os.environ.get("SAY_A_DAC_MODE", "stateful").strip().lower()
    )
    dac_mode: DacMode = "windowed" if raw_dac_mode == "windowed" else "stateful"
    # If caller explicitly requested a legacy windowed context >= 16 without forcing stateful, respect it
    if ov.dac_mode is None and ov.dac_context is not None and int(ov.dac_context) > 0:
        dac_mode = "windowed"
    if dac_mode == "windowed" and ov.dac_context is not None and int(ov.dac_context) < 16:
        return _reject_placement(layout, vram_budget_bytes, f"dac_context={ov.dac_context} must be >= 16 in windowed mode")
    is_stateful = dac_mode == "stateful"

    attn_b, tower_b, emb_b, meta_b = _static_component_bytes(layout, ov.w8a8_tower)
    full_static_b = attn_b + tower_b + emb_b + meta_b
    cpu_emb_static_b = attn_b + tower_b + meta_b
    full_moe_b = layout.num_layers * layout.layer_streams_bytes
    shared_extra = 1 if layout.is_shared_fused else 0
    min_slots = layout.top_k + 2 + shared_extra
    max_slots = layout.experts_per_layer - 1

    if ov.moe_cache_slots is not None and int(ov.moe_cache_slots) < 0:
        return _reject_placement(layout, vram_budget_bytes, f"moe_cache_slots={ov.moe_cache_slots} must be >= 0")

    forced_offload = (
        (ov.moe_gpu_layers is not None and int(ov.moe_gpu_layers) < layout.num_layers)
        or (ov.moe_cache_slots is not None and int(ov.moe_cache_slots) > 0)
    )

    # 2. Full-VRAM placement check (respects BOTH budget AND physical free VRAM!)
    full_free_ok = (snap.free_bytes is None) or (snap.free_bytes >= full_static_b + full_moe_b + int(2.35 * GIB))
    fits_full_vram = (
        (not forced_offload)
        and (vram_budget_bytes <= 0 or vram_budget_bytes >= full_static_b + full_moe_b + int(3.10 * GIB))
        and full_free_ok
    )
    if fits_full_vram:
        use_cpu_emb = bool(ov.cpu_embedding) if ov.cpu_embedding is not None else False
        use_codec_cpu = bool(ov.codec_on_cpu) if ov.codec_on_cpu is not None else False
        use_codec_off = bool(ov.offload_codec) if ov.offload_codec is not None else False
        dac_policy: DacPolicy = "cpu" if use_codec_cpu else ("staged_gpu" if use_codec_off else "resident_gpu")
        est_model_b = (cpu_emb_static_b if use_cpu_emb else full_static_b) + full_moe_b
        est_host_b = emb_b if use_cpu_emb else 0

        # Choose full-VRAM DAC window & precision from actual post-model VRAM headroom
        # (prevents WDDM VRAM paging spills on 24GB Windows/WSL2 GPUs with ~20-21 GiB free!).
        if ov.dac_fp16 is not None:
            allow_fp16_fallback = bool(ov.dac_fp16)
        else:
            allow_fp16_fallback = os.environ.get("SAY_A_DAC_FP32", "0").strip() != "1"
        if snap.free_bytes is not None:
            # Cap against both live free_bytes AND conservative OS dedicated ceiling (WDDM may report
            # lazily-evictable VRAM as free while throttling allocations above ~total - 2.5 GiB).
            eff_free_b = int(snap.free_bytes)
            if snap.total_bytes > 0 and snap.total_bytes <= 26 * GIB:
                eff_free_b = min(eff_free_b, max(0, int(snap.total_bytes) - int(2.50 * GIB)))
            # Reserve ~1.75 GiB for runner KV/DeltaNet/CFG caches + CUDA/HIP graph capture overhead
            avail_for_dac_b = max(0, eff_free_b - est_model_b - int(1.75 * GIB))
        elif vram_budget_bytes > 0:
            avail_for_dac_b = max(0, int(vram_budget_bytes) - est_model_b - int(2.35 * GIB))
        else:
            avail_for_dac_b = 16 * GIB

        full_dac_dtype: DacDtype = "fp32"
        if is_stateful:
            win = int(ov.dac_window) if ov.dac_window is not None else 16
            ctx = 0
            if ov.dac_fp16 is True and dac_policy != "cpu":
                full_dac_dtype = "fp16_snake32"
            elif dac_policy != "cpu":
                need_fp32_b = estimate_dac_weights_bytes(fp16=False) + estimate_dac_workspace_bytes(
                    win, 0, fp16=False, stateful=True
                )
                if need_fp32_b > avail_for_dac_b and allow_fp16_fallback:
                    full_dac_dtype = "fp16_snake32"
        elif ov.dac_window is not None or ov.dac_context is not None:
            win = int(ov.dac_window) if ov.dac_window is not None else 128
            ctx = int(ov.dac_context) if ov.dac_context is not None else 128
            if ov.dac_fp16 is True and dac_policy != "cpu":
                full_dac_dtype = "fp16_snake32"
        elif dac_policy == "cpu":
            win, ctx = 128, 128
        else:
            win, ctx = 48, 48
            candidates = (
                (256, 320, "fp32"),
                (128, 128, "fp32"),
                (64, 64, "fp32"),
                (48, 48, "fp32"),
            )
            if allow_fp16_fallback:
                candidates = candidates + ((64, 64, "fp16_snake32"), (48, 48, "fp16_snake32"))
            picked = False
            for cw, cc, cdt in candidates:
                is_f16 = cdt == "fp16_snake32"
                need_dac_b = estimate_dac_weights_bytes(fp16=is_f16) + estimate_dac_workspace_bytes(
                    cw, cc, fp16=is_f16, stateful=False
                )
                if need_dac_b <= avail_for_dac_b:
                    win, ctx, full_dac_dtype = cw, cc, cdt  # type: ignore[assignment]
                    picked = True
                    break
            if not picked:
                win, ctx = 48, 48
                full_dac_dtype = "fp16_snake32" if allow_fp16_fallback else "fp32"

        rw, rw_ok, rw_err = _compute_repack_workers(layout, snap.host_available_bytes, est_host_b, ov.repack_workers)
        if not rw_ok:
            return _reject_placement(
                layout, vram_budget_bytes, rw_err,
                est_model_bytes=est_model_b, est_host_bytes=est_host_b, n_gpu=layout.num_layers,
                use_cpu_emb=use_cpu_emb, dac_policy=dac_policy, dac_dtype=full_dac_dtype, win=win, ctx=ctx,
            )
        return Placement(
            mode="full_vram",
            feasible=True,
            vram_budget_bytes=vram_budget_bytes,
            moe_gpu_layers=layout.num_layers,
            moe_offload_layers=0,
            moe_cache_slots=0,
            moe_routed_slots=0,
            shared_fused=layout.is_shared_fused,
            cpu_embedding=use_cpu_emb,
            dac_policy=dac_policy,
            dac_dtype=full_dac_dtype,
            dac_window=win,
            dac_context=ctx,
            pin_host_streams=False,
            repack_workers=rw,
            est_model_vram_bytes=est_model_b,
            est_host_ram_offload_bytes=est_host_b,
            runtime_reserve_bytes=int(2.35 * GIB),
            dac_mode=dac_mode,
        )

    # 3. PCIe Offload Mode (6G / 8G / 10G / 12G / 16G / 20G GPUs)
    use_cpu_emb = True if ov.cpu_embedding is None else bool(ov.cpu_embedding)
    win = int(ov.dac_window) if ov.dac_window is not None else (16 if is_stateful else 48)
    ctx = 0 if is_stateful else (int(ov.dac_context) if ov.dac_context is not None else 48)
    static_b = cpu_emb_static_b if use_cpu_emb else full_static_b

    # Continuous OS reserve when live `free_bytes` is unavailable (zero discontinuous GB cliffs)
    os_reserve_b = min(int(1.25 * GIB), max(int(0.88 * GIB), int(vram_budget_bytes // 10))) if vram_budget_bytes > 0 else int(0.88 * GIB)
    has_vram_constraint = (vram_budget_bytes > 0) or (snap.free_bytes is not None)
    usable_vram_b = max(0, vram_budget_bytes - os_reserve_b) if vram_budget_bytes > 0 else 0
    if snap.free_bytes is not None:
        # Reserve 0.50 GiB for CUDA 12/13 + Triton + cuBLAS driver context created during model load
        free_usable_b = max(0, int(snap.free_bytes) - int(0.50 * GIB))
        usable_vram_b = min(usable_vram_b, free_usable_b) if vram_budget_bytes > 0 else free_usable_b

    if ov.dac_fp16 is not None:
        dac_fp16 = bool(ov.dac_fp16)
    else:
        dac_fp16 = os.environ.get("SAY_A_DAC_FP32", "0").strip() != "1"

    # Compute window-aware runtime peaks directly from DAC weights + activation workspace + runner KV/overhead
    dac_ws_b = estimate_dac_workspace_bytes(win, ctx, fp16=dac_fp16, stateful=is_stateful)
    dac_wt_b = estimate_dac_weights_bytes(fp16=dac_fp16)
    offload_dac_peak_b = max(int(1.55 * GIB) if dac_fp16 else int(2.25 * GIB), dac_wt_b + dac_ws_b + int(0.42 * GIB))
    resident_dac_peak_b = max(int(1.80 * GIB) if dac_fp16 else int(2.55 * GIB), dac_wt_b + dac_ws_b + int(0.68 * GIB))
    cpu_dac_peak_b = int(0.95 * GIB)

    # Pure byte feasibility for GPU DAC vs CPU DAC (no hardcoded 6.8 GiB / 8.2 GiB GPU thresholds):
    # GPU DAC is only worthwhile over CPU DAC when MoE cache still keeps >= 24 routed slots/layer.
    min_gpu_dac_moe_b = layout.num_layers * max(min_slots, 24 + shared_extra) * layout.expert_bytes
    min_resident_moe_b = layout.num_layers * (64 + shared_extra) * layout.expert_bytes

    if ov.codec_on_cpu is not None:
        use_codec_cpu = bool(ov.codec_on_cpu)
    else:
        use_codec_cpu = has_vram_constraint and (usable_vram_b - static_b - offload_dac_peak_b) < min_gpu_dac_moe_b

    if ov.offload_codec is not None:
        use_codec_off = bool(ov.offload_codec)
    elif use_codec_cpu:
        use_codec_off = True
    else:
        use_codec_off = not (has_vram_constraint and (usable_vram_b - static_b - resident_dac_peak_b) >= min_resident_moe_b)

    dac_policy = "cpu" if use_codec_cpu else ("staged_gpu" if use_codec_off else "resident_gpu")
    dac_dtype: DacDtype = "fp16_snake32" if (dac_fp16 and dac_policy != "cpu") else "fp32"
    runtime_peak_b = (
        cpu_dac_peak_b
        if dac_policy == "cpu"
        else (resident_dac_peak_b if dac_policy == "resident_gpu" else offload_dac_peak_b)
    )

    moe_budget_b = max(0, usable_vram_b - static_b - runtime_peak_b) if has_vram_constraint else int(1.85 * GIB)

    # Strict override check (never silently clamp an out-of-range forced slot count!)
    if ov.moe_gpu_layers is not None and ov.moe_cache_slots is not None:
        n_gpu = int(ov.moe_gpu_layers)
        n_off = layout.num_layers - n_gpu
        slots = int(ov.moe_cache_slots)
        if n_off > 0 and not (min_slots <= slots <= max_slots):
            return _reject_placement(
                layout, vram_budget_bytes, f"Forced moe_cache_slots={slots} outside legal {min_slots}..{max_slots}"
            )
        if n_off == 0:
            slots = 0
    elif ov.moe_gpu_layers is not None:
        n_gpu = int(ov.moe_gpu_layers)
        n_off = layout.num_layers - n_gpu
        if n_off == 0:
            slots = 0
        else:
            rem_b = max(n_off * min_slots * layout.expert_bytes, moe_budget_b - n_gpu * layout.layer_streams_bytes)
            slots = max(min_slots, min(max_slots, int(rem_b // (n_off * layout.expert_bytes))))
    elif ov.moe_cache_slots is not None:
        slots = int(ov.moe_cache_slots)
        if not (min_slots <= slots <= max_slots):
            return _reject_placement(
                layout, vram_budget_bytes, f"Forced moe_cache_slots={slots} outside legal {min_slots}..{max_slots}"
            )
        slot_layer_b = slots * layout.expert_bytes
        if moe_budget_b <= layout.num_layers * slot_layer_b:
            n_gpu = 0
        else:
            denom = max(1, layout.layer_streams_bytes - slot_layer_b)
            n_gpu = max(0, min(layout.num_layers - 1, int((moe_budget_b - layout.num_layers * slot_layer_b) // denom)))
    else:
        target_slots = (80 if moe_budget_b >= (full_moe_b // 2) else 64) + shared_extra
        target_layer_b = target_slots * layout.expert_bytes
        if moe_budget_b >= layout.num_layers * target_layer_b:
            extra_b = moe_budget_b - layout.num_layers * target_layer_b
            denom = max(1, layout.layer_streams_bytes - target_layer_b)
            n_gpu = max(0, min(layout.num_layers - 1, int(extra_b // denom)))
            n_off = layout.num_layers - n_gpu
            rem_b = max(n_off * min_slots * layout.expert_bytes, moe_budget_b - n_gpu * layout.layer_streams_bytes)
            slots = max(min_slots, min(max_slots, int(rem_b // (n_off * layout.expert_bytes))))
        else:
            n_gpu = 0
            n_off = layout.num_layers
            slots = max(min_slots, min(max_slots, int(moe_budget_b // (n_off * layout.expert_bytes))))

    n_off = layout.num_layers - n_gpu
    est_moe_b = n_gpu * layout.layer_streams_bytes + n_off * slots * layout.expert_bytes
    est_model_b = static_b + est_moe_b
    est_host_b = n_off * layout.layer_streams_bytes + (emb_b if use_cpu_emb else 0)

    # Check pinned memory limit if caller forced pin_experts=True
    use_pin = bool(ov.pin_experts) if ov.pin_experts is not None else False
    if use_pin and snap.pinned_available_bytes is not None and n_off * layout.layer_streams_bytes > snap.pinned_available_bytes:
        return _reject_placement(
            layout,
            vram_budget_bytes,
            f"Pinned host memory insufficient for pin_experts=True "
            f"(need={(n_off * layout.layer_streams_bytes) / GIB:.2f} GiB > avail={snap.pinned_available_bytes / GIB:.2f} GiB)",
            est_model_bytes=est_model_b,
            est_host_bytes=est_host_b,
            n_gpu=n_gpu,
            slots=slots,
            use_cpu_emb=use_cpu_emb,
            dac_policy=dac_policy,
            dac_dtype=dac_dtype,
            win=win,
            ctx=ctx,
            runtime_reserve=runtime_peak_b,
        )

    # Strict feasibility check against the FULL selected runtime_peak_b (P1-06)!
    # If DAC policy was NOT explicitly pinned by the caller, step down explicitly to a lower-VRAM
    # DAC policy when that makes the placement fit; otherwise reject cleanly.
    if has_vram_constraint and usable_vram_b < (est_model_b + runtime_peak_b):
        if dac_policy == "resident_gpu" and ov.offload_codec is None:
            dac_policy = "staged_gpu"
            runtime_peak_b = offload_dac_peak_b
        if usable_vram_b < (est_model_b + runtime_peak_b) and dac_policy != "cpu" and ov.codec_on_cpu is None and ov.offload_codec is not False:
            dac_policy = "cpu"
            dac_dtype = "fp32"
            runtime_peak_b = cpu_dac_peak_b
    if has_vram_constraint and usable_vram_b < (est_model_b + runtime_peak_b):
        return _reject_placement(
            layout,
            vram_budget_bytes,
            f"GPU VRAM insufficient for selected placement "
            f"(usable={usable_vram_b / GIB:.2f} GiB < model={est_model_b / GIB:.2f} + runtime={runtime_peak_b / GIB:.2f} GiB)",
            est_model_bytes=est_model_b,
            est_host_bytes=est_host_b,
            n_gpu=n_gpu,
            slots=slots,
            use_cpu_emb=use_cpu_emb,
            dac_policy=dac_policy,
            dac_dtype=dac_dtype,
            win=win,
            ctx=ctx,
            runtime_reserve=runtime_peak_b,
        )

    rw, rw_ok, rw_err = _compute_repack_workers(layout, snap.host_available_bytes, est_host_b, ov.repack_workers)
    if not rw_ok:
        return _reject_placement(
            layout,
            vram_budget_bytes,
            rw_err,
            est_model_bytes=est_model_b,
            est_host_bytes=est_host_b,
            n_gpu=n_gpu,
            slots=slots,
            use_cpu_emb=use_cpu_emb,
            dac_policy=dac_policy,
            dac_dtype=dac_dtype,
            win=win,
            ctx=ctx,
            runtime_reserve=runtime_peak_b,
        )

    return Placement(
        mode="pcie_offload" if n_off > 0 else "full_vram",
        feasible=True,
        vram_budget_bytes=vram_budget_bytes,
        moe_gpu_layers=n_gpu,
        moe_offload_layers=n_off,
        moe_cache_slots=slots,
        moe_routed_slots=max(0, slots - shared_extra) if n_off > 0 else 0,
        shared_fused=layout.is_shared_fused,
        cpu_embedding=use_cpu_emb,
        dac_policy=dac_policy,
        dac_dtype=dac_dtype,
        dac_window=win,
        dac_context=ctx,
        pin_host_streams=use_pin,
        repack_workers=rw,
        est_model_vram_bytes=est_model_b,
        est_host_ram_offload_bytes=est_host_b,
        runtime_reserve_bytes=runtime_peak_b,
        dac_mode=dac_mode,
    )


def admit_dac(
    placement: Placement,
    snap: MemorySnapshot,
    *,
    current_state: DacState,
    is_cuda: bool,
    force_gpu: bool = False,
) -> AdmitDecision:
    """Pure phase-aware DAC admission decision (checks workspace even when GPU_RESIDENT!)."""
    if not is_cuda or placement.dac_policy == "cpu":
        if force_gpu:
            return AdmitDecision("reject", 0, "gpu_dac_unavailable", "fp32")
        return AdmitDecision("cpu", 0, "cpu_configured", "fp32")

    if current_state == "CPU_STICKY":
        if force_gpu:
            return AdmitDecision("reject", 0, "cpu_sticky_after_oom", "fp32")
        return AdmitDecision("cpu", 0, "cpu_sticky_after_oom", "fp32")

    if snap.free_bytes is None:
        if force_gpu:
            return AdmitDecision("reject", 0, "unknown_free_vram", "fp32")
        return AdmitDecision("cpu", 0, "unknown_free_vram", "fp32")

    free_b = max(0, int(snap.free_bytes))
    flush_rec = snap.reclaimable_cache_bytes >= 50 * MIB
    fp16 = placement.dac_dtype == "fp16_snake32"
    ws_need = estimate_dac_workspace_bytes(
        placement.dac_window,
        placement.dac_context,
        fp16=fp16,
        stateful=(placement.dac_mode == "stateful"),
    )

    if current_state == "GPU_RESIDENT":
        if free_b >= ws_need:
            return AdmitDecision("admit", ws_need, "resident_gpu", placement.dac_dtype)
        # Never blindly run GPU DAC when resident workspace headroom is short!
        return AdmitDecision(
            "reject" if force_gpu else "park",
            ws_need,
            "resident_workspace_shortage",
            "fp32",
            flush_recommended=flush_rec,
        )

    if current_state == "GPU_STAGED":
        if free_b >= ws_need:
            return AdmitDecision("admit", ws_need, "staged_gpu_already_loaded", placement.dac_dtype)
        return AdmitDecision(
            "reject" if force_gpu else "park",
            ws_need,
            "staged_workspace_shortage",
            "fp32",
            flush_recommended=flush_rec,
        )

    # current_state == "CPU_READY": need weights + window-proportional activation workspace
    staged_need = estimate_dac_weights_bytes(fp16=fp16) + ws_need
    if free_b >= staged_need:
        return AdmitDecision("admit", staged_need, "staged_gpu", placement.dac_dtype)
    return AdmitDecision(
        "reject" if force_gpu else "cpu",
        staged_need,
        "cpu_vram_fallback",
        "fp32",
        flush_recommended=flush_rec,
    )


def admit_ref_encoder(
    max_duration_s: float,
    placement: Placement,
    snap: MemorySnapshot,
    *,
    is_cuda: bool,
) -> AdmitDecision:
    """Duration-aware reference encoder admission (790 MiB weights + ~45 MiB/s FP32 conv activations)."""
    if not is_cuda or placement.dac_policy == "cpu" or snap.free_bytes is None:
        return AdmitDecision("cpu", 0, "ref_enc_cpu", "fp32")
    need_b = int((1.45 + 0.045 * max(0.0, float(max_duration_s))) * GIB)
    free_b = max(0, int(snap.free_bytes))
    flush_rec = snap.reclaimable_cache_bytes >= 50 * MIB
    if free_b >= need_b:
        return AdmitDecision("admit", need_b, "ref_enc_gpu", "fp32")
    return AdmitDecision("cpu", need_b, "ref_enc_cpu_vram", "fp32", flush_recommended=flush_rec)


def placement_to_legacy_dict(p: Placement) -> Dict[str, Any]:
    """Lossless compatibility projection matching `compute_fitq_offload_plan()` dictionary shape."""
    return {
        "mode": p.mode,
        "feasible": p.feasible,
        "rejection_reason": p.rejection_reason,
        "vram_budget_gib": round(p.vram_budget_bytes / float(GIB), 2),
        "moe_gpu_layers": p.moe_gpu_layers,
        "moe_offload_layers": p.moe_offload_layers,
        "moe_cache_slots": p.moe_cache_slots,
        "moe_routed_slots": p.moe_routed_slots,
        "shared_fused": p.shared_fused,
        "cpu_embedding": p.cpu_embedding,
        "offload_codec": p.offload_codec,
        "codec_on_cpu": p.codec_on_cpu,
        "resident_decode_codec": p.resident_decode_codec,
        "dac_fp16": p.dac_fp16,
        "dac_mode": p.dac_mode,
        "dac_window": p.dac_window,
        "dac_context": p.dac_context,
        "pin_host_streams": p.pin_host_streams,
        "repack_workers": p.repack_workers,
        "est_model_vram_gib": round(p.est_model_vram_bytes / float(GIB), 2),
        "est_host_ram_offload_gib": round(p.est_host_ram_offload_bytes / float(GIB), 2),
    }


def compute_fitq_offload_plan(
    vram_budget_gib: float,
    num_layers: int,
    num_experts: int,
    top_k: int,
    primary_code: str,
    attn_is_w8: bool,
    emb_is_int8: bool,
    w8a8_tower: bool = True,
    moe_gpu_layers: Optional[int] = None,
    moe_cache_slots: Optional[int] = None,
    cpu_embedding: Optional[bool] = None,
    offload_codec: Optional[bool] = None,
    codec_on_cpu: Optional[bool] = None,
    dac_window: Optional[int] = None,
    dac_context: Optional[int] = None,
    pin_experts: Optional[bool] = None,
    non_moe_linear_gib: Optional[float] = None,
    shared_fused: Optional[bool] = None,
    free_vram_gib: Optional[float] = None,
    host_available_gib: Optional[float] = None,
) -> Dict[str, Any]:
    """Pure projection over `choose_placement()` preserving exact public signature."""
    layout = ModelLayout(
        num_layers=int(num_layers),
        num_experts=int(num_experts),
        top_k=int(top_k),
        primary_code=str(primary_code),
        attn_is_w8=bool(attn_is_w8),
        emb_is_int8=bool(emb_is_int8),
        non_moe_linear_bytes=int(round(non_moe_linear_gib * GIB)) if non_moe_linear_gib is not None else None,
        shared_fused=shared_fused,
    )
    snap = MemorySnapshot(
        device="plan",
        total_bytes=int(round(max(0.0, float(vram_budget_gib)) * GIB)),
        free_bytes=int(round(max(0.0, float(free_vram_gib)) * GIB)) if free_vram_gib is not None else None,
        host_available_bytes=(
            int(round(max(0.0, float(host_available_gib)) * GIB)) if host_available_gib is not None else None
        ),
        monotonic_ns=time.monotonic_ns(),
    )
    ov = PlacementOverrides(
        w8a8_tower=bool(w8a8_tower),
        moe_gpu_layers=moe_gpu_layers,
        moe_cache_slots=moe_cache_slots,
        cpu_embedding=cpu_embedding,
        offload_codec=offload_codec,
        codec_on_cpu=codec_on_cpu,
        dac_window=dac_window,
        dac_context=dac_context,
        pin_experts=pin_experts,
    )
    placement = choose_placement(
        layout,
        snap,
        vram_budget_bytes=int(round(max(0.0, float(vram_budget_gib)) * GIB)),
        overrides=ov,
    )
    return placement_to_legacy_dict(placement)
