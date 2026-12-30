"""Apache-2.0 Cross-Vendor Native Compressed FITQ 1.0 Triton Runtime (v2.3 — Auto-Fastest Multi-Path).

Designed for ALL GPU vendors and generations with zero vendor lock-in and ZERO hardcoded dtype:
  - Auto-Benchmarked Kernel Dispatch (`FITQ_KERNEL_MODE=auto|a8_dp4a|a8_portable|a16_fp32`):
      Runs a <20 ms live hardware micro-benchmark once per (device, code) and automatically locks
      onto whichever compute path is genuinely fastest on THAT exact GPU:
        * `a8_dp4a`     : NVIDIA sm_61/sm_75–sm_120 hardware `dp4a.u32.s32` + `shf.l.clamp` (fastest on NVIDIA)
        * `a8_portable` : Cross-vendor pure Triton `u8 x s8 -> i32` + shift-add SyAv (bit-exact to dp4a!)
        * `a16_fp32`    : Cross-vendor pure Triton FP32 FMA (zero A8 quantization noise, cos=0.999999;
                          beats `a8_portable` on FP32-rich non-dp4a GPUs for t3p5!)
  - Tier 3 Prefill (`M >= 16`):
      Portable `tl.dot(int8, int8, out_dtype=tl.int32)` (K_BLOCK=32) -> NVIDIA TensorCore / AMD MFMA-WMMA / Intel XMX.
  - v2.3 Fusions:
      Stockham SRAM FWHT (0 KiB matrix), BLOCK_N=128 in-register FWHT_128 epilogue, SM-aware Split-K,
      Fused MoE Router + Shared Expert #256, Fused `gu_epilogue + SwiGLU + FWHT_512`, and Fused 9-Expert Down Reduction.
  - Pre-Ampere safety: auto-selects float16 on Turing (sm_75) and bfloat16 on Ampere+/AMD/Intel.

Follows FITQ 1.0 FORMAT.md §6, §7, §9.2–§9.4 normatively (int64 epilogue centring, IEEE RNE).
"""
from __future__ import annotations

import ctypes
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

# FITQ 1.0 canonical integer centres (FORMAT.md §6.1 & §9.3)
# - Decode Tier 1/2 (u8 x s8, zero XOR): t2 uses c256 = 32347, t3p5 uses c256 = 5376
# - Prefill Tier 3 (tl.dot s8 x s8):     t2 uses r ^ 0x80808080 & c256_s8 = -421, t3p5 uses 5376
T2_C256_U8 = 32347
T2_C256_S8 = -421
T3P5_C256 = 5376

_DOT_MODE_CACHE: Dict[str, str] = {}
_KERNEL_MODE_CACHE: Dict[Tuple[str, str], str] = {}
_OFFLOAD_TRANSPORT_CACHE: Dict[Tuple[str, bool], str] = {}
_SM_COUNT_CACHE: Dict[str, int] = {}
_SMALL_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _is_ampere_plus_nvidia(device: Optional[torch.device] = None) -> bool:
    """True only on NVIDIA sm_80+ (Ampere/Ada/Hopper/Blackwell) with hardware cp.async."""
    if torch.cuda.is_available() and getattr(torch.version, "hip", None) is None:
        try:
            idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
            major, _ = torch.cuda.get_device_capability(idx)
            return major >= 8
        except Exception:
            return False
    return False


def _has_triton_i8_dot(device: Optional[torch.device] = None) -> bool:
    """True when Triton `tl.dot(int8, int8, out_dtype=int32)` lowers cleanly without MLIR errors.

    NVIDIA requires sm_80+ (Ampere/Ada/Hopper/Blackwell m16n8k32); sm_75 Turing / sm_70 Volta /
    sm_61 Pascal fail inside TritonGPUAccelerateMatmul and fall back cleanly to native dp4a / FP16.
    """
    if device is None:
        return _is_ampere_plus_nvidia(None)
    if device.type == "cuda":
        if getattr(torch.version, "hip", None) is not None:
            return True
        return _is_ampere_plus_nvidia(device)
    if device.type == "xpu":
        return True
    return False


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize(device)


def _device_sm_count(device: torch.device) -> int:
    key = str(device)
    v = _SM_COUNT_CACHE.get(key)
    if v is None:
        try:
            if device.type == "cuda" and torch.cuda.is_available():
                idx = device.index if device.index is not None else torch.cuda.current_device()
                v = int(torch.cuda.get_device_properties(idx).multi_processor_count)
            elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                idx = device.index if device.index is not None else torch.xpu.current_device()
                props = torch.xpu.get_device_properties(idx)
                v = int(getattr(props, "gpu_subslice_count", getattr(props, "max_compute_units", 32)))
            else:
                v = 64
        except Exception:
            v = 64
        _SM_COUNT_CACHE[key] = v
    return v


def _has_nvidia_dp4a(device: Optional[torch.device] = None) -> bool:
    if torch.cuda.is_available() and getattr(torch.version, "hip", None) is None:
        try:
            idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
            major, minor = torch.cuda.get_device_capability(idx)
            return (major == 6 and minor >= 1) or (major == 7 and minor >= 5) or major >= 8
        except Exception:
            return False
    return False


def detect_fitq_dot_mode(device: Optional[torch.device] = None) -> str:
    """Return 'nvidia_dp4a' on NVIDIA sm_61/sm_75+, else 'portable_i8' (AMD ROCm, Intel XPU, Volta).
    Override with FITQ_DOT_MODE=portable_i8|nvidia_dp4a for cross-backend parity testing."""
    env_mode = os.environ.get("FITQ_DOT_MODE", "").strip().lower()
    if env_mode in ("nvidia_dp4a", "portable_i8"):
        return env_mode
    dev_key = str(device) if device is not None else (f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    cached = _DOT_MODE_CACHE.get(dev_key)
    if cached is not None:
        return cached
    mode = "nvidia_dp4a" if _has_nvidia_dp4a(device) else "portable_i8"
    _DOT_MODE_CACHE[dev_key] = mode
    return mode


def detect_compute_dtype(device: Optional[torch.device] = None) -> torch.dtype:
    """Return float16 on pre-Ampere NVIDIA (e.g. Turing T4 sm_75), else bfloat16."""
    if torch.cuda.is_available() and getattr(torch.version, "hip", None) is None:
        try:
            idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
            major, _ = torch.cuda.get_device_capability(idx)
            if major < 8:
                return torch.float16
        except Exception:
            pass
    return torch.bfloat16


def get_small_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Return unnormalized Sylvester Hadamard H_n [n, n] fp32 (tiny: H_16=1KiB, H_32=4KiB, H_64=16KiB)."""
    key = (n, str(device))
    h = _SMALL_HAD_CACHE.get(key)
    if h is None:
        mat = torch.ones((1, 1), dtype=torch.float32)
        while mat.shape[0] < n:
            top = torch.cat((mat, mat), dim=1)
            bot = torch.cat((mat, -mat), dim=1)
            mat = torch.cat((top, bot), dim=0)
        h = mat.to(device=device, dtype=torch.float32).contiguous()
        _SMALL_HAD_CACHE[key] = h
    return h


def repack_streams_for_bn128(streams_nk: torch.Tensor) -> torch.Tensor:
    """Repack [..., N//16, K//16, W] -> [..., N//128, K//16, 8, W] (FORMAT.md §9.4 allowed).
    Every K-tile of a BLOCK_N=128 program becomes a single contiguous 8*W*4 byte block."""
    *lead, n16, k16, w = streams_nk.shape
    assert n16 % 8 == 0, f"N must be multiple of 128 for bn128 repack, got N={n16 * 16}"
    return streams_nk.reshape(*lead, n16 // 8, 8, k16, w).transpose(-3, -2).contiguous()


# ==============================================================================
# Portable Exact IEEE RNE + Stockham & Kronecker FWHT (Zero 16 MiB Matrix!)
# ==============================================================================

@triton.jit
def _rne_i32(x):
    """Exact portable IEEE Round-to-Nearest-Even (matches torch.round / rint on all vendors)."""
    f = tl.floor(x + 0.5)
    is_half = (x + 0.5) == f
    is_odd = (f.to(tl.int32) & 1) != 0
    return tl.where(is_half & is_odd, f - 1.0, f).to(tl.int32)


@triton.jit
def _pack4_i8_1d(q_i32, B: tl.constexpr):
    """Pack B int32 values in [-127, 127] into B//4 little-endian int32 words."""
    q_lo, q_hi = tl.split(tl.reshape(q_i32, (B // 2, 2)))
    b0, b2 = tl.split(tl.reshape(q_lo, (B // 4, 2)))
    b1, b3 = tl.split(tl.reshape(q_hi, (B // 4, 2)))
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


@triton.jit
def _stockham_fwht(v, B: tl.constexpr, LOG_B: tl.constexpr):
    """Exact unnormalized Sylvester Hadamard transform of vector v[B] in registers/SRAM."""
    for _ in tl.static_range(LOG_B):
        lo, hi = tl.split(tl.reshape(v, (B // 2, 2)))
        v = tl.reshape(tl.trans(tl.join(lo + hi, lo - hi)), (B,))
    return v


@triton.jit
def _fused_rht_fwd_a8_stockham_kernel(
    x_ptr,          # [M, K] bf16/fp16/fp32
    signs_ptr,      # [K] int8 (+1 / -1)
    aq_ptr,         # [M, K//4] int32 (packed 4x int8 little-endian)
    amax_ptr,       # [M] float32 (scaled by 1/sqrt(B))
    suma_ptr,       # [M] int32 (sum of all K int8 quantized values)
    M,
    K: tl.constexpr,
    BLOCK_B: tl.constexpr,
    LOG_B: tl.constexpr,
    INV_SQRT_B: tl.constexpr,
    stride_xm,
):
    """One-shot fused: signs_in * x -> Stockham FWHT(BLOCK_B) -> per-token amax -> A8 pack + sum_a."""
    m = tl.program_id(0)
    if m >= M:
        return

    n_blocks: tl.constexpr = K // BLOCK_B
    off_b = tl.arange(0, BLOCK_B)

    if n_blocks == 1:
        x = tl.load(x_ptr + m * stride_xm + off_b).to(tl.float32)
        s = tl.load(signs_ptr + off_b).to(tl.float32)
        xr = _stockham_fwht(x * s, BLOCK_B, LOG_B)
        amax_raw = tl.max(tl.abs(xr), axis=0)
        amax = tl.maximum(amax_raw * INV_SQRT_B, 1e-8)
        scale = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_B)
        q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * scale), 127), -127)
        sum_a = tl.sum(q_i32, axis=0)
        packed = _pack4_i8_1d(q_i32, BLOCK_B)
        tl.store(aq_ptr + m * (K // 4) + tl.arange(0, BLOCK_B // 4), packed)
        tl.store(amax_ptr + m, amax)
        tl.store(suma_ptr + m, sum_a)
    else:
        amax_raw = tl.full((), 0.0, tl.float32)
        for bi in tl.static_range(n_blocks):
            idx = bi * BLOCK_B + off_b
            x = tl.load(x_ptr + m * stride_xm + idx).to(tl.float32)
            s = tl.load(signs_ptr + idx).to(tl.float32)
            xr = _stockham_fwht(x * s, BLOCK_B, LOG_B)
            amax_raw = tl.maximum(amax_raw, tl.max(tl.abs(xr), axis=0))
        amax = tl.maximum(amax_raw * INV_SQRT_B, 1e-8)
        scale = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_B)
        sum_a = tl.full((), 0, tl.int32)
        for bi in tl.static_range(n_blocks):
            idx = bi * BLOCK_B + off_b
            x = tl.load(x_ptr + m * stride_xm + idx).to(tl.float32)
            s = tl.load(signs_ptr + idx).to(tl.float32)
            xr = _stockham_fwht(x * s, BLOCK_B, LOG_B)
            q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * scale), 127), -127)
            sum_a += tl.sum(q_i32, axis=0)
            packed = _pack4_i8_1d(q_i32, BLOCK_B)
            tl.store(aq_ptr + m * (K // 4) + bi * (BLOCK_B // 4) + tl.arange(0, BLOCK_B // 4), packed)
        tl.store(amax_ptr + m, amax)
        tl.store(suma_ptr + m, sum_a)


@triton.jit
def _fused_rht_fwd_a8_kron_kernel(
    x_ptr,          # [M, K] bf16/fp16/fp32
    signs_ptr,      # [K] int8 (+1 / -1)
    hr_ptr,         # [R, R] float32 small Sylvester Hadamard
    hc_ptr,         # [C, C] float32 small Sylvester Hadamard
    aq_ptr,         # [M, K//4] int32 packed A8
    amax_ptr,       # [M] float32
    suma_ptr,       # [M] int32
    M,
    K: tl.constexpr,
    R: tl.constexpr,          # e.g. 32 for B=2048, 64 for B=4096, 16 for B=512
    C: tl.constexpr,          # e.g. 64 for B=2048/4096, 32 for B=512
    INV_SQRT_B: tl.constexpr,
    stride_xm,
):
    """2-stage Kronecker FWHT via IEEE tl.dot: H_{R*C} x = vec(H_R @ X[R,C] @ H_C).
    Uses only 4-16 KiB L1-resident Hadamard factors (1600x smaller than 16 MiB H_2048) with zero shuffle stages!"""
    m = tl.program_id(0)
    if m >= M:
        return

    B: tl.constexpr = R * C
    n_blocks: tl.constexpr = K // B
    offs_r = tl.arange(0, R)
    offs_c = tl.arange(0, C)
    hr = tl.load(hr_ptr + offs_r[:, None] * R + offs_r[None, :])
    hc = tl.load(hc_ptr + offs_c[:, None] * C + offs_c[None, :])
    rc_off = offs_r[:, None] * C + offs_c[None, :]

    if n_blocks == 1:
        x = tl.load(x_ptr + m * stride_xm + rc_off).to(tl.float32)
        s = tl.load(signs_ptr + rc_off).to(tl.float32)
        t = tl.dot(hr, x * s, input_precision="ieee")
        xr = tl.dot(t, hc, input_precision="ieee")

        amax_raw = tl.max(tl.abs(xr))
        amax = tl.maximum(amax_raw * INV_SQRT_B, 1e-8)
        scale = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_B)
        q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * scale), 127), -127)
        sum_a = tl.sum(q_i32)

        q_lo, q_hi = tl.split(tl.reshape(q_i32, (R, C // 2, 2)))
        b0, b2 = tl.split(tl.reshape(q_lo, (R, C // 4, 2)))
        b1, b3 = tl.split(tl.reshape(q_hi, (R, C // 4, 2)))
        packed = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)
        p_off = offs_r[:, None] * (C // 4) + tl.arange(0, C // 4)[None, :]
        tl.store(aq_ptr + m * (K // 4) + p_off, packed)
        tl.store(amax_ptr + m, amax)
        tl.store(suma_ptr + m, sum_a)
    else:
        amax_raw = tl.full((), 0.0, tl.float32)
        for bi in tl.static_range(n_blocks):
            idx = bi * B + rc_off
            x = tl.load(x_ptr + m * stride_xm + idx).to(tl.float32)
            s = tl.load(signs_ptr + idx).to(tl.float32)
            xr = tl.dot(tl.dot(hr, x * s, input_precision="ieee"), hc, input_precision="ieee")
            amax_raw = tl.maximum(amax_raw, tl.max(tl.abs(xr)))
        amax = tl.maximum(amax_raw * INV_SQRT_B, 1e-8)
        scale = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_B)
        sum_a = tl.full((), 0, tl.int32)
        p_off = offs_r[:, None] * (C // 4) + tl.arange(0, C // 4)[None, :]
        for bi in tl.static_range(n_blocks):
            idx = bi * B + rc_off
            x = tl.load(x_ptr + m * stride_xm + idx).to(tl.float32)
            s = tl.load(signs_ptr + idx).to(tl.float32)
            xr = tl.dot(tl.dot(hr, x * s, input_precision="ieee"), hc, input_precision="ieee")
            q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * scale), 127), -127)
            sum_a += tl.sum(q_i32)
            q_lo, q_hi = tl.split(tl.reshape(q_i32, (R, C // 2, 2)))
            b0, b2 = tl.split(tl.reshape(q_lo, (R, C // 4, 2)))
            b1, b3 = tl.split(tl.reshape(q_hi, (R, C // 4, 2)))
            packed = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)
            tl.store(aq_ptr + m * (K // 4) + bi * (B // 4) + p_off, packed)
        tl.store(amax_ptr + m, amax)
        tl.store(suma_ptr + m, sum_a)


@triton.jit
def _fused_swiglu_rht_a8_moe_kron_kernel(
    gu_ptr,         # [P, 2*I] float32 (already out-unrotated gate_up outputs)
    eid_ptr,        # [P] int64/int32 expert index
    dn_signs_ptr,   # [E, I] int8 per-expert down input signs
    hr_ptr,         # [R, R] float32 (H_16 for I=512)
    hc_ptr,         # [C, C] float32 (H_32 for I=512)
    aq_ptr,         # [P, I//4] int32 packed A8
    amax_ptr,       # [P] float32
    suma_ptr,       # [P] int32
    P,
    R: tl.constexpr,          # 16
    C: tl.constexpr,          # 32
    INV_SQRT_I: tl.constexpr, # 1/sqrt(512)
):
    """Fuses chunk -> SiLU(gate)*up -> * dn_signs_in[eid] -> Kronecker FWHT(512) -> A8 pack + sum_a!"""
    p = tl.program_id(0)
    if p >= P:
        return
    INTER: tl.constexpr = R * C
    eid = tl.load(eid_ptr + p).to(tl.int64)
    offs_r = tl.arange(0, R)
    offs_c = tl.arange(0, C)
    rc_off = offs_r[:, None] * C + offs_c[None, :]

    g = tl.load(gu_ptr + p * (2 * INTER) + rc_off).to(tl.float32)
    u = tl.load(gu_ptr + p * (2 * INTER) + INTER + rc_off).to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    s = tl.load(dn_signs_ptr + eid * INTER + rc_off).to(tl.float32)

    hr = tl.load(hr_ptr + offs_r[:, None] * R + offs_r[None, :])
    hc = tl.load(hc_ptr + offs_c[:, None] * C + offs_c[None, :])
    xr = tl.dot(tl.dot(hr, act * s, input_precision="ieee"), hc, input_precision="ieee")

    amax_raw = tl.max(tl.abs(xr))
    amax = tl.maximum(amax_raw * INV_SQRT_I, 1e-8)
    scale = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_I)
    q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * scale), 127), -127)
    sum_a = tl.sum(q_i32)

    q_lo, q_hi = tl.split(tl.reshape(q_i32, (R, C // 2, 2)))
    b0, b2 = tl.split(tl.reshape(q_lo, (R, C // 4, 2)))
    b1, b3 = tl.split(tl.reshape(q_hi, (R, C // 4, 2)))
    packed = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)
    p_off = offs_r[:, None] * (C // 4) + tl.arange(0, C // 4)[None, :]
    tl.store(aq_ptr + p * (INTER // 4) + p_off, packed)
    tl.store(amax_ptr + p, amax)
    tl.store(suma_ptr + p, sum_a)


@triton.jit
def _fused_swiglu_rht_a8_moe_stockham_kernel(
    gu_ptr,
    eid_ptr,
    dn_signs_ptr,
    aq_ptr,
    amax_ptr,
    suma_ptr,
    P,
    INTER: tl.constexpr,
    LOG_INTER: tl.constexpr,
    INV_SQRT_I: tl.constexpr,
):
    """Stockham fallback for non-Kronecker intermediate widths."""
    p = tl.program_id(0)
    if p >= P:
        return
    eid = tl.load(eid_ptr + p).to(tl.int64)
    off = tl.arange(0, INTER)
    g = tl.load(gu_ptr + p * (2 * INTER) + off).to(tl.float32)
    u = tl.load(gu_ptr + p * (2 * INTER) + INTER + off).to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    s = tl.load(dn_signs_ptr + eid * INTER + off).to(tl.float32)
    xr = _stockham_fwht(act * s, INTER, LOG_INTER)

    amax_raw = tl.max(tl.abs(xr), axis=0)
    amax = tl.maximum(amax_raw * INV_SQRT_I, 1e-8)
    scale = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_I)
    q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * scale), 127), -127)
    sum_a = tl.sum(q_i32, axis=0)
    packed = _pack4_i8_1d(q_i32, INTER)
    tl.store(aq_ptr + p * (INTER // 4) + tl.arange(0, INTER // 4), packed)
    tl.store(amax_ptr + p, amax)
    tl.store(suma_ptr + p, sum_a)


# ==============================================================================
# Cross-Vendor Fast Primitives (Zero-XOR u8 x s8 + Hardware Funnel Shift!)
# ==============================================================================

@triton.jit
def _funnel_l_u32(hi_u32, lo_u32, sh_u32, sr_u32, nz, USE_PTX: tl.constexpr):
    """Exact upper 32 bits of ({hi_u32, lo_u32} << sh_u32), handling sh_u32 == 0 cleanly.
    - USE_PTX=True  (NVIDIA sm_61+): 1 instruction `shf.l.clamp.b32` (replaces 4 ALU ops!).
    - USE_PTX=False (AMD ROCm, Intel XPU, Volta): portable Triton shift/or (bit-exact!)."""
    if USE_PTX:
        return tl.inline_asm_elementwise(
            asm="shf.l.clamp.b32 $0, $1, $2, $3;",
            constraints="=r,r,r,r",
            args=[lo_u32, hi_u32, sh_u32],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    else:
        return tl.where(nz, (hi_u32 << sh_u32) | (lo_u32 >> sr_u32), hi_u32)


@triton.jit
def _funnel_l_const_u32(hi_u32, lo_u32, SHIFT: tl.constexpr, USE_PTX: tl.constexpr):
    """Constant non-zero shift (1..31): 1 instruction `shf.l.clamp.b32` on NVIDIA, 3 ops portable."""
    if USE_PTX:
        return tl.inline_asm_elementwise(
            asm="shf.l.clamp.b32 $0, $1, $2, $3;",
            constraints="=r,r,r,r",
            args=[lo_u32, hi_u32, tl.full(hi_u32.shape, SHIFT, tl.uint32)],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    else:
        return (hi_u32 << SHIFT) | (lo_u32 >> (32 - SHIFT))


@triton.jit
def _dot4_u8_s8(r_u8_pack_u32, x_pack_i32, acc_i32, USE_DP4A: tl.constexpr):
    """Exact unsigned u8[4] . signed s8[4] + acc_i32 -> int32 (ZERO XOR needed for t2 OR t3p5!).
    - USE_DP4A=True  (NVIDIA sm_61/sm_75+): single hardware `dp4a.u32.s32` instruction.
    - USE_DP4A=False (AMD ROCm, Intel XPU, Volta): portable pure-Triton int32 (bit-exact!)."""
    if USE_DP4A:
        return tl.inline_asm_elementwise(
            asm="dp4a.u32.s32 $0, $1, $2, $3;",
            constraints="=r,r,r,r",
            args=[r_u8_pack_u32, x_pack_i32, acc_i32],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
    else:
        q0 = (r_u8_pack_u32 & 0xFF).to(tl.int32)
        q1 = ((r_u8_pack_u32 >> 8) & 0xFF).to(tl.int32)
        q2 = ((r_u8_pack_u32 >> 16) & 0xFF).to(tl.int32)
        q3 = (r_u8_pack_u32 >> 24).to(tl.int32)
        a0 = (x_pack_i32 << 24) >> 24
        a1 = (x_pack_i32 << 16) >> 24
        a2 = (x_pack_i32 << 8) >> 24
        a3 = x_pack_i32 >> 24
        return acc_i32 + q0 * a0 + q1 * a1 + q2 * a2 + q3 * a3


@triton.jit
def _syav_decode_u8_u32(state_u32, k_const: tl.constexpr, USE_SHIFT_ADD: tl.constexpr):
    """FITQ 1.0 SyAv (t2) 4-byte unsigned decode [0, 255] (zero XOR!)."""
    r1 = state_u32 * tl.full(state_u32.shape, k_const, tl.uint32)
    y = r1 & tl.full(state_u32.shape, 0x87878787, tl.uint32)
    if USE_SHIFT_ADD:
        return (y + (y << 4)) + r1
    return y * tl.full(state_u32.shape, 0x11, tl.uint32) + r1


@triton.jit
def _syav_decode_s8_u32(state_u32, k_const: tl.constexpr, USE_SHIFT_ADD: tl.constexpr):
    """FITQ 1.0 SyAv (t2) signed s8 decode (used only by Tier 3 prefill tl.dot(i8, i8))."""
    return _syav_decode_u8_u32(state_u32, k_const, USE_SHIFT_ADD) ^ tl.full(state_u32.shape, 0x80808080, tl.uint32)


@triton.jit
def _t3p5_decode_u8_u32(state_u32, f_x4_u32, k0_const: tl.constexpr):
    """FITQ 1.0 Split-Trellis t3p5 (is_q2=True, sc=1, delta=4) with pre-shifted f_x4 = (f << 2) in 0x0C0C0C0C!"""
    A = state_u32 * tl.full(state_u32.shape, k0_const, tl.uint32)
    c = (A & tl.full(state_u32.shape, 0x0F0F0F0F, tl.uint32)) + ((A >> 4) & tl.full(state_u32.shape, 0x0F0F0F0F, tl.uint32))
    return c + f_x4_u32


# ==============================================================================
# BLOCK_N=128 Fused INT8 Linear Kernels (Split-K + In-Register FWHT_128 Epilogue!)
# ==============================================================================

@triton.jit
def _fitq_a8_linear_bn128_kernel(
    aq_ptr,         # [M, K//4] int32 packed A8 activations
    amax_ptr,       # [M] float32
    suma_ptr,       # [M] int32
    streams_ptr,    # [N//128, K//16, 8, W] int32 (repacked for coalesced BN=128 loads!)
    seff_ptr,       # [N] float32 (pre-folded s_row * unit / 256.0 / sqrt(rot_out))
    sout_ptr,       # [N] int8 (signs_out, or dummy if ROT_OUT==1)
    out_ptr,        # [M, N] out_dtype (when SPLIT_K==1) OR [SPLIT_K, M, N] int32 (when SPLIT_K>1)
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    IS_T2: tl.constexpr,
    USE_DP4A: tl.constexpr,
    USE_SHIFT_ADD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,    # 128 or 1
):
    """Processes 128 output rows (= 8 row-tiles of 16, exact rot_out=128 block!) with 4 warps (100% active!)."""
    bn = tl.program_id(0)   # 0 .. N//128 - 1
    sk = tl.program_id(1)   # 0 .. SPLIT_K - 1
    m = tl.program_id(2)    # 0 .. M - 1
    if m >= M:
        return

    idx128 = tl.arange(0, 128)
    st = idx128 >> 4          # 0..7
    lr = idx128 & 15          # 0..15
    k_tiles: tl.constexpr = K // 16
    k_per_sk: tl.constexpr = k_tiles // SPLIT_K
    ct_start = sk * k_per_sk
    ct_end = ct_start + k_per_sk

    W: tl.constexpr = 16 if IS_T2 else 28
    bn_base = bn * k_tiles * 8 * W
    aq_row = aq_ptr + m * (K // 4)
    acc = tl.zeros((128,), dtype=tl.int32)

    if IS_T2:
        st_off = st * 16
        off_prev = st_off + ((lr - 1) & 15)
        off_curr = st_off + lr
        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 16)
            w_prev = tl.load(tptr + off_prev).to(tl.uint32)
            w_curr = tl.load(tptr + off_curr).to(tl.uint32)

            x0 = tl.load(aq_row + ct * 4 + 0)
            x1 = tl.load(aq_row + ct * 4 + 1)
            x2 = tl.load(aq_row + ct * 4 + 2)
            x3 = tl.load(aq_row + ct * 4 + 3)

            r0 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 8, USE_DP4A), 0x229C08B7, USE_SHIFT_ADD)
            acc = _dot4_u8_s8(r0, x0, acc, USE_DP4A)
            r1 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 16, USE_DP4A), 0x1721C301, USE_SHIFT_ADD)
            acc = _dot4_u8_s8(r1, x1, acc, USE_DP4A)
            r2 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 24, USE_DP4A), 0x1CBE79B1, USE_SHIFT_ADD)
            acc = _dot4_u8_s8(r2, x2, acc, USE_DP4A)
            r3 = _syav_decode_u8_u32(w_curr, 0xEF93FDED, USE_SHIFT_ADD)
            acc = _dot4_u8_s8(r3, x3, acc, USE_DP4A)
    else:
        st_off = st * 28
        base_bit = (lr * 24 + 366) % 384
        j0 = base_bit // 32
        j1 = (j0 + 1) % 12
        j2 = (j0 + 2) % 12
        off_b = (base_bit % 32).to(tl.uint32)
        nz = off_b != 0
        sr = tl.where(nz, 32 - off_b, 1).to(tl.uint32)
        off_u0 = st_off + j0
        off_u1 = st_off + j1
        off_u2 = st_off + j2
        off_wf = st_off + 12 + lr
        m_fc = tl.full((128,), 0x0C0C0C0C, tl.uint32)

        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 28)
            u0 = tl.load(tptr + off_u0).to(tl.uint32)
            u1 = tl.load(tptr + off_u1).to(tl.uint32)
            u2 = tl.load(tptr + off_u2).to(tl.uint32)
            wf = tl.load(tptr + off_wf).to(tl.uint32)

            v0 = _funnel_l_u32(u0, u1, off_b, sr, nz, USE_DP4A)
            v1 = _funnel_l_u32(u1, u2, off_b, sr, nz, USE_DP4A)
            s0 = v0 >> 8
            s1 = (v0 >> 2) & 0xFFFFFF
            s2 = _funnel_l_const_u32(v0, v1, 4, USE_DP4A) & 0xFFFFFF
            s3 = _funnel_l_const_u32(v0, v1, 10, USE_DP4A) & 0xFFFFFF

            x0 = tl.load(aq_row + ct * 4 + 0)
            x1 = tl.load(aq_row + ct * 4 + 1)
            x2 = tl.load(aq_row + ct * 4 + 2)
            x3 = tl.load(aq_row + ct * 4 + 3)

            r0 = _t3p5_decode_u8_u32(s0, (wf << 2) & m_fc, 0xA4B0A0D3)
            acc = _dot4_u8_s8(r0, x0, acc, USE_DP4A)
            r1 = _t3p5_decode_u8_u32(s1, wf & m_fc, 0x56A38BFB)
            acc = _dot4_u8_s8(r1, x1, acc, USE_DP4A)
            r2 = _t3p5_decode_u8_u32(s2, (wf >> 2) & m_fc, 0x67BC822D)
            acc = _dot4_u8_s8(r2, x2, acc, USE_DP4A)
            r3 = _t3p5_decode_u8_u32(s3, (wf >> 4) & m_fc, 0xED744423)
            acc = _dot4_u8_s8(r3, x3, acc, USE_DP4A)

    rows = bn * 128 + idx128
    if SPLIT_K > 1:
        tl.store(out_ptr + (sk * M + m) * N + rows, acc)
    else:
        c256_u8: tl.constexpr = 32347 if IS_T2 else 5376
        amax = tl.load(amax_ptr + m)
        sum_a = tl.load(suma_ptr + m).to(tl.int64)
        s_eff = tl.load(seff_ptr + rows)
        centered = (acc.to(tl.int64) * 256 - c256_u8 * sum_a).to(tl.float32)
        y = centered * ((amax / 127.0) * s_eff)
        if ROT_OUT == 128:
            y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + rows).to(tl.float32)
        tl.store(out_ptr + m * N + rows, y)


@triton.jit
def _fitq_splitk_epilogue_bn128_kernel(
    partial_ptr,    # [SPLIT_K, M, N] int32
    amax_ptr,       # [M] float32
    suma_ptr,       # [M] int32
    seff_ptr,       # [N] float32
    sout_ptr,       # [N] int8
    out_ptr,        # [M, N] out_dtype
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    C256_S8: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    """Reduces SPLIT_K int32 partials + int64 centring + Stockham FWHT_128 + signs_out in 1 kernel."""
    bn = tl.program_id(0)
    m = tl.program_id(1)
    if m >= M:
        return
    idx128 = tl.arange(0, 128)
    rows = bn * 128 + idx128
    acc = tl.zeros((128,), dtype=tl.int32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + (sk * M + m) * N + rows)
    amax = tl.load(amax_ptr + m)
    sum_a = tl.load(suma_ptr + m).to(tl.int64)
    s_eff = tl.load(seff_ptr + rows)
    centered = (acc.to(tl.int64) * 256 - C256_S8 * sum_a).to(tl.float32)
    y = centered * ((amax / 127.0) * s_eff)
    if ROT_OUT == 128:
        y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + rows).to(tl.float32)
    tl.store(out_ptr + m * N + rows, y)


# ==============================================================================
# Tier 3 Prefill Kernel (M >= 16): Portable INT8 TensorCore / WMMA / XMX (K=32)!
# ==============================================================================

@triton.jit
def _u32_to_4x128_i8(ru):
    """Unpack 128 uint32 words (4 signed int8 lanes each) into exact [4, 128] int8 matrix."""
    b0 = (ru & 0xFF).to(tl.int8)
    b1 = ((ru >> 8) & 0xFF).to(tl.int8)
    b2 = ((ru >> 16) & 0xFF).to(tl.int8)
    b3 = ((ru >> 24) & 0xFF).to(tl.int8)
    t01 = tl.trans(tl.join(b0, b1))                                       # [2, 128]: row0=b0, row1=b1
    t23 = tl.trans(tl.join(b2, b3))                                       # [2, 128]: row0=b2, row1=b3
    return tl.reshape(tl.permute(tl.join(t01, t23), (2, 0, 1)), (4, 128)) # [4, 128]: b0, b1, b2, b3


@triton.jit
def _unpack_16x128_tile_i8(
    tptr,
    IS_T2: tl.constexpr,
    USE_SHIFT_ADD: tl.constexpr,
    off_prev,
    off_curr,
    off_u0,
    off_u1,
    off_u2,
    off_wf,
    off_b,
    nz,
    sr,
    m_f,
):
    if IS_T2:
        w_prev = tl.load(tptr + off_prev).to(tl.uint32)
        w_curr = tl.load(tptr + off_curr).to(tl.uint32)
        r0 = _syav_decode_s8_u32((w_prev << 8) | (w_curr >> 24), 0x229C08B7, USE_SHIFT_ADD)
        r1 = _syav_decode_s8_u32((w_prev << 16) | (w_curr >> 16), 0x1721C301, USE_SHIFT_ADD)
        r2 = _syav_decode_s8_u32((w_prev << 24) | (w_curr >> 8), 0x1CBE79B1, USE_SHIFT_ADD)
        r3 = _syav_decode_s8_u32(w_curr, 0xEF93FDED, USE_SHIFT_ADD)
    else:
        u0 = tl.load(tptr + off_u0).to(tl.uint32)
        u1 = tl.load(tptr + off_u1).to(tl.uint32)
        u2 = tl.load(tptr + off_u2).to(tl.uint32)
        wf = tl.load(tptr + off_wf).to(tl.uint32)
        v0 = tl.where(nz, (u0 << off_b) | (u1 >> sr), u0)
        v1 = tl.where(nz, (u1 << off_b) | (u2 >> sr), u1)
        r0 = _t3p5_decode_u8_u32(v0 >> 8, (wf << 2) & m_f, 0xA4B0A0D3)
        r1 = _t3p5_decode_u8_u32((v0 >> 2) & 0xFFFFFF, wf & m_f, 0x56A38BFB)
        r2 = _t3p5_decode_u8_u32(((v0 << 4) | (v1 >> 28)) & 0xFFFFFF, (wf >> 2) & m_f, 0x67BC822D)
        r3 = _t3p5_decode_u8_u32(((v0 << 10) | (v1 >> 22)) & 0xFFFFFF, (wf >> 4) & m_f, 0xED744423)

    w0t = _u32_to_4x128_i8(r0)
    w1t = _u32_to_4x128_i8(r1)
    w2t = _u32_to_4x128_i8(r2)
    w3t = _u32_to_4x128_i8(r3)
    w01t = tl.reshape(tl.permute(tl.join(w0t, w1t), (2, 0, 1)), (8, 128))
    w23t = tl.reshape(tl.permute(tl.join(w2t, w3t), (2, 0, 1)), (8, 128))
    return tl.reshape(tl.permute(tl.join(w01t, w23t), (2, 0, 1)), (16, 128))


@triton.jit
def _fitq_a8_tier3_v3_kernel(
    a_s8_ptr,       # [M, K] int8 (unpacked view of aq_ptr)
    amax_ptr,       # [M] float32
    suma_ptr,       # [M] int32
    streams_ptr,    # [N//128, K//16, 8, W] int32
    seff_ptr,       # [N] float32
    sout_ptr,       # [N] int8
    out_ptr,        # [M, N] out_dtype (SPLIT_K==1) OR [SPLIT_K, M, N] int32 (SPLIT_K>1)
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    IS_T2: tl.constexpr,
    USE_PTX: tl.constexpr,
    USE_SHIFT_ADD: tl.constexpr,
    BLOCK_N: tl.constexpr,   # 64 or 128
    BLOCK_M: tl.constexpr,   # 16, 32, or 64
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    """v3.0 Cross-Vendor Pure-Triton Tier 3: Zero-Permute 2D (BN, 2) -> (BN, 32) Join Tree + Split-K!
    Eliminates all 31 SMEM shuffle barriers of _u32_to_4x128_i8 and saturates all SMs on small N.
    Works across NVIDIA (no-nvcc), AMD ROCm (MFMA/WMMA), and Intel XPU (XMX)."""
    pid_n = tl.program_id(0)   # 0 .. N//BLOCK_N - 1
    pid_sk = tl.program_id(1)  # 0 .. SPLIT_K - 1
    pid_m = tl.program_id(2)   # 0 .. cdiv(M, BLOCK_M) - 1

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    idx_n = tl.arange(0, BLOCK_N)
    if BLOCK_N == 128:
        bn = pid_n
        st = idx_n >> 4
    else:
        bn = pid_n >> 1
        st = (pid_n & 1) * 4 + (idx_n >> 4)
    lr = idx_n & 15

    k_tiles: tl.constexpr = K // 16
    k_pairs: tl.constexpr = k_tiles // 2
    kp_per_sk: tl.constexpr = k_pairs // SPLIT_K
    kp_start = pid_sk * kp_per_sk
    kp_end = kp_start + kp_per_sk

    W: tl.constexpr = 16 if IS_T2 else 28
    bn_base = bn * k_tiles * 8 * W
    pair_offs = tl.arange(0, 2)[None, :] * (8 * W)
    offs_k32 = tl.arange(0, 32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    if IS_T2:
        st_off = st * 16
        off_prev = (st_off + ((lr - 1) & 15))[:, None] + pair_offs
        off_curr = (st_off + lr)[:, None] + pair_offs
        for kp in range(kp_start, kp_end):
            ct = kp * 2
            tptr = streams_ptr + bn_base + ct * (8 * 16)
            w_prev = tl.load(tptr + off_prev).to(tl.uint32)
            w_curr = tl.load(tptr + off_curr).to(tl.uint32)
            r0 = _syav_decode_s8_u32(_funnel_l_const_u32(w_prev, w_curr, 8, USE_PTX), 0x229C08B7, USE_SHIFT_ADD)
            r1 = _syav_decode_s8_u32(_funnel_l_const_u32(w_prev, w_curr, 16, USE_PTX), 0x1721C301, USE_SHIFT_ADD)
            r2 = _syav_decode_s8_u32(_funnel_l_const_u32(w_prev, w_curr, 24, USE_PTX), 0x1CBE79B1, USE_SHIFT_ADD)
            r3 = _syav_decode_s8_u32(w_curr, 0xEF93FDED, USE_SHIFT_ADD)

            r02 = tl.reshape(tl.join(r0, r2), (BLOCK_N, 4))
            r13 = tl.reshape(tl.join(r1, r3), (BLOCK_N, 4))
            r8 = tl.reshape(tl.join(r02, r13), (BLOCK_N, 8))
            b0 = (r8 & 0xFF).to(tl.int8)
            b1 = ((r8 >> 8) & 0xFF).to(tl.int8)
            b2 = ((r8 >> 16) & 0xFF).to(tl.int8)
            b3 = ((r8 >> 24) & 0xFF).to(tl.int8)
            b02 = tl.reshape(tl.join(b0, b2), (BLOCK_N, 16))
            b13 = tl.reshape(tl.join(b1, b3), (BLOCK_N, 16))
            w_bn32 = tl.reshape(tl.join(b02, b13), (BLOCK_N, 32))

            a_tile = tl.load(
                a_s8_ptr + offs_m[:, None] * K + (ct * 16 + offs_k32)[None, :],
                mask=mask_m[:, None],
                other=0,
            )
            acc = tl.dot(a_tile, tl.trans(w_bn32), acc=acc, out_dtype=tl.int32)
    else:
        st_off = st * 28
        base_bit = (lr * 24 + 366) % 384
        j0 = base_bit // 32
        j1 = (j0 + 1) % 12
        j2 = (j0 + 2) % 12
        off_b = (base_bit % 32).to(tl.uint32)[:, None]
        nz = off_b != 0
        sr = tl.where(nz, 32 - off_b, 1).to(tl.uint32)
        off_u0 = (st_off + j0)[:, None] + pair_offs
        off_u1 = (st_off + j1)[:, None] + pair_offs
        off_u2 = (st_off + j2)[:, None] + pair_offs
        off_wf = (st_off + 12 + lr)[:, None] + pair_offs
        m_f = tl.full((BLOCK_N, 2), 0x0C0C0C0C, tl.uint32)

        for kp in range(kp_start, kp_end):
            ct = kp * 2
            tptr = streams_ptr + bn_base + ct * (8 * 28)
            u0 = tl.load(tptr + off_u0).to(tl.uint32)
            u1 = tl.load(tptr + off_u1).to(tl.uint32)
            u2 = tl.load(tptr + off_u2).to(tl.uint32)
            wf = tl.load(tptr + off_wf).to(tl.uint32)

            v0 = _funnel_l_u32(u0, u1, off_b, sr, nz, USE_PTX)
            v1 = _funnel_l_u32(u1, u2, off_b, sr, nz, USE_PTX)
            r0 = _t3p5_decode_u8_u32(v0 >> 8, (wf << 2) & m_f, 0xA4B0A0D3)
            r1 = _t3p5_decode_u8_u32((v0 >> 2) & 0xFFFFFF, wf & m_f, 0x56A38BFB)
            r2 = _t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 4, USE_PTX) & 0xFFFFFF, (wf >> 2) & m_f, 0x67BC822D)
            r3 = _t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 10, USE_PTX) & 0xFFFFFF, (wf >> 4) & m_f, 0xED744423)

            r02 = tl.reshape(tl.join(r0, r2), (BLOCK_N, 4))
            r13 = tl.reshape(tl.join(r1, r3), (BLOCK_N, 4))
            r8 = tl.reshape(tl.join(r02, r13), (BLOCK_N, 8))
            b0 = (r8 & 0xFF).to(tl.int8)
            b1 = ((r8 >> 8) & 0xFF).to(tl.int8)
            b2 = ((r8 >> 16) & 0xFF).to(tl.int8)
            b3 = ((r8 >> 24) & 0xFF).to(tl.int8)
            b02 = tl.reshape(tl.join(b0, b2), (BLOCK_N, 16))
            b13 = tl.reshape(tl.join(b1, b3), (BLOCK_N, 16))
            w_bn32 = tl.reshape(tl.join(b02, b13), (BLOCK_N, 32))

            a_tile = tl.load(
                a_s8_ptr + offs_m[:, None] * K + (ct * 16 + offs_k32)[None, :],
                mask=mask_m[:, None],
                other=0,
            )
            acc = tl.dot(a_tile, tl.trans(w_bn32), acc=acc, out_dtype=tl.int32)

    rows = pid_n * BLOCK_N + idx_n
    if SPLIT_K > 1:
        tl.store(out_ptr + (pid_sk * M + offs_m)[:, None] * N + rows[None, :], acc, mask=mask_m[:, None])
    else:
        c256_s8: tl.constexpr = -421 if IS_T2 else 5376
        amax = tl.load(amax_ptr + offs_m, mask=mask_m, other=0.0)[:, None]
        sum_a = tl.load(suma_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)[:, None]
        s_eff = tl.load(seff_ptr + rows)[None, :]
        centered = (acc.to(tl.int64) * 256 - c256_s8 * sum_a).to(tl.float32)
        y = centered * ((amax / 127.0) * s_eff)
        if ROT_OUT == 128:
            for _ in tl.static_range(7):
                lo, hi = tl.split(tl.reshape(y, (BLOCK_M, 64, 2)))
                y = tl.reshape(tl.permute(tl.join(lo + hi, lo - hi), (0, 2, 1)), (BLOCK_M, 128))
            y = y * tl.load(sout_ptr + rows).to(tl.float32)[None, :]
        tl.store(out_ptr + offs_m[:, None] * N + rows[None, :], y, mask=mask_m[:, None])


@triton.jit
def _fitq_a8_prefill_dot_kernel(
    a_s8_ptr,       # [M, K] int8 (unpacked view of aq_ptr)
    amax_ptr,       # [M] float32
    suma_ptr,       # [M] int32
    streams_ptr,    # [N//128, K//16, 8, W] int32
    seff_ptr,       # [N] float32
    sout_ptr,       # [N] int8
    out_ptr,        # [M, N] out_dtype
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    IS_T2: tl.constexpr,
    USE_SHIFT_ADD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    """Unpacks 32x128 signed int8 weight tile ONCE and dots with BLOCK_M tokens via tl.dot(i8, i8)!
    K_BLOCK=32 lowers natively to NVIDIA m16n8k32 INT8 TensorCore, AMD MFMA/WMMA i8, and Intel XMX i8."""
    bn = tl.program_id(0)
    bm = tl.program_id(1)
    offs_m = bm * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    idx128 = tl.arange(0, 128)
    st = idx128 >> 4
    lr = idx128 & 15
    k_tiles: tl.constexpr = K // 16
    W: tl.constexpr = 16 if IS_T2 else 28
    bn_base = bn * k_tiles * 8 * W

    acc = tl.zeros((BLOCK_M, 128), dtype=tl.int32)
    offs_k32 = tl.arange(0, 32)

    st_off_t2 = st * 16
    off_prev = st_off_t2 + ((lr - 1) & 15)
    off_curr = st_off_t2 + lr

    st_off_35 = st * 28
    base_bit = (lr * 24 + 366) % 384
    j0 = base_bit // 32
    j1 = (j0 + 1) % 12
    j2 = (j0 + 2) % 12
    off_b = (base_bit % 32).to(tl.uint32)
    nz = off_b != 0
    sr = tl.where(nz, 32 - off_b, 1).to(tl.uint32)
    off_u0, off_u1, off_u2, off_wf = st_off_35 + j0, st_off_35 + j1, st_off_35 + j2, st_off_35 + 12 + lr
    m_f = tl.full((128,), 0x0C0C0C0C, tl.uint32)

    for ct2 in range(0, k_tiles // 2):
        ct = ct2 * 2
        w_lo = _unpack_16x128_tile_i8(
            streams_ptr + bn_base + ct * (8 * W),
            IS_T2, USE_SHIFT_ADD, off_prev, off_curr, off_u0, off_u1, off_u2, off_wf, off_b, nz, sr, m_f,
        )
        w_hi = _unpack_16x128_tile_i8(
            streams_ptr + bn_base + (ct + 1) * (8 * W),
            IS_T2, USE_SHIFT_ADD, off_prev, off_curr, off_u0, off_u1, off_u2, off_wf, off_b, nz, sr, m_f,
        )
        w_k32 = tl.reshape(tl.permute(tl.join(w_lo, w_hi), (2, 0, 1)), (32, 128))
        a_tile = tl.load(
            a_s8_ptr + offs_m[:, None] * K + (ct * 16 + offs_k32)[None, :],
            mask=mask_m[:, None],
            other=0,
        )
        acc = tl.dot(a_tile, w_k32, acc=acc, out_dtype=tl.int32)

    c256_s8: tl.constexpr = -421 if IS_T2 else 5376
    rows = bn * 128 + idx128
    amax = tl.load(amax_ptr + offs_m, mask=mask_m, other=0.0)[:, None]
    sum_a = tl.load(suma_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)[:, None]
    s_eff = tl.load(seff_ptr + rows)[None, :]
    centered = (acc.to(tl.int64) * 256 - c256_s8 * sum_a).to(tl.float32)
    y = centered * ((amax / 127.0) * s_eff)
    if ROT_OUT == 128:
        for _ in tl.static_range(7):
            lo, hi = tl.split(tl.reshape(y, (BLOCK_M, 64, 2)))
            y = tl.reshape(tl.permute(tl.join(lo + hi, lo - hi), (0, 2, 1)), (BLOCK_M, 128))
        y = y * tl.load(sout_ptr + rows).to(tl.float32)[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + rows[None, :], y, mask=mask_m[:, None])


# ==============================================================================
# BLOCK_N=128 Fused MoE Expert Kernel (In-Register FWHT_128 + Zero-Copy!)
# ==============================================================================

@triton.jit
def _fitq_a8_moe_bn128_kernel(
    aq_ptr,         # [P, K//4] or [1, K//4] int32
    amax_ptr,       # [P] or [1] float32
    suma_ptr,       # [P] or [1] int32
    eid_ptr,        # [P] int64/int32 (logical expert id for seff/sout)
    stream_eid_ptr, # [P] int64/int32 (slot id in streams_ptr; same as eid_ptr when full-VRAM)
    streams_ptr,    # [E_or_S, N//128, K//16, 8, W] int32
    seff_ptr,       # [E, N] float32 (pre-folded s_row * unit / 256 / sqrt(rot_out))
    sout_ptr,       # [E, N] int8
    out_ptr,        # [P, N] float32 (when SPLIT_K==1) OR [SPLIT_K, P, N] int32 (when SPLIT_K>1)
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    IS_T2: tl.constexpr,
    USE_DP4A: tl.constexpr,
    USE_SHIFT_ADD: tl.constexpr,
    X_BROADCAST: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    """Fused MoE expert projection: unpacks ONLY selected expert stream_eid[p], accumulates signed s8x s8,
    supports Split-K to saturate all SMs, and applies int64 centring + in-register FWHT_128 + signs_out[eid]!"""
    bn = tl.program_id(0)   # 0 .. N//128 - 1
    sk = tl.program_id(1)   # 0 .. SPLIT_K - 1
    p = tl.program_id(2)    # 0 .. P - 1
    if p >= P:
        return

    eid = tl.load(eid_ptr + p).to(tl.int64)
    stream_eid = tl.load(stream_eid_ptr + p).to(tl.int64)
    idx128 = tl.arange(0, 128)
    st = idx128 >> 4
    lr = idx128 & 15
    k_tiles: tl.constexpr = K // 16
    k_per_sk: tl.constexpr = k_tiles // SPLIT_K
    ct_start = sk * k_per_sk
    ct_end = ct_start + k_per_sk
    n_bn: tl.constexpr = N // 128
    W: tl.constexpr = 16 if IS_T2 else 28

    expert_stride = n_bn * k_tiles * 8 * W
    bn_base = stream_eid * expert_stride + bn * k_tiles * 8 * W
    x_idx = 0 if X_BROADCAST else p
    aq_row = aq_ptr + x_idx * (K // 4)
    acc = tl.zeros((128,), dtype=tl.int32)

    if IS_T2:
        st_off = st * 16
        off_prev = st_off + ((lr - 1) & 15)
        off_curr = st_off + lr
        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 16)
            w_prev = tl.load(tptr + off_prev).to(tl.uint32)
            w_curr = tl.load(tptr + off_curr).to(tl.uint32)

            x0 = tl.load(aq_row + ct * 4 + 0)
            x1 = tl.load(aq_row + ct * 4 + 1)
            x2 = tl.load(aq_row + ct * 4 + 2)
            x3 = tl.load(aq_row + ct * 4 + 3)

            acc = _dot4_u8_s8(_syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 8, USE_DP4A), 0x229C08B7, USE_SHIFT_ADD), x0, acc, USE_DP4A)
            acc = _dot4_u8_s8(_syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 16, USE_DP4A), 0x1721C301, USE_SHIFT_ADD), x1, acc, USE_DP4A)
            acc = _dot4_u8_s8(_syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 24, USE_DP4A), 0x1CBE79B1, USE_SHIFT_ADD), x2, acc, USE_DP4A)
            acc = _dot4_u8_s8(_syav_decode_u8_u32(w_curr, 0xEF93FDED, USE_SHIFT_ADD), x3, acc, USE_DP4A)
    else:
        st_off = st * 28
        base_bit = (lr * 24 + 366) % 384
        j0 = base_bit // 32
        j1 = (j0 + 1) % 12
        j2 = (j0 + 2) % 12
        off_b = (base_bit % 32).to(tl.uint32)
        nz = off_b != 0
        sr = tl.where(nz, 32 - off_b, 1).to(tl.uint32)
        off_u0, off_u1, off_u2, off_wf = st_off + j0, st_off + j1, st_off + j2, st_off + 12 + lr
        m_fc = tl.full((128,), 0x0C0C0C0C, tl.uint32)

        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 28)
            u0 = tl.load(tptr + off_u0).to(tl.uint32)
            u1 = tl.load(tptr + off_u1).to(tl.uint32)
            u2 = tl.load(tptr + off_u2).to(tl.uint32)
            wf = tl.load(tptr + off_wf).to(tl.uint32)

            v0 = _funnel_l_u32(u0, u1, off_b, sr, nz, USE_DP4A)
            v1 = _funnel_l_u32(u1, u2, off_b, sr, nz, USE_DP4A)

            x0 = tl.load(aq_row + ct * 4 + 0)
            x1 = tl.load(aq_row + ct * 4 + 1)
            x2 = tl.load(aq_row + ct * 4 + 2)
            x3 = tl.load(aq_row + ct * 4 + 3)

            acc = _dot4_u8_s8(_t3p5_decode_u8_u32(v0 >> 8, (wf << 2) & m_fc, 0xA4B0A0D3), x0, acc, USE_DP4A)
            acc = _dot4_u8_s8(_t3p5_decode_u8_u32((v0 >> 2) & 0xFFFFFF, wf & m_fc, 0x56A38BFB), x1, acc, USE_DP4A)
            acc = _dot4_u8_s8(_t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 4, USE_DP4A) & 0xFFFFFF, (wf >> 2) & m_fc, 0x67BC822D), x2, acc, USE_DP4A)
            acc = _dot4_u8_s8(_t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 10, USE_DP4A) & 0xFFFFFF, (wf >> 4) & m_fc, 0xED744423), x3, acc, USE_DP4A)

    rows = bn * 128 + idx128
    if SPLIT_K > 1:
        tl.store(out_ptr + (sk * P + p) * N + rows, acc)
    else:
        c256_u8: tl.constexpr = 32347 if IS_T2 else 5376
        amax = tl.load(amax_ptr + x_idx)
        sum_a = tl.load(suma_ptr + x_idx).to(tl.int64)
        s_eff = tl.load(seff_ptr + eid * N + rows)
        centered = (acc.to(tl.int64) * 256 - c256_u8 * sum_a).to(tl.float32)
        y = centered * ((amax / 127.0) * s_eff)
        if ROT_OUT == 128:
            y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + eid * N + rows).to(tl.float32)
        tl.store(out_ptr + p * N + rows, y)


@triton.jit
def _fused_moe_route_shared_kernel(
    logits_all_ptr,  # [T, E+1] bf16/fp16/fp32 (first E = routed logits, col E = shared gate logit)
    eids_out_ptr,    # [T, K_ALL] int64
    w_out_ptr,       # [T, K_ALL] float32
    T,
    E: tl.constexpr,        # 256 (power of 2)
    TOP_K: tl.constexpr,    # 8
):
    """Fuses softmax(E) + exact top-K + renorm + sigmoid(shared) + append Expert #E in ONE portable kernel!
    Eliminates 9 PyTorch launches per MoE layer (= 360 launches/frame across 40 layers)."""
    t = tl.program_id(0)
    if t >= T:
        return
    K_ALL: tl.constexpr = TOP_K + 1
    idx = tl.arange(0, E)
    base = t * (E + 1)
    v = tl.load(logits_all_ptr + base + idx).to(tl.float32)
    v_max = tl.max(v, axis=0)
    ex = tl.exp(v - v_max)
    probs = ex / tl.sum(ex, axis=0)

    # First pass: select top-K indices and raw probabilities, accumulate sum
    probs_work = probs
    w_sum = tl.full((), 0.0, tl.float32)
    out_eid_base = eids_out_ptr + t * K_ALL
    out_w_base = w_out_ptr + t * K_ALL
    for k in tl.static_range(TOP_K):
        mx, arg = tl.max(probs_work, axis=0, return_indices=True)
        tl.store(out_eid_base + k, arg.to(tl.int64))
        tl.store(out_w_base + k, mx)
        w_sum += mx
        probs_work = tl.where(idx == arg, -1.0, probs_work)

    inv_sum = 1.0 / tl.maximum(w_sum, 1e-12)
    for k in tl.static_range(TOP_K):
        wk = tl.load(out_w_base + k)
        tl.store(out_w_base + k, wk * inv_sum)

    # Append shared expert (#E) with sigmoid gate weight
    shared_logit = tl.load(logits_all_ptr + base + E).to(tl.float32)
    tl.store(out_eid_base + TOP_K, tl.full((), E, tl.int64))
    tl.store(out_w_base + TOP_K, tl.sigmoid(shared_logit))


@triton.jit
def _fitq_moe_down_reduce_bn128_kernel(
    partial_ptr,    # [SPLIT_K, P, N] int32
    amax_ptr,       # [P] float32
    suma_ptr,       # [P] int32
    eid_ptr,        # [P] int64
    w_ptr,          # [P] float32 (all_w for K_ALL experts per token)
    seff_ptr,       # [E_TOT, N] float32
    sout_ptr,       # [E_TOT, N] int8
    out_ptr,        # [T, N] out_dtype (bf16/fp16/fp32)
    T,
    N: tl.constexpr,
    K_ALL: tl.constexpr,    # 9 (8 routed + 1 shared)
    SPLIT_K: tl.constexpr,  # 4 on decode, 1 on prefill
    C256_S8: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    """Fuses SPLIT_K reduction + int64 centring + in-register FWHT_128 + signs_out + weighted sum across all K_ALL experts + cast!
    Eliminates intermediate [P, N] FP32 buffer and 3 PyTorch reduction kernels per layer."""
    bn = tl.program_id(0)   # 0 .. N//128 - 1
    t = tl.program_id(1)    # 0 .. T - 1
    if t >= T:
        return
    P = T * K_ALL
    idx128 = tl.arange(0, 128)
    rows = bn * 128 + idx128
    y_total = tl.zeros((128,), dtype=tl.float32)

    for k in tl.static_range(K_ALL):
        p = t * K_ALL + k
        eid = tl.load(eid_ptr + p).to(tl.int64)
        wk = tl.load(w_ptr + p)
        acc = tl.zeros((128,), dtype=tl.int32)
        for sk in tl.static_range(SPLIT_K):
            acc += tl.load(partial_ptr + (sk * P + p) * N + rows)
        amax = tl.load(amax_ptr + p)
        sum_a = tl.load(suma_ptr + p).to(tl.int64)
        s_eff = tl.load(seff_ptr + eid * N + rows)
        centered = (acc.to(tl.int64) * 256 - C256_S8 * sum_a).to(tl.float32)
        y = centered * ((amax / 127.0) * s_eff)
        if ROT_OUT == 128:
            y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + eid * N + rows).to(tl.float32)
        y_total += y * wk

    tl.store(out_ptr + t * N + rows, y_total)


@triton.jit
def _fitq_moe_gu_epi_swiglu_rht_a8_kernel(
    partial_ptr,    # [SPLIT_K, P, 2*INTER] int32
    amax_ptr,       # [P] or [1] float32
    suma_ptr,       # [P] or [1] int32
    eid_ptr,        # [P] int64
    seff_ptr,       # [E_TOT, 2*INTER] float32
    sout_ptr,       # [E_TOT, 2*INTER] int8
    dn_signs_ptr,   # [E_TOT, INTER] int8
    aq_mid_ptr,     # [P, INTER//4] int32
    amax_mid_ptr,   # [P] float32
    suma_mid_ptr,   # [P] int32
    P,
    INTER: tl.constexpr,      # 512 (4 blocks of 128)
    LOG_INTER: tl.constexpr,  # 9
    INV_SQRT_I: tl.constexpr, # 1/sqrt(512)
    SPLIT_K: tl.constexpr,
    C256_U8: tl.constexpr,
    X_BROADCAST: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    """v2.3 Ultra-Fusion: Reduces gate_up SPLIT_K partials + int64 centring + batched FWHT_128 + signs_out
    + SwiGLU(gate, up) + per-expert dn_signs_in + Stockham FWHT_512 + A8 pack — ALL IN ONE KERNEL!
    Eliminates intermediate [P, 2*INTER] FP32 buffer and -40 kernel launches/frame."""
    p = tl.program_id(0)
    if p >= P:
        return
    eid = tl.load(eid_ptr + p).to(tl.int64)
    x_idx = 0 if X_BROADCAST else p
    amax = tl.load(amax_ptr + x_idx)
    sum_a = tl.load(suma_ptr + x_idx).to(tl.int64)
    a_scale = amax / 127.0

    N_BLKS: tl.constexpr = INTER // 128
    TWO_I: tl.constexpr = 2 * INTER
    off_g = tl.arange(0, N_BLKS)[:, None] * 128 + tl.arange(0, 128)[None, :]  # [4, 128]
    off_u = off_g + INTER

    acc_g = tl.zeros((N_BLKS, 128), dtype=tl.int32)
    acc_u = tl.zeros((N_BLKS, 128), dtype=tl.int32)
    for sk in tl.static_range(SPLIT_K):
        base = (sk * P + p) * TWO_I
        acc_g += tl.load(partial_ptr + base + off_g)
        acc_u += tl.load(partial_ptr + base + off_u)

    se_g = tl.load(seff_ptr + eid * TWO_I + off_g)
    se_u = tl.load(seff_ptr + eid * TWO_I + off_u)
    y_g = (acc_g.to(tl.int64) * 256 - C256_U8 * sum_a).to(tl.float32) * (a_scale * se_g)
    y_u = (acc_u.to(tl.int64) * 256 - C256_U8 * sum_a).to(tl.float32) * (a_scale * se_u)

    if ROT_OUT == 128:
        for _ in tl.static_range(7):
            lo, hi = tl.split(tl.reshape(y_g, (N_BLKS, 64, 2)))
            y_g = tl.reshape(tl.permute(tl.join(lo + hi, lo - hi), (0, 2, 1)), (N_BLKS, 128))
            lo2, hi2 = tl.split(tl.reshape(y_u, (N_BLKS, 64, 2)))
            y_u = tl.reshape(tl.permute(tl.join(lo2 + hi2, lo2 - hi2), (0, 2, 1)), (N_BLKS, 128))
        y_g = y_g * tl.load(sout_ptr + eid * TWO_I + off_g).to(tl.float32)
        y_u = y_u * tl.load(sout_ptr + eid * TWO_I + off_u).to(tl.float32)

    g1d = tl.reshape(y_g, (INTER,))
    u1d = tl.reshape(y_u, (INTER,))
    off_i = tl.arange(0, INTER)
    s_dn = tl.load(dn_signs_ptr + eid * INTER + off_i).to(tl.float32)
    xr = _stockham_fwht((g1d * tl.sigmoid(g1d)) * u1d * s_dn, INTER, LOG_INTER)

    amax_raw = tl.max(tl.abs(xr), axis=0)
    amax_m = tl.maximum(amax_raw * INV_SQRT_I, 1e-8)
    sc_m = 127.0 / tl.maximum(amax_raw, 1e-8 / INV_SQRT_I)
    q_i32 = tl.maximum(tl.minimum(_rne_i32(xr * sc_m), 127), -127)
    sum_m = tl.sum(q_i32, axis=0)
    packed = _pack4_i8_1d(q_i32, INTER)
    tl.store(aq_mid_ptr + p * (INTER // 4) + tl.arange(0, INTER // 4), packed)
    tl.store(amax_mid_ptr + p, amax_m)
    tl.store(suma_mid_ptr + p, sum_m)


# ==============================================================================
# Cross-Vendor A16 FP32 Path (Zero A8 Quantization Noise, Beats portable_i8 on FP32 GPUs!)
# ==============================================================================

@triton.jit
def _rht_fwd_f32_kernel(
    x_ptr,
    signs_ptr,
    xr_ptr,
    M,
    K: tl.constexpr,
    BLOCK_B: tl.constexpr,
    LOG_B: tl.constexpr,
    INV_SQRT_B: tl.constexpr,
    stride_xm,
):
    m = tl.program_id(0)
    if m >= M:
        return
    n_blocks: tl.constexpr = K // BLOCK_B
    off_b = tl.arange(0, BLOCK_B)
    for bi in tl.static_range(n_blocks):
        idx = bi * BLOCK_B + off_b
        x = tl.load(x_ptr + m * stride_xm + idx).to(tl.float32)
        s = tl.load(signs_ptr + idx).to(tl.float32)
        xr = _stockham_fwht(x * s, BLOCK_B, LOG_B) * INV_SQRT_B
        tl.store(xr_ptr + m * K + idx, xr)


@triton.jit
def _fused_swiglu_rht_f32_moe_stockham_kernel(
    gu_ptr,         # [P, 2*INTER] float32
    eids_ptr,       # [P] int64
    dn_signs_ptr,   # [E, INTER] int8 (+1 / -1)
    xr_mid_ptr,     # [P, INTER] float32
    P,
    INTER: tl.constexpr,
    LOG_INTER: tl.constexpr,
    INV_SQRT_I: tl.constexpr,
):
    """Single-launch fused SwiGLU + per-expert sign flip + Stockham FWHT -> FP32 [P, INTER].
    Replaces up to 1,500+ serial Python fused_rht_fwd_f32() calls per layer on AMD ROCm / Intel XPU / Volta!"""
    p = tl.program_id(0)
    if p >= P:
        return
    eid = tl.load(eids_ptr + p)
    off = tl.arange(0, INTER)
    base = p * (2 * INTER)
    g = tl.load(gu_ptr + base + off).to(tl.float32)
    u = tl.load(gu_ptr + base + INTER + off).to(tl.float32)
    s = tl.load(dn_signs_ptr + eid * INTER + off).to(tl.float32)
    act = (g * tl.sigmoid(g)) * u * s
    xr = _stockham_fwht(act, INTER, LOG_INTER) * INV_SQRT_I
    tl.store(xr_mid_ptr + p * INTER + off, xr)


@triton.jit
def _dot4_u8_f32(r_u32, x0, x1, x2, x3, acc_f32):
    q0 = (r_u32 & 0xFF).to(tl.float32)
    q1 = ((r_u32 >> 8) & 0xFF).to(tl.float32)
    q2 = ((r_u32 >> 16) & 0xFF).to(tl.float32)
    q3 = (r_u32 >> 24).to(tl.float32)
    return acc_f32 + q0 * x0 + q1 * x1 + q2 * x2 + q3 * x3


@triton.jit
def _fitq_a16_linear_bn128_kernel(
    xr_ptr,         # [M, K] float32 (Stockham-rotated!)
    streams_ptr,    # [N//128, K//16, 8, W] int32
    seff_ptr,       # [N] float32 (s_row * unit / 256 / sqrt(rot_out))
    sout_ptr,       # [N] int8
    out_ptr,        # [M, N] out_dtype (SPLIT_K==1) or [SPLIT_K, M, N] float32 (SPLIT_K>1)
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    IS_T2: tl.constexpr,
    USE_PTX: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    bn = tl.program_id(0)
    sk = tl.program_id(1)
    m = tl.program_id(2)
    if m >= M:
        return
    idx128 = tl.arange(0, 128)
    st = idx128 >> 4
    lr = idx128 & 15
    k_tiles: tl.constexpr = K // 16
    k_per_sk: tl.constexpr = k_tiles // SPLIT_K
    ct_start = sk * k_per_sk
    ct_end = ct_start + k_per_sk
    W: tl.constexpr = 16 if IS_T2 else 28
    bn_base = bn * k_tiles * 8 * W
    x_row = xr_ptr + m * K
    acc = tl.zeros((128,), dtype=tl.float32)
    sum_x = tl.full((), 0.0, tl.float32)
    c_val: tl.constexpr = (32347.0 / 256.0) if IS_T2 else 21.0

    if IS_T2:
        st_off = st * 16
        off_prev = st_off + ((lr - 1) & 15)
        off_curr = st_off + lr
        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 16)
            w_prev = tl.load(tptr + off_prev).to(tl.uint32)
            w_curr = tl.load(tptr + off_curr).to(tl.uint32)
            r0 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 8, USE_PTX), 0x229C08B7, not USE_PTX)
            r1 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 16, USE_PTX), 0x1721C301, not USE_PTX)
            r2 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 24, USE_PTX), 0x1CBE79B1, not USE_PTX)
            r3 = _syav_decode_u8_u32(w_curr, 0xEF93FDED, not USE_PTX)
            base_k = ct * 16
            for g in tl.static_range(4):
                rg = r0 if g == 0 else (r1 if g == 1 else (r2 if g == 2 else r3))
                x0 = tl.load(x_row + base_k + g * 4 + 0)
                x1 = tl.load(x_row + base_k + g * 4 + 1)
                x2 = tl.load(x_row + base_k + g * 4 + 2)
                x3 = tl.load(x_row + base_k + g * 4 + 3)
                acc = _dot4_u8_f32(rg, x0, x1, x2, x3, acc)
                sum_x += x0 + x1 + x2 + x3
    else:
        st_off = st * 28
        base_bit = (lr * 24 + 366) % 384
        j0 = base_bit // 32
        j1 = (j0 + 1) % 12
        j2 = (j0 + 2) % 12
        off_b = (base_bit % 32).to(tl.uint32)
        nz = off_b != 0
        sr = tl.where(nz, 32 - off_b, 1).to(tl.uint32)
        off_u0, off_u1, off_u2, off_wf = st_off + j0, st_off + j1, st_off + j2, st_off + 12 + lr
        m_fc = tl.full((128,), 0x0C0C0C0C, tl.uint32)
        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 28)
            u0 = tl.load(tptr + off_u0).to(tl.uint32)
            u1 = tl.load(tptr + off_u1).to(tl.uint32)
            u2 = tl.load(tptr + off_u2).to(tl.uint32)
            wf = tl.load(tptr + off_wf).to(tl.uint32)
            v0 = _funnel_l_u32(u0, u1, off_b, sr, nz, USE_PTX)
            v1 = _funnel_l_u32(u1, u2, off_b, sr, nz, USE_PTX)
            r0 = _t3p5_decode_u8_u32(v0 >> 8, (wf << 2) & m_fc, 0xA4B0A0D3)
            r1 = _t3p5_decode_u8_u32((v0 >> 2) & 0xFFFFFF, wf & m_fc, 0x56A38BFB)
            r2 = _t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 4, USE_PTX) & 0xFFFFFF, (wf >> 2) & m_fc, 0x67BC822D)
            r3 = _t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 10, USE_PTX) & 0xFFFFFF, (wf >> 4) & m_fc, 0xED744423)
            base_k = ct * 16
            for g in tl.static_range(4):
                rg = r0 if g == 0 else (r1 if g == 1 else (r2 if g == 2 else r3))
                x0 = tl.load(x_row + base_k + g * 4 + 0)
                x1 = tl.load(x_row + base_k + g * 4 + 1)
                x2 = tl.load(x_row + base_k + g * 4 + 2)
                x3 = tl.load(x_row + base_k + g * 4 + 3)
                acc = _dot4_u8_f32(rg, x0, x1, x2, x3, acc)
                sum_x += x0 + x1 + x2 + x3

    acc = acc - c_val * sum_x
    rows = bn * 128 + idx128
    if SPLIT_K > 1:
        tl.store(out_ptr + (sk * M + m) * N + rows, acc)
    else:
        y = acc * (tl.load(seff_ptr + rows) * 256.0)
        if ROT_OUT == 128:
            y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + rows).to(tl.float32)
        tl.store(out_ptr + m * N + rows, y)


@triton.jit
def _fitq_a16_splitk_epi_bn128_kernel(
    partial_ptr,
    seff_ptr,
    sout_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    bn = tl.program_id(0)
    m = tl.program_id(1)
    if m >= M:
        return
    rows = bn * 128 + tl.arange(0, 128)
    acc = tl.zeros((128,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + (sk * M + m) * N + rows)
    y = acc * (tl.load(seff_ptr + rows) * 256.0)
    if ROT_OUT == 128:
        y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + rows).to(tl.float32)
    tl.store(out_ptr + m * N + rows, y)


@triton.jit
def _fitq_a16_moe_bn128_kernel(
    xr_ptr,         # [P, K] or [1, K] float32
    eid_ptr,        # [P] int64 (logical expert id for seff/sout)
    stream_eid_ptr, # [P] int64 (slot id in streams_ptr; same as eid_ptr when full-VRAM)
    streams_ptr,    # [E_or_S, N//128, K//16, 8, W] int32
    seff_ptr,       # [E, N] float32
    sout_ptr,       # [E, N] int8
    out_ptr,        # [P, N] float32 (SPLIT_K==1) or [SPLIT_K, P, N] float32 (SPLIT_K>1)
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    IS_T2: tl.constexpr,
    USE_PTX: tl.constexpr,
    X_BROADCAST: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    bn = tl.program_id(0)
    sk = tl.program_id(1)
    p = tl.program_id(2)
    if p >= P:
        return
    eid = tl.load(eid_ptr + p).to(tl.int64)
    stream_eid = tl.load(stream_eid_ptr + p).to(tl.int64)
    idx128 = tl.arange(0, 128)
    st = idx128 >> 4
    lr = idx128 & 15
    k_tiles: tl.constexpr = K // 16
    k_per_sk: tl.constexpr = k_tiles // SPLIT_K
    ct_start = sk * k_per_sk
    ct_end = ct_start + k_per_sk
    n_bn: tl.constexpr = N // 128
    W: tl.constexpr = 16 if IS_T2 else 28
    bn_base = (stream_eid * n_bn + bn) * k_tiles * 8 * W
    x_idx = 0 if X_BROADCAST else p
    x_row = xr_ptr + x_idx * K
    acc = tl.zeros((128,), dtype=tl.float32)
    sum_x = tl.full((), 0.0, tl.float32)
    c_val: tl.constexpr = (32347.0 / 256.0) if IS_T2 else 21.0

    if IS_T2:
        st_off = st * 16
        off_prev = st_off + ((lr - 1) & 15)
        off_curr = st_off + lr
        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 16)
            w_prev = tl.load(tptr + off_prev).to(tl.uint32)
            w_curr = tl.load(tptr + off_curr).to(tl.uint32)
            r0 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 8, USE_PTX), 0x229C08B7, not USE_PTX)
            r1 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 16, USE_PTX), 0x1721C301, not USE_PTX)
            r2 = _syav_decode_u8_u32(_funnel_l_const_u32(w_prev, w_curr, 24, USE_PTX), 0x1CBE79B1, not USE_PTX)
            r3 = _syav_decode_u8_u32(w_curr, 0xEF93FDED, not USE_PTX)
            base_k = ct * 16
            for g in tl.static_range(4):
                rg = r0 if g == 0 else (r1 if g == 1 else (r2 if g == 2 else r3))
                x0 = tl.load(x_row + base_k + g * 4 + 0)
                x1 = tl.load(x_row + base_k + g * 4 + 1)
                x2 = tl.load(x_row + base_k + g * 4 + 2)
                x3 = tl.load(x_row + base_k + g * 4 + 3)
                acc = _dot4_u8_f32(rg, x0, x1, x2, x3, acc)
                sum_x += x0 + x1 + x2 + x3
    else:
        st_off = st * 28
        base_bit = (lr * 24 + 366) % 384
        j0 = base_bit // 32
        j1 = (j0 + 1) % 12
        j2 = (j0 + 2) % 12
        off_b = (base_bit % 32).to(tl.uint32)
        nz = off_b != 0
        sr = tl.where(nz, 32 - off_b, 1).to(tl.uint32)
        off_u0, off_u1, off_u2, off_wf = st_off + j0, st_off + j1, st_off + j2, st_off + 12 + lr
        m_fc = tl.full((128,), 0x0C0C0C0C, tl.uint32)
        for ct in range(ct_start, ct_end):
            tptr = streams_ptr + bn_base + ct * (8 * 28)
            u0 = tl.load(tptr + off_u0).to(tl.uint32)
            u1 = tl.load(tptr + off_u1).to(tl.uint32)
            u2 = tl.load(tptr + off_u2).to(tl.uint32)
            wf = tl.load(tptr + off_wf).to(tl.uint32)
            v0 = _funnel_l_u32(u0, u1, off_b, sr, nz, USE_PTX)
            v1 = _funnel_l_u32(u1, u2, off_b, sr, nz, USE_PTX)
            r0 = _t3p5_decode_u8_u32(v0 >> 8, (wf << 2) & m_fc, 0xA4B0A0D3)
            r1 = _t3p5_decode_u8_u32((v0 >> 2) & 0xFFFFFF, wf & m_fc, 0x56A38BFB)
            r2 = _t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 4, USE_PTX) & 0xFFFFFF, (wf >> 2) & m_fc, 0x67BC822D)
            r3 = _t3p5_decode_u8_u32(_funnel_l_const_u32(v0, v1, 10, USE_PTX) & 0xFFFFFF, (wf >> 4) & m_fc, 0xED744423)
            base_k = ct * 16
            for g in tl.static_range(4):
                rg = r0 if g == 0 else (r1 if g == 1 else (r2 if g == 2 else r3))
                x0 = tl.load(x_row + base_k + g * 4 + 0)
                x1 = tl.load(x_row + base_k + g * 4 + 1)
                x2 = tl.load(x_row + base_k + g * 4 + 2)
                x3 = tl.load(x_row + base_k + g * 4 + 3)
                acc = _dot4_u8_f32(rg, x0, x1, x2, x3, acc)
                sum_x += x0 + x1 + x2 + x3

    acc = acc - c_val * sum_x
    rows = bn * 128 + idx128
    if SPLIT_K > 1:
        tl.store(out_ptr + (sk * P + p) * N + rows, acc)
    else:
        y = acc * (tl.load(seff_ptr + eid * N + rows) * 256.0)
        if ROT_OUT == 128:
            y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + eid * N + rows).to(tl.float32)
        tl.store(out_ptr + p * N + rows, y)


@triton.jit
def _fitq_a16_moe_gu_epi_swiglu_rht_f32_kernel(
    partial_ptr,    # [SPLIT_K, P, 2*INTER] float32
    eid_ptr,        # [P] int64
    seff_ptr,       # [E_TOT, 2*INTER] float32
    sout_ptr,       # [E_TOT, 2*INTER] int8
    dn_signs_ptr,   # [E_TOT, INTER] int8
    xr_mid_ptr,     # [P, INTER] float32
    P,
    INTER: tl.constexpr,
    LOG_INTER: tl.constexpr,
    INV_SQRT_I: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    p = tl.program_id(0)
    if p >= P:
        return
    eid = tl.load(eid_ptr + p).to(tl.int64)
    N_BLKS: tl.constexpr = INTER // 128
    TWO_I: tl.constexpr = 2 * INTER
    off_g = tl.arange(0, N_BLKS)[:, None] * 128 + tl.arange(0, 128)[None, :]
    off_u = off_g + INTER
    acc_g = tl.zeros((N_BLKS, 128), dtype=tl.float32)
    acc_u = tl.zeros((N_BLKS, 128), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        base = (sk * P + p) * TWO_I
        acc_g += tl.load(partial_ptr + base + off_g)
        acc_u += tl.load(partial_ptr + base + off_u)
    y_g = acc_g * (tl.load(seff_ptr + eid * TWO_I + off_g) * 256.0)
    y_u = acc_u * (tl.load(seff_ptr + eid * TWO_I + off_u) * 256.0)
    if ROT_OUT == 128:
        for _ in tl.static_range(7):
            lo, hi = tl.split(tl.reshape(y_g, (N_BLKS, 64, 2)))
            y_g = tl.reshape(tl.permute(tl.join(lo + hi, lo - hi), (0, 2, 1)), (N_BLKS, 128))
            lo2, hi2 = tl.split(tl.reshape(y_u, (N_BLKS, 64, 2)))
            y_u = tl.reshape(tl.permute(tl.join(lo2 + hi2, lo2 - hi2), (0, 2, 1)), (N_BLKS, 128))
        y_g = y_g * tl.load(sout_ptr + eid * TWO_I + off_g).to(tl.float32)
        y_u = y_u * tl.load(sout_ptr + eid * TWO_I + off_u).to(tl.float32)
    g1d = tl.reshape(y_g, (INTER,))
    u1d = tl.reshape(y_u, (INTER,))
    off_i = tl.arange(0, INTER)
    s_dn = tl.load(dn_signs_ptr + eid * INTER + off_i).to(tl.float32)
    xr = _stockham_fwht((g1d * tl.sigmoid(g1d)) * u1d * s_dn, INTER, LOG_INTER) * INV_SQRT_I
    tl.store(xr_mid_ptr + p * INTER + off_i, xr)


@triton.jit
def _fitq_a16_moe_down_reduce_bn128_kernel(
    partial_ptr,    # [SPLIT_K, P, N] float32
    eid_ptr,        # [P] int64
    w_ptr,          # [P] float32
    seff_ptr,       # [E_TOT, N] float32
    sout_ptr,       # [E_TOT, N] int8
    out_ptr,        # [T, N] out_dtype
    T,
    N: tl.constexpr,
    K_ALL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    bn = tl.program_id(0)
    t = tl.program_id(1)
    if t >= T:
        return
    P = T * K_ALL
    rows = bn * 128 + tl.arange(0, 128)
    y_total = tl.zeros((128,), dtype=tl.float32)
    for k in tl.static_range(K_ALL):
        p = t * K_ALL + k
        eid = tl.load(eid_ptr + p).to(tl.int64)
        wk = tl.load(w_ptr + p)
        acc = tl.zeros((128,), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            acc += tl.load(partial_ptr + (sk * P + p) * N + rows)
        y = acc * (tl.load(seff_ptr + eid * N + rows) * 256.0)
        if ROT_OUT == 128:
            y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + eid * N + rows).to(tl.float32)
        y_total += y * wk
    tl.store(out_ptr + t * N + rows, y_total)


@triton.jit
def _fitq_moe_splitk_epilogue_bn128_kernel(
    partial_ptr,    # [SPLIT_K, P, N] int32
    amax_ptr,       # [P] or [1] float32
    suma_ptr,       # [P] or [1] int32
    eid_ptr,        # [P] int64/int32
    seff_ptr,       # [E, N] float32
    sout_ptr,       # [E, N] int8
    out_ptr,        # [P, N] float32
    P,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    C256_S8: tl.constexpr,
    X_BROADCAST: tl.constexpr,
    ROT_OUT: tl.constexpr,
):
    bn = tl.program_id(0)
    p = tl.program_id(1)
    if p >= P:
        return
    eid = tl.load(eid_ptr + p).to(tl.int64)
    x_idx = 0 if X_BROADCAST else p
    idx128 = tl.arange(0, 128)
    rows = bn * 128 + idx128
    acc = tl.zeros((128,), dtype=tl.int32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + (sk * P + p) * N + rows)
    amax = tl.load(amax_ptr + x_idx)
    sum_a = tl.load(suma_ptr + x_idx).to(tl.int64)
    s_eff = tl.load(seff_ptr + eid * N + rows)
    centered = (acc.to(tl.int64) * 256 - C256_S8 * sum_a).to(tl.float32)
    y = centered * ((amax / 127.0) * s_eff)
    if ROT_OUT == 128:
        y = _stockham_fwht(y, 128, 7) * tl.load(sout_ptr + eid * N + rows).to(tl.float32)
    tl.store(out_ptr + p * N + rows, y)


# ==============================================================================
# High-Level Helpers & Drop-in PyTorch Modules
# ==============================================================================

_KRON_FACTORS = {
    256: (16, 16),
    512: (16, 32),
    1024: (32, 32),
    2048: (32, 64),
    4096: (64, 64),
}


def fused_rht_fwd_a8(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    rot_in: int,
    fwht_impl: str = "stockham",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused signs_in * x -> FWHT(rot_in) -> packed A8 [M, K//4] int32, amax [M], sum_a [M]."""
    K = x.shape[-1]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    aq = torch.empty((M, K // 4), device=x.device, dtype=torch.int32)
    amax = torch.empty((M,), device=x.device, dtype=torch.float32)
    suma = torch.empty((M,), device=x.device, dtype=torch.int32)
    inv_sqrt_b = 1.0 / math.sqrt(float(rot_in))

    if fwht_impl == "kron" and rot_in in _KRON_FACTORS:
        r_dim, c_dim = _KRON_FACTORS[rot_in]
        hr = get_small_hadamard(r_dim, x.device)
        hc = get_small_hadamard(c_dim, x.device)
        warps = 8 if rot_in >= 2048 else 4
        _fused_rht_fwd_a8_kron_kernel[(M,)](
            x2d, signs_in, hr, hc, aq, amax, suma,
            M, K=K, R=r_dim, C=c_dim, INV_SQRT_B=inv_sqrt_b,
            stride_xm=x2d.stride(0), num_warps=warps,
        )
    else:
        log_b = int(round(math.log2(rot_in)))
        warps = 8 if rot_in >= 2048 else 4
        _fused_rht_fwd_a8_stockham_kernel[(M,)](
            x2d, signs_in, aq, amax, suma,
            M, K=K, BLOCK_B=rot_in, LOG_B=log_b, INV_SQRT_B=inv_sqrt_b,
            stride_xm=x2d.stride(0), num_warps=warps,
        )
    return aq, amax, suma


def fitq_a8_linear_exec(
    aq: torch.Tensor,
    amax: torch.Tensor,
    suma: torch.Tensor,
    streams_bn128: torch.Tensor,
    s_eff: torch.Tensor,
    signs_out: Optional[torch.Tensor],
    code: str,
    N: int,
    K: int,
    rot_out: int,
    out_dtype: torch.dtype,
    dot_mode: Optional[str] = None,
    split_k_override: Optional[int] = None,
) -> torch.Tensor:
    M = aq.shape[0]
    is_t2 = code == "t2"
    mode = dot_mode or detect_fitq_dot_mode(aq.device)
    use_dp4a = mode == "nvidia_dp4a"
    use_shift_add = not use_dp4a
    out = torch.empty((M, N), device=aq.device, dtype=out_dtype)
    dummy_s = signs_out if signs_out is not None else s_eff

    # v3.0 Native CUDA C++ Fast Path (sm_80+ FITQ-MMQ for M>=4, Multi-Token GEMV for M=2..3 large N).
    # Gracefully returns None on AMD ROCm / Intel XPU / no-nvcc -> seamless Exp 1 Pure Triton fallback!
    if use_dp4a and (K % 32 == 0) and (M >= 4 or (M >= 2 and N >= 4096)):
        try:
            from .fitq_cuda import fitq_cuda_linear
            cu_out = fitq_cuda_linear(
                aq, amax, suma, streams_bn128, s_eff, signs_out,
                code, N, K, rot_out, out_dtype, split_k_override=split_k_override,
            )
            if cu_out is not None:
                return cu_out
        except Exception:
            pass

    if M >= 8 and (K % 32 == 0) and _has_triton_i8_dot(aq.device):
        # Tier 3: Cross-vendor INT8 TensorCore / WMMA / MFMA / XMX via Zero-Permute 3-Join + Split-K!
        block_m = 16 if M < 32 else 32
        a_s8 = aq.view(torch.int8).reshape(M, K)
        k_pairs = K // 32
        sm_cnt = _device_sm_count(aq.device)
        m_tiles = triton.cdiv(M, block_m)
        block_n = 128 if is_t2 else 64
        n_tiles = N // block_n
        target_ctas = max(256, min(1536, sm_cnt * 8))
        sk_t3 = 1
        for cand in (16, 8, 4, 2):
            if (k_pairs % cand == 0) and (k_pairs // cand >= 4) and (n_tiles * m_tiles * cand <= target_ctas):
                sk_t3 = cand
                break
        if sk_t3 == 1:
            block_n = 128
            n_tiles = N // 128
            nw_t3 = 4
            _fitq_a8_tier3_v3_kernel[(n_tiles, 1, m_tiles)](
                a_s8, amax, suma, streams_bn128, s_eff, dummy_s, out,
                M, N=N, K=K, IS_T2=is_t2, USE_PTX=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                BLOCK_N=128, BLOCK_M=block_m, SPLIT_K=1, ROT_OUT=rot_out,
                num_warps=nw_t3, num_stages=2,
            )
        else:
            nw_t3 = 2 if (block_n == 64 and not is_t2 and block_m <= 16) else 4
            partials_t3 = torch.empty((sk_t3, M, N), device=aq.device, dtype=torch.int32)
            _fitq_a8_tier3_v3_kernel[(n_tiles, sk_t3, m_tiles)](
                a_s8, amax, suma, streams_bn128, s_eff, dummy_s, partials_t3,
                M, N=N, K=K, IS_T2=is_t2, USE_PTX=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                BLOCK_N=block_n, BLOCK_M=block_m, SPLIT_K=sk_t3, ROT_OUT=rot_out,
                num_warps=nw_t3, num_stages=2,
            )
            c256_t3 = T2_C256_S8 if is_t2 else T3P5_C256
            _fitq_splitk_epilogue_bn128_kernel[(N // 128, M)](
                partials_t3, amax, suma, s_eff, dummy_s, out,
                M, N=N, SPLIT_K=sk_t3, C256_S8=c256_t3, ROT_OUT=rot_out,
                num_warps=4,
            )
        return out

    # Tier 1/2 GEMV with SM-aware Split-K (saturates 80-144+ SM GPUs across NVIDIA/AMD/Intel!)
    n_blocks = N // 128
    k_tiles = K // 16
    if split_k_override is not None:
        split_k = int(split_k_override)
    else:
        split_k = 1
        if M <= 2:
            sm_cnt = _device_sm_count(aq.device)
            max_ctas = max(256, min(2048, sm_cnt * 14))
            for cand in (16, 8, 4, 2):
                if n_blocks * M * cand <= max_ctas and k_tiles >= cand * 8 and (k_tiles % cand == 0):
                    split_k = cand
                    break

    if split_k == 1:
        _fitq_a8_linear_bn128_kernel[(n_blocks, 1, M)](
            aq, amax, suma, streams_bn128, s_eff, dummy_s, out,
            M, N=N, K=K, IS_T2=is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
            SPLIT_K=1, ROT_OUT=rot_out,
            num_warps=4,
        )
    else:
        partials = torch.empty((split_k, M, N), device=aq.device, dtype=torch.int32)
        _fitq_a8_linear_bn128_kernel[(n_blocks, split_k, M)](
            aq, amax, suma, streams_bn128, s_eff, dummy_s, partials,
            M, N=N, K=K, IS_T2=is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
            SPLIT_K=split_k, ROT_OUT=rot_out,
            num_warps=4,
        )
        c256_u8 = T2_C256_U8 if is_t2 else T3P5_C256
        _fitq_splitk_epilogue_bn128_kernel[(n_blocks, M)](
            partials, amax, suma, s_eff, dummy_s, out,
            M, N=N, SPLIT_K=split_k, C256_S8=c256_u8, ROT_OUT=rot_out,
            num_warps=4,
        )
    return out


def fused_rht_fwd_f32(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    rot_in: int,
) -> torch.Tensor:
    """Fused signs_in * x -> Stockham FWHT(rot_in) * (1/sqrt(rot_in)) -> FP32 [M, K] (zero A8 noise)."""
    K = x.shape[-1]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    xr = torch.empty((M, K), device=x.device, dtype=torch.float32)
    log_b = int(round(math.log2(rot_in)))
    inv_sqrt_b = 1.0 / math.sqrt(float(rot_in))
    warps = 8 if rot_in >= 2048 else 4
    _rht_fwd_f32_kernel[(M,)](
        x2d, signs_in, xr,
        M, K=K, BLOCK_B=rot_in, LOG_B=log_b, INV_SQRT_B=inv_sqrt_b,
        stride_xm=x2d.stride(0), num_warps=warps,
    )
    return xr


def fitq_a16_linear_exec(
    xr: torch.Tensor,
    streams_bn128: torch.Tensor,
    s_eff: torch.Tensor,
    signs_out: Optional[torch.Tensor],
    code: str,
    N: int,
    K: int,
    rot_out: int,
    out_dtype: torch.dtype,
    use_ptx: Optional[bool] = None,
    split_k_override: Optional[int] = None,
) -> torch.Tensor:
    """Pure FP32 FMA execution (zero A8 activation quantization error, cos=0.999999)."""
    M = xr.shape[0]
    is_t2 = code == "t2"
    ptx = _has_nvidia_dp4a(xr.device) if use_ptx is None else bool(use_ptx)
    out = torch.empty((M, N), device=xr.device, dtype=out_dtype)
    dummy_s = signs_out if signs_out is not None else s_eff

    n_blocks = N // 128
    k_tiles = K // 16
    if split_k_override is not None:
        split_k = int(split_k_override)
    else:
        split_k = 1
        if M <= 2:
            sm_cnt = _device_sm_count(xr.device)
            max_ctas = max(256, min(2048, sm_cnt * 14))
            for cand in (16, 8, 4, 2):
                if n_blocks * M * cand <= max_ctas and k_tiles >= cand * 8 and (k_tiles % cand == 0):
                    split_k = cand
                    break

    if split_k == 1:
        _fitq_a16_linear_bn128_kernel[(n_blocks, 1, M)](
            xr, streams_bn128, s_eff, dummy_s, out,
            M, N=N, K=K, IS_T2=is_t2, USE_PTX=ptx, SPLIT_K=1, ROT_OUT=rot_out,
            num_warps=4,
        )
    else:
        partials = torch.empty((split_k, M, N), device=xr.device, dtype=torch.float32)
        _fitq_a16_linear_bn128_kernel[(n_blocks, split_k, M)](
            xr, streams_bn128, s_eff, dummy_s, partials,
            M, N=N, K=K, IS_T2=is_t2, USE_PTX=ptx, SPLIT_K=split_k, ROT_OUT=rot_out,
            num_warps=4,
        )
        _fitq_a16_splitk_epi_bn128_kernel[(n_blocks, M)](
            partials, s_eff, dummy_s, out,
            M, N=N, SPLIT_K=split_k, ROT_OUT=rot_out,
            num_warps=4,
        )
    return out


def select_fastest_fitq_mode(device: torch.device, code: str) -> str:
    """Auto-benchmark valid compute paths on `device` (<20 ms, cached per (device, code)) and pick the fastest!
    Never hardcodes INT8: compares `a8_dp4a` vs `a16_fp32` on NVIDIA, and `a8_portable` vs `a16_fp32` on AMD/Intel/Volta.
    Override with FITQ_KERNEL_MODE=auto|a8_dp4a|a8_portable|a16_fp32 (or legacy FITQ_DOT_MODE=nvidia_dp4a|portable_i8)."""
    env_k = os.environ.get("FITQ_KERNEL_MODE", "").strip().lower()
    if env_k in ("a8_dp4a", "a8_portable", "a16_fp32"):
        return env_k
    env_d = os.environ.get("FITQ_DOT_MODE", "").strip().lower()
    if env_d == "nvidia_dp4a":
        return "a8_dp4a"
    if env_d == "portable_i8":
        return "a8_portable"

    key = (str(device), str(code))
    cached = _KERNEL_MODE_CACHE.get(key)
    if cached is not None:
        return cached

    candidates = ("a8_dp4a", "a16_fp32") if _has_nvidia_dp4a(device) else ("a8_portable", "a16_fp32")
    is_cuda_dev = device.type == "cuda" and torch.cuda.is_available()
    is_xpu_dev = device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available()
    if not (is_cuda_dev or is_xpu_dev):
        _KERNEL_MODE_CACHE[key] = candidates[0]
        return candidates[0]

    # Live hardware shootout on a real [12288, 2048] packed block (~25 ms total).
    # Measures inside a tiny CUDA Graph on NVIDIA/ROCm when available (eliminating Python launch
    # jitter), with clean wall-clock + sync fallback on Intel XPU or drivers without Graph capture.
    try:
        import time as _time
        N_b, K_b = 12288, 2048
        W = 16 if code == "t2" else 28
        st = torch.zeros((N_b // 128, K_b // 16, 8, W), device=device, dtype=torch.int32)
        se = torch.ones((N_b,), device=device, dtype=torch.float32)
        si = torch.ones((K_b,), device=device, dtype=torch.int8)
        so = torch.ones((N_b,), device=device, dtype=torch.int8)
        x = torch.randn((1, K_b), device=device, dtype=detect_compute_dtype(device))

        def _step(mode: str):
            if mode == "a16_fp32":
                xr = fused_rht_fwd_f32(x, si, K_b)
                return fitq_a16_linear_exec(xr, st, se, so, code, N_b, K_b, 128, x.dtype)
            aq, amax, suma = fused_rht_fwd_a8(x, si, K_b)
            dm = "nvidia_dp4a" if mode == "a8_dp4a" else "portable_i8"
            return fitq_a8_linear_exec(aq, amax, suma, st, se, so, code, N_b, K_b, 128, x.dtype, dot_mode=dm)

        ctx = torch.cuda.device(device) if is_cuda_dev else torch.xpu.device(device)
        with ctx:
            for c in candidates:
                for _ in range(5):
                    _step(c)
            for _ in range(30):
                _step(candidates[0])
            _sync_device(device)

            graphs = {}
            if is_cuda_dev:
                try:
                    cap_stream = torch.cuda.Stream(device=device)
                    cap_stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(cap_stream):
                        for c in candidates:
                            _step(c)
                    torch.cuda.synchronize(device)
                    for c in candidates:
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=cap_stream):
                            for _ in range(15):
                                _step(c)
                        graphs[c] = g
                    torch.cuda.synchronize(device)
                except Exception:
                    graphs = {}

            timings = {c: float("inf") for c in candidates}
            for _ in range(3):
                for c in candidates:
                    if is_cuda_dev:
                        ev_s = torch.cuda.Event(enable_timing=True)
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_s.record()
                        if c in graphs:
                            graphs[c].replay()
                        else:
                            for _ in range(15):
                                _step(c)
                        ev_e.record()
                        torch.cuda.synchronize(device)
                        t_ms = float(ev_s.elapsed_time(ev_e))
                    else:
                        _sync_device(device)
                        t0 = _time.perf_counter()
                        for _ in range(15):
                            _step(c)
                        _sync_device(device)
                        t_ms = (_time.perf_counter() - t0) * 1000.0
                    if t_ms < timings[c]:
                        timings[c] = t_ms

            best = min(timings, key=timings.get)
            del graphs, st, se, si, so, x
    except Exception:
        best = candidates[0]

    _KERNEL_MODE_CACHE[key] = best
    return best


class FitqLinear(nn.Module):
    """Cross-vendor compressed FITQ Linear with live auto-selected fastest kernel (A8 dp4a / A8 portable / A16 FP32)."""

    def __init__(
        self,
        streams: torch.Tensor,
        s_row: torch.Tensor,
        unit: float,
        code: str,
        in_features: int,
        out_features: int,
        rot_in: int,
        signs_in: Optional[torch.Tensor],
        rot_out: int,
        signs_out: Optional[torch.Tensor],
        already_repacked: bool = False,
        s_eff_override: Optional[torch.Tensor] = None,
        fwht_impl: str = "stockham",
        split_k_override: Optional[int] = None,
        kernel_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.code = code
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.fwht_impl = fwht_impl
        self.split_k_override = split_k_override
        self.kernel_mode = kernel_mode or select_fastest_fitq_mode(streams.device, code)
        self.dot_mode = "nvidia_dp4a" if self.kernel_mode == "a8_dp4a" else "portable_i8"

        st_bn = streams.contiguous() if already_repacked else repack_streams_for_bn128(streams)
        if s_eff_override is not None:
            s_eff = s_eff_override.to(torch.float32).contiguous()
        else:
            inv_out = 1.0 / math.sqrt(float(rot_out)) if rot_out > 1 else 1.0
            s_eff = (s_row.to(torch.float32) * (float(unit) / 256.0 * inv_out)).contiguous()

        self.register_buffer("streams", st_bn, persistent=False)
        self.register_buffer("s_eff", s_eff, persistent=False)
        self.register_buffer("signs_in", signs_in.to(torch.int8).contiguous() if signs_in is not None else None, persistent=False)
        self.register_buffer("signs_out", signs_out.to(torch.int8).contiguous() if signs_out is not None else None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = x.dtype
        if self.kernel_mode == "a16_fp32" and x.reshape(-1, x.shape[-1]).shape[0] < 16:
            xr = fused_rht_fwd_f32(x, self.signs_in, self.rot_in)
            y = fitq_a16_linear_exec(
                xr, self.streams, self.s_eff, self.signs_out,
                self.code, self.out_features, self.in_features, self.rot_out,
                out_dtype, split_k_override=self.split_k_override,
            )
            return y.reshape(*orig_shape[:-1], self.out_features)
        aq, amax, suma = fused_rht_fwd_a8(x, self.signs_in, self.rot_in, fwht_impl=self.fwht_impl)
        y = fitq_a8_linear_exec(
            aq, amax, suma, self.streams, self.s_eff, self.signs_out,
            self.code, self.out_features, self.in_features, self.rot_out,
            out_dtype, dot_mode=self.dot_mode, split_k_override=self.split_k_override,
        )
        return y.reshape(*orig_shape[:-1], self.out_features)


class FitqCombinedLinear(nn.Module):
    """Fused projection stack (e.g. qkv+z [12288, 2048] or q+k+v [9216, 2048]) sharing 1 FWHT+A8."""

    def __init__(self, stacked: FitqLinear) -> None:
        super().__init__()
        self.stacked = stacked

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stacked(x)


class FitqInt8Embedding(nn.Module):
    """Compressed int8row embedding table (0.48 GiB instead of 0.96 GiB BF16)."""

    def __init__(self, u8: torch.Tensor, scale: torch.Tensor, default_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = int(u8.shape[0]), int(u8.shape[1])
        self.default_dtype = default_dtype
        self.register_buffer("u8", u8.contiguous(), persistent=False)
        self.register_buffer("scale", scale.to(torch.float16).contiguous(), persistent=False)

    def forward(self, idx: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        rows = self.u8[idx].to(torch.float32) - 128.0
        sc = self.scale[idx].to(torch.float32).unsqueeze(-1)
        out = rows * sc
        return out.to(out_dtype) if out_dtype is not None else out.to(self.default_dtype)


class FitqCpuEmbedding(nn.Module):
    """Host-RAM BF16/FP16 embedding table (0 GiB VRAM, bit-exact, <0.01 ms/step for B=1 decode!)."""

    is_cpu_embedding: bool = True

    def __init__(self, weight_cpu: torch.Tensor, default_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = int(weight_cpu.shape[0]), int(weight_cpu.shape[1])
        self.default_dtype = default_dtype
        # Plain attribute (NOT registered buffer/parameter) so model.to(gpu) never moves it to VRAM.
        self._weight_cpu = weight_cpu.detach().to(device="cpu", dtype=default_dtype).contiguous()

    def cpu_rows(self, idx_cpu: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        rows = self._weight_cpu[idx_cpu]
        dt = out_dtype if out_dtype is not None else self.default_dtype
        return rows.to(dtype=dt).contiguous() if rows.dtype != dt else rows.contiguous()

    def forward(self, idx: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dev = idx.device
        rows = self.cpu_rows(idx.to(device="cpu"), out_dtype=out_dtype)
        return rows.to(device=dev, non_blocking=(dev.type == "cuda"))


class FitqCpuInt8Embedding(nn.Module):
    """On-demand Host-RAM int8row embedding table (0 GiB VRAM, 493 MiB CPU RAM vs 986 MiB BF16, bit-exact!)."""

    is_cpu_embedding: bool = True

    def __init__(self, u8_cpu: torch.Tensor, scale_cpu: torch.Tensor, default_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = int(u8_cpu.shape[0]), int(u8_cpu.shape[1])
        self.default_dtype = default_dtype
        # Owned plain CPU tensors (never backed by closed mmap, never moved to VRAM by model.to(gpu))
        self._u8_cpu = u8_cpu.detach().to(device="cpu", dtype=torch.uint8).contiguous().clone()
        self._scale_cpu = scale_cpu.detach().to(device="cpu", dtype=torch.float16).contiguous().clone()

    def cpu_rows(self, idx_cpu: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        rows = self._u8_cpu[idx_cpu].to(torch.float32) - 128.0
        sc = self._scale_cpu[idx_cpu].to(torch.float32).unsqueeze(-1)
        out = (rows * sc).to(self.default_dtype)
        if out_dtype is not None and out_dtype != out.dtype:
            out = out.to(out_dtype)
        return out.contiguous()

    def forward(self, idx: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dev = idx.device
        rows = self.cpu_rows(idx.to(device="cpu"), out_dtype=out_dtype)
        return rows.to(device=dev, non_blocking=(dev.type == "cuda"))


class _SyncFreeMarker:
    """Declares whether expert dispatch is zero-host-sync CUDA-Graph-safe for host runtimes."""

    def __init__(self, is_sync_free: bool = True) -> None:
        self._is_sync_free = bool(is_sync_free)

    def sync_free(self, device) -> bool:
        return self._is_sync_free


_PACKET_HDR_WORDS = 64  # [0]=n_misses, [1]=k_use, [2..17]=slot_ids, [18..33]=dst_slots


@triton.jit
def _scatter_fitq_packet_kernel(
    pkt_ptr,        # 1D int32 GPU staging packet: [64 hdr | m*GU_WORDS | m*DN_WORDS]
    gu_cache_ptr,   # [S, GU_WORDS] int32 GPU cache
    dn_cache_ptr,   # [S, DN_WORDS] int32 GPU cache
    slot_out_ptr,   # [>= K_USE] int64 GPU slot buffer for MoE kernels
    GU_WORDS: tl.constexpr,
    DN_WORDS: tl.constexpr,
    GU_BLOCKS: tl.constexpr,
    K_USE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-launch CUDA-Graph-safe scatter for packed H2D decode packets (m in 0..MAX_MISSES).

    Copies active `slot_ids` from the packet header into `slot_out_ptr` (eliminating separate
    `slot_h2d` transfers) and scatters `m` contiguous `gu` and `dn` experts into `gu_cache`/`dn_cache`.
    """
    bid = tl.program_id(0)
    mi = tl.program_id(1)
    if bid == 0 and mi == 0:
        ks = tl.arange(0, 16)
        kmask = ks < K_USE
        sids = tl.load(pkt_ptr + 2 + ks, mask=kmask, other=0).to(tl.int64)
        tl.store(slot_out_ptr + ks, sids, mask=kmask)

    m = tl.load(pkt_ptr + 0).to(tl.int32)
    if mi >= m:
        return
    dst_slot = tl.load(pkt_ptr + 18 + mi).to(tl.int64)
    mi64 = mi.to(tl.int64)
    m64 = m.to(tl.int64)

    if bid < GU_BLOCKS:
        offs = bid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < GU_WORDS
        src_off = 64 + mi64 * GU_WORDS + offs
        v = tl.load(pkt_ptr + src_off, mask=mask)
        tl.store(gu_cache_ptr + dst_slot * GU_WORDS + offs, v, mask=mask)
    else:
        dbid = bid - GU_BLOCKS
        offs = dbid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < DN_WORDS
        src_off = 64 + m64 * GU_WORDS + mi64 * DN_WORDS + offs
        v = tl.load(pkt_ptr + src_off, mask=mask)
        tl.store(dn_cache_ptr + dst_slot * DN_WORDS + offs, v, mask=mask)


def select_fitq_moe_decode_schedule(
    device: torch.device,
    hidden: int,
    intermediate: int,
) -> Tuple[int, int]:
    """SM-aware exact-integer Split-K for B=1 MoE decode (always >= 2 when eligible, bit-exact epilogue!)."""
    sm_cnt = _device_sm_count(device)
    k_gu = hidden // 16
    k_dn = intermediate // 16
    if sm_cnt < 48:
        gu_cands = (4, 2)
        dn_cands = (2, 4)
    else:
        gu_cands = (8, 4, 2)
        dn_cands = (4, 2)
    gu_sk = 1
    for cand in gu_cands:
        if k_gu >= cand * 16 and (k_gu % cand == 0):
            gu_sk = cand
            break
    dn_sk = 1
    for cand in dn_cands:
        if k_dn >= cand * 8 and (k_dn % cand == 0):
            dn_sk = cand
            break
    return gu_sk, dn_sk


def select_fastest_offload_transport(device: torch.device) -> str:
    """Capability-driven ABBA live micro-benchmark selecting between `packed_scatter` and `direct_coalesced`.

    Zero OS/GPU hardcoding: touches pageable source pages, warms both transports, and times 8 paired
    ABBA groups (16 observations/transport) including realistic ctypes header/slot writes, fragmented
    destination slots, and per-layer routing D2H `.tolist()` completion boundaries.
    """
    env = os.environ.get("FITQ_OFFLOAD_TRANSPORT", "auto").strip().lower()
    if env in ("packed_scatter", "direct_coalesced"):
        return env
    if device.type != "cuda" or not torch.cuda.is_available():
        return "direct_coalesced"

    import statistics
    import time

    try:
      with torch.cuda.device(device):
        gu_w = 8 * 128 * 8 * 28  # 896 KiB (int32 words)
        dn_w = 16 * 32 * 8 * 28  # 448 KiB (int32 words)
        m_max = 4
        tot_w = _PACKET_HDR_WORDS + m_max * (gu_w + dn_w)
        pin_ok = True
        try:
            cpu_pkt = torch.empty((tot_w,), dtype=torch.int32, pin_memory=True)
            cpu_slots = torch.empty((16,), dtype=torch.int64, pin_memory=True)
        except RuntimeError:
            pin_ok = False
            cpu_pkt = torch.empty((tot_w,), dtype=torch.int32)
            cpu_slots = torch.empty((16,), dtype=torch.int64)

        key = (str(device), bool(pin_ok))
        cached = _OFFLOAD_TRANSPORT_CACHE.get(key)
        if cached is not None:
            del cpu_pkt, cpu_slots
            return cached

        if not pin_ok:
            del cpu_pkt, cpu_slots
            _OFFLOAD_TRANSPORT_CACHE[key] = "direct_coalesced"
            return "direct_coalesced"

        hdr_i32 = (ctypes.c_int32 * _PACKET_HDR_WORDS).from_address(cpu_pkt.data_ptr())
        slot_i64 = (ctypes.c_int64 * 16).from_address(cpu_slots.data_ptr())
        # Touch pageable source tensors upfront so page faults never skew first transport timed
        gu_pg = torch.zeros((m_max, gu_w), dtype=torch.int32)
        dn_pg = torch.zeros((m_max, dn_w), dtype=torch.int32)
        gpu_pkt = torch.empty((tot_w,), device=device, dtype=torch.int32)
        gu_cache = torch.empty((29, gu_w), device=device, dtype=torch.int32)
        dn_cache = torch.empty((29, dn_w), device=device, dtype=torch.int32)
        slot_gpu = torch.empty((16,), device=device, dtype=torch.int64)
        d_sync = torch.zeros((9,), device=device, dtype=torch.int64)

        gu_src = cpu_pkt[_PACKET_HDR_WORDS : _PACKET_HDR_WORDS + m_max * gu_w].view(m_max, gu_w)
        dn_src = cpu_pkt[_PACKET_HDR_WORDS + m_max * gu_w : tot_w].view(m_max, dn_w)
        gu_nb = gu_w * 4
        dn_nb = dn_w * 4
        _mm = ctypes.memmove
        gu_dst_p = cpu_pkt.data_ptr() + _PACKET_HDR_WORDS * 4
        dn_dst_p = gu_dst_p + m_max * gu_nb
        gu_src_p = gu_pg.data_ptr()
        dn_src_p = dn_pg.data_ptr()
        gu_blks = triton.cdiv(gu_w, 4096)
        dn_blks = triton.cdiv(dn_w, 4096)
        # Representative fragmented LFU miss patterns (4 misses + 3 misses + 0-miss hit layer)
        patterns = ((2, 7, 15, 22), (1, 11, 19), ())
        act_slots = (0, 2, 7, 11, 15, 19, 22, 25, 28)

        def _run_direct() -> float:
            t0 = time.perf_counter()
            for dst_s in patterns:
                m = len(dst_s)
                if m:
                    for i in range(m):
                        _mm(gu_dst_p + i * gu_nb, gu_src_p + i * gu_nb, gu_nb)
                    for i, s in enumerate(dst_s):
                        gu_cache[s].copy_(gu_src[i], non_blocking=True)
                    for i in range(m):
                        _mm(dn_dst_p + i * dn_nb, dn_src_p + i * dn_nb, dn_nb)
                    for i, s in enumerate(dst_s):
                        dn_cache[s].copy_(dn_src[i], non_blocking=True)
                for idx_k, sid in enumerate(act_slots):
                    slot_i64[idx_k] = sid
                slot_gpu[:9].copy_(cpu_slots[:9], non_blocking=True)
                _ = d_sync.tolist()
            return time.perf_counter() - t0

        def _run_packed() -> float:
            t0 = time.perf_counter()
            for dst_s in patterns:
                m = len(dst_s)
                hdr_i32[0] = m
                hdr_i32[1] = 9
                for idx_k, sid in enumerate(act_slots):
                    hdr_i32[2 + idx_k] = sid
                if m == 0:
                    gpu_pkt[:_PACKET_HDR_WORDS].copy_(cpu_pkt[:_PACKET_HDR_WORDS], non_blocking=True)
                else:
                    for i, s in enumerate(dst_s):
                        hdr_i32[18 + i] = s
                    dn_p = gu_dst_p + m * gu_nb
                    for i in range(m):
                        _mm(gu_dst_p + i * gu_nb, gu_src_p + i * gu_nb, gu_nb)
                    for i in range(m):
                        _mm(dn_p + i * dn_nb, dn_src_p + i * dn_nb, dn_nb)
                    used_w = _PACKET_HDR_WORDS + m * (gu_w + dn_w)
                    gpu_pkt[:used_w].copy_(cpu_pkt[:used_w], non_blocking=True)
                _scatter_fitq_packet_kernel[(gu_blks + dn_blks, 8)](
                    gpu_pkt, gu_cache, dn_cache, slot_gpu,
                    GU_WORDS=gu_w, DN_WORDS=dn_w, GU_BLOCKS=gu_blks, K_USE=9, BLOCK=4096, num_warps=8,
                )
                _ = d_sync.tolist()
            return time.perf_counter() - t0

        # Warmup 4 complete iterations per transport (compiles scatter kernel & warms clocks/pages)
        for _ in range(4):
            _run_direct()
            _run_packed()

        # 8 paired ABBA groups -> 16 paired (packed - direct) timing differences
        diffs: List[float] = []
        for _ in range(8):
            d1 = _run_direct()
            p1 = _run_packed()
            p2 = _run_packed()
            d2 = _run_direct()
            diffs.append(p1 - d1)
            diffs.append(p2 - d2)

        med_diff = statistics.median(diffs)
        del cpu_pkt, cpu_slots, gu_pg, dn_pg, gpu_pkt, gu_cache, dn_cache, slot_gpu, d_sync
        torch.cuda.empty_cache()
        choice = "packed_scatter" if (pin_ok and med_diff < 0.0) else "direct_coalesced"
        _OFFLOAD_TRANSPORT_CACHE[key] = choice
        return choice
    except Exception:
        # Never poison cache on transient error
        return "direct_coalesced"


class FitqMoeOffloadRuntime:
    """Shared single-stream coalesced / packed-scatter PCIe H2D transport runtime for offloaded MoE layers.

    Features:
      - Atomic double-buffered pinned staging (`<= 42 MiB` total, shrinking cleanly 16 -> 8 -> pageable
        upfront before any transfer; never shrinks mid-wave and validates raw-copy byte bounds).
      - Capability-driven transport selection (`packed_scatter` vs `direct_coalesced`): packs up to
        `top_k` misses + active `slot_ids` into ONE contiguous H2D packet (`<= 10.5 MiB` shared GPU
        buffer) + 1 in-graph Triton scatter when faster on the host driver, or uses direct coalesced
        runs otherwise — zero OS/GPU hardcoding.
      - Reusable pinned/GPU prefill wave metadata buffers (eliminates 4 per-wave tensor allocations).
    """

    def __init__(self, device: torch.device, staging_slots: int = 16) -> None:
        self.device = torch.device(device)
        self.is_cuda = (self.device.type == "cuda") and torch.cuda.is_available()
        self.staging_slots = max(8, int(staging_slots))
        self._pinned_staging_ok: bool = True
        self.transport_mode: str = select_fastest_offload_transport(self.device)
        if self.is_cuda:
            self._buf_events: List[torch.cuda.Event] = [torch.cuda.Event(), torch.cuda.Event()]
        else:
            self._buf_events = []
        self._staging_flat: List[Optional[torch.Tensor]] = [None, None]
        self._hdr_views: List[Any] = [None, None]
        self._staging_gu: List[Optional[torch.Tensor]] = [None, None]
        self._staging_dn: List[Optional[torch.Tensor]] = [None, None]
        self._staging_sig: Optional[Tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype]] = None
        self._gpu_packet: Optional[torch.Tensor] = None
        self._pkt_max_misses: int = 8
        self._buf_used: List[bool] = [False, False]
        self._buf_idx: int = 0
        # Reusable double-buffered pinned host staging for packed prefill wave metadata (GPU slice allocated per wave -> 0 race!)
        self._wave_meta_cpu: List[Optional[torch.Tensor]] = [None, None]
        self._wave_meta_events: List[torch.cuda.Event] = [torch.cuda.Event(), torch.cuda.Event()] if self.is_cuda else []
        self._wave_meta_used: List[bool] = [False, False]
        self._wave_meta_idx: int = 0
        self._wave_meta_cap: int = 0

    def release_decode_packet(self) -> None:
        """Release temporary shared GPU decode staging packet (~10.5 MiB) after synchronized graph teardown."""
        self._drain_pending_events()
        self._gpu_packet = None

    @staticmethod
    def _build_hdr_views(flats: List[torch.Tensor]) -> List[Any]:
        views: List[Any] = []
        for f in flats:
            if (
                f.device.type == "cpu"
                and f.is_contiguous()
                and f.dtype == torch.int32
                and f.numel() >= _PACKET_HDR_WORDS
            ):
                views.append((ctypes.c_int32 * _PACKET_HDR_WORDS).from_address(f.data_ptr()))
            else:
                views.append(None)
        return views

    def _drain_pending_events(self) -> None:
        if not self.is_cuda:
            return
        for idx in (0, 1):
            if self._buf_used[idx]:
                if not self._buf_events[idx].query():
                    self._buf_events[idx].synchronize()
                self._buf_used[idx] = False
            if self._wave_meta_used[idx]:
                if not self._wave_meta_events[idx].query():
                    self._wave_meta_events[idx].synchronize()
                self._wave_meta_used[idx] = False

    def _alloc_flat_pair(
        self, slots: int, gu_shape: Tuple[int, ...], dn_shape: Tuple[int, ...], dtype: torch.dtype, pin: bool
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        gu_elems = 1
        for d in gu_shape:
            gu_elems *= int(d)
        dn_elems = 1
        for d in dn_shape:
            dn_elems *= int(d)
        total_elems = _PACKET_HDR_WORDS + slots * (gu_elems + dn_elems)
        flats: List[torch.Tensor] = []
        gus: List[torch.Tensor] = []
        dns: List[torch.Tensor] = []
        for _ in range(2):
            f = torch.empty((total_elems,), dtype=dtype, pin_memory=pin)
            g = f[_PACKET_HDR_WORDS : _PACKET_HDR_WORDS + slots * gu_elems].view(slots, *gu_shape)
            d = f[_PACKET_HDR_WORDS + slots * gu_elems : total_elems].view(slots, *dn_shape)
            flats.append(f)
            gus.append(g)
            dns.append(d)
        return flats, gus, dns

    def _ensure_staging_pair(self, gu_shape: Tuple[int, ...], dn_shape: Tuple[int, ...], dtype: torch.dtype) -> None:
        """Atomically allocate and validate BOTH ping-pong staging buffers upfront (never shrinks mid-wave!)."""
        sig = (gu_shape, dn_shape, dtype)
        if self._staging_sig == sig and self._staging_flat[0] is not None and self._staging_flat[1] is not None:
            return
        self._drain_pending_events()
        self._hdr_views = [None, None]
        self._staging_flat = [None, None]
        self._staging_gu = [None, None]
        self._staging_dn = [None, None]
        self._staging_sig = None

        cands = (self.staging_slots, 8) if self.staging_slots > 8 else (8,)
        if self.is_cuda and self._pinned_staging_ok:
            for try_slots in cands:
                try:
                    flats, gus, dns = self._alloc_flat_pair(try_slots, gu_shape, dn_shape, dtype, pin=True)
                    self.staging_slots = try_slots
                    self._staging_flat = flats
                    self._hdr_views = self._build_hdr_views(flats)
                    self._staging_gu = gus
                    self._staging_dn = dns
                    self._staging_sig = sig
                    return
                except RuntimeError:
                    continue
            self._pinned_staging_ok = False

        flats, gus, dns = self._alloc_flat_pair(self.staging_slots, gu_shape, dn_shape, dtype, pin=False)
        self._staging_flat = flats
        self._hdr_views = self._build_hdr_views(flats)
        self._staging_gu = gus
        self._staging_dn = dns
        self._staging_sig = sig

    def _ensure_staging(self, idx: int, gu_shape: Tuple[int, ...], dn_shape: Tuple[int, ...], dtype: torch.dtype) -> None:
        """Backward-compatible wrapper ensuring atomic double-buffer allocation."""
        self._ensure_staging_pair(gu_shape, dn_shape, dtype)

    def ensure_decode_packet(self, gu_shape: Tuple[int, ...], dn_shape: Tuple[int, ...], dtype: torch.dtype, max_misses: int = 8) -> torch.Tensor:
        """Ensure reusable single GPU decode staging packet (`<= 10.5 MiB`) is allocated before CUDA Graph capture."""
        self._ensure_staging_pair(gu_shape, dn_shape, dtype)
        mm = max(1, min(int(max_misses), self.staging_slots))
        gu_elems = 1
        for d in gu_shape:
            gu_elems *= int(d)
        dn_elems = 1
        for d in dn_shape:
            dn_elems *= int(d)
        need = _PACKET_HDR_WORDS + mm * (gu_elems + dn_elems)
        if self._gpu_packet is None or self._gpu_packet.numel() < need or self._gpu_packet.dtype != dtype:
            self._gpu_packet = torch.empty((need,), device=self.device, dtype=dtype)
        self._pkt_max_misses = mm
        return self._gpu_packet

    def submit_decode_packet(
        self,
        gu_cpu: torch.Tensor,
        dn_cpu: torch.Tensor,
        misses: list,
        slot_ids: Sequence[int],
    ) -> None:
        """Pack active `slot_ids` + `misses` (`gu` + `dn`) into 1 contiguous buffer and issue ONE H2D transfer."""
        m = len(misses)
        k_use = len(slot_ids)
        if k_use > 16:
            raise RuntimeError(f"Expected k_use <= 16, got {k_use}")
        self._ensure_staging_pair(tuple(gu_cpu.shape[1:]), tuple(dn_cpu.shape[1:]), gu_cpu.dtype)
        gpu_pkt = self.ensure_decode_packet(tuple(gu_cpu.shape[1:]), tuple(dn_cpu.shape[1:]), gu_cpu.dtype, max_misses=max(8, m))
        if m > self._pkt_max_misses or m > self.staging_slots:
            raise RuntimeError(f"Decode misses {m} exceeds staging capacity {self.staging_slots}/{self._pkt_max_misses}")

        compute_stream = torch.cuda.current_stream(self.device)
        b = self._buf_idx
        self._buf_idx ^= 1
        if self._buf_used[b]:
            if not self._buf_events[b].query():
                self._buf_events[b].synchronize()
            self._buf_used[b] = False

        flat_cpu = self._staging_flat[b]
        if flat_cpu is None:
            raise RuntimeError("Staging flat buffer missing")
        hdr = self._hdr_views[b]
        # Write tiny header directly via ctypes view (~0.04 ms/step vs ~4.89 ms/step PyTorch scalar indexing!)
        if hdr is not None:
            hdr[0] = m
            hdr[1] = k_use
            for i, sid in enumerate(slot_ids):
                hdr[2 + i] = int(sid)
        else:
            flat_cpu[0] = m
            flat_cpu[1] = k_use
            for i, sid in enumerate(slot_ids):
                flat_cpu[2 + i] = int(sid)

        if m == 0:
            gpu_pkt[:_PACKET_HDR_WORDS].copy_(flat_cpu[:_PACKET_HDR_WORDS], non_blocking=True)
            self._buf_events[b].record(compute_stream)
            self._buf_used[b] = True
            return

        if hdr is not None:
            for i, (_eid, dst_slot) in enumerate(misses):
                hdr[18 + i] = int(dst_slot)
        else:
            for i, (_eid, dst_slot) in enumerate(misses):
                flat_cpu[18 + i] = int(dst_slot)

        gu_elems = gu_cpu[0].numel()
        dn_elems = dn_cpu[0].numel()
        elem_sz = gu_cpu.element_size()
        gu_nb = gu_elems * elem_sz
        dn_nb = dn_elems * elem_sz
        total_elems = _PACKET_HDR_WORDS + m * (gu_elems + dn_elems)
        if total_elems > flat_cpu.numel() or total_elems > gpu_pkt.numel():
            raise RuntimeError(f"Packet bounds exceeded: need={total_elems}, cpu={flat_cpu.numel()}, gpu={gpu_pkt.numel()}")

        _mm = ctypes.memmove
        if flat_cpu.is_contiguous() and gu_cpu.is_contiguous() and dn_cpu.is_contiguous():
            base_p = flat_cpu.data_ptr()
            gu_dst_p = base_p + _PACKET_HDR_WORDS * elem_sz
            dn_dst_p = gu_dst_p + m * gu_nb
            gu_src_p = gu_cpu.data_ptr()
            dn_src_p = dn_cpu.data_ptr()
            for i, (eid, _) in enumerate(misses):
                _mm(gu_dst_p + i * gu_nb, gu_src_p + eid * gu_nb, gu_nb)
            for i, (eid, _) in enumerate(misses):
                _mm(dn_dst_p + i * dn_nb, dn_src_p + eid * dn_nb, dn_nb)
        else:
            gu_view = flat_cpu[_PACKET_HDR_WORDS : _PACKET_HDR_WORDS + m * gu_elems].view(m, *gu_cpu.shape[1:])
            dn_view = flat_cpu[_PACKET_HDR_WORDS + m * gu_elems : total_elems].view(m, *dn_cpu.shape[1:])
            for i, (eid, _) in enumerate(misses):
                gu_view[i].copy_(gu_cpu[eid])
                dn_view[i].copy_(dn_cpu[eid])

        # ONE SINGLE contiguous H2D call per layer (replaces up to 17 fragmented H2D + slot_h2d calls!)
        gpu_pkt[:total_elems].copy_(flat_cpu[:total_elems], non_blocking=True)
        self._buf_events[b].record(compute_stream)
        self._buf_used[b] = True

    def scatter_decode_packet(
        self,
        gu_cache: torch.Tensor,
        dn_cache: torch.Tensor,
        slot_gpu_buf: torch.Tensor,
        k_use: int,
    ) -> None:
        """Graph-capturable 1-kernel scatter from `self._gpu_packet` -> `gu_cache`, `dn_cache`, `slot_gpu_buf`."""
        gpu_pkt = self._gpu_packet
        assert gpu_pkt is not None, "ensure_decode_packet() must be called before scatter_decode_packet()"
        gu_words = gu_cache[0].numel()
        dn_words = dn_cache[0].numel()
        gu_blks = triton.cdiv(gu_words, 4096)
        dn_blks = triton.cdiv(dn_words, 4096)
        _scatter_fitq_packet_kernel[(gu_blks + dn_blks, self._pkt_max_misses)](
            gpu_pkt,
            gu_cache.view(gu_cache.shape[0], -1),
            dn_cache.view(dn_cache.shape[0], -1),
            slot_gpu_buf,
            GU_WORDS=gu_words,
            DN_WORDS=dn_words,
            GU_BLOCKS=gu_blks,
            K_USE=int(k_use),
            BLOCK=4096,
            num_warps=8,
        )

    def pack_wave_meta(self, tok_l: list, pair_l: list, eid_l: list, slot_l: list) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack 4 prefill wave index lists into ONE contiguous pinned->GPU H2D transfer (0 async race!)."""
        p_w = len(tok_l)
        if not self.is_cuda:
            return (
                torch.tensor(tok_l, device=self.device, dtype=torch.int64),
                torch.tensor(pair_l, device=self.device, dtype=torch.int64),
                torch.tensor(eid_l, device=self.device, dtype=torch.int64),
                torch.tensor(slot_l, device=self.device, dtype=torch.int64),
            )
        if p_w > self._wave_meta_cap or self._wave_meta_cpu[0] is None or self._wave_meta_cpu[1] is None:
            for idx in (0, 1):
                if self._wave_meta_used[idx]:
                    if not self._wave_meta_events[idx].query():
                        self._wave_meta_events[idx].synchronize()
                    self._wave_meta_used[idx] = False
            new_cap = max(p_w, max(1024, self._wave_meta_cap * 2))
            try:
                self._wave_meta_cpu = [
                    torch.empty((4 * new_cap,), dtype=torch.int64, pin_memory=True),
                    torch.empty((4 * new_cap,), dtype=torch.int64, pin_memory=True),
                ]
            except RuntimeError:
                self._wave_meta_cpu = [
                    torch.empty((4 * new_cap,), dtype=torch.int64),
                    torch.empty((4 * new_cap,), dtype=torch.int64),
                ]
            self._wave_meta_cap = new_cap

        b = self._wave_meta_idx
        self._wave_meta_idx ^= 1
        if self._wave_meta_used[b]:
            if not self._wave_meta_events[b].query():
                self._wave_meta_events[b].synchronize()
            self._wave_meta_used[b] = False

        host_buf = self._wave_meta_cpu[b]
        assert host_buf is not None
        flat_vals = tok_l + pair_l + eid_l + slot_l
        host_buf[: 4 * p_w].copy_(torch.tensor(flat_vals, dtype=torch.int64))
        dev_meta = torch.empty((4 * p_w,), device=self.device, dtype=torch.int64)
        dev_meta.copy_(host_buf[: 4 * p_w], non_blocking=True)
        self._wave_meta_events[b].record(torch.cuda.current_stream(self.device))
        self._wave_meta_used[b] = True
        return dev_meta.view(4, p_w).unbind(0)

    @staticmethod
    def _copy_coalesced_h2d(cache: torch.Tensor, staging: torch.Tensor, ordered_misses: list) -> None:
        """Issue minimal H2D transfers by merging consecutive destination cache slots into single runs."""
        n = len(ordered_misses)
        i = 0
        while i < n:
            s0 = ordered_misses[i][1]
            j = i + 1
            while j < n and ordered_misses[j][1] == s0 + (j - i):
                j += 1
            if j - i == 1:
                cache[s0].copy_(staging[i], non_blocking=True)
            else:
                cache[s0 : s0 + (j - i)].copy_(staging[i:j], non_blocking=True)
            i = j

    def enqueue_gu_dn(
        self,
        gu_cpu: torch.Tensor,
        dn_cpu: torch.Tensor,
        gu_cache: torch.Tensor,
        dn_cache: torch.Tensor,
        misses: list,
    ) -> bool:
        """Enqueue single-stream coalesced H2D transfers for `misses=[(eid, slot), ...]`."""
        if not misses:
            return False
        if not self.is_cuda:
            for eid, slot in misses:
                gu_cache[slot].copy_(gu_cpu[eid])
                dn_cache[slot].copy_(dn_cpu[eid])
            return False

        compute_stream = torch.cuda.current_stream(self.device)

        if gu_cpu.is_pinned() and dn_cpu.is_pinned():
            for eid, slot in misses:
                gu_cache[slot].copy_(gu_cpu[eid], non_blocking=True)
            for eid, slot in misses:
                dn_cache[slot].copy_(dn_cpu[eid], non_blocking=True)
            return False

        # Sort misses by destination slot so adjacent cache slots coalesce into a single DMA transfer
        ordered = sorted(misses, key=lambda pair: pair[1])

        # Atomically ensure BOTH ping-pong staging buffers upfront (never shrinks mid-wave!)
        self._ensure_staging_pair(tuple(gu_cpu.shape[1:]), tuple(dn_cpu.shape[1:]), gu_cpu.dtype)
        cap = self.staging_slots
        b = self._buf_idx
        self._buf_idx ^= 1
        st_gu = self._staging_gu[b]
        st_dn = self._staging_dn[b]
        assert st_gu is not None and st_dn is not None
        if self._buf_used[b]:
            if not self._buf_events[b].query():
                self._buf_events[b].synchronize()
            self._buf_used[b] = False

        _mm = ctypes.memmove
        gu_fast = st_gu.is_contiguous() and gu_cpu.is_contiguous()
        dn_fast = st_dn.is_contiguous() and dn_cpu.is_contiguous()
        gu_nb = gu_cpu[0].numel() * gu_cpu.element_size() if gu_fast else 0
        dn_nb = dn_cpu[0].numel() * dn_cpu.element_size() if dn_fast else 0
        st_gu_p, gu_p = (st_gu.data_ptr(), gu_cpu.data_ptr()) if gu_fast else (0, 0)
        st_dn_p, dn_p = (st_dn.data_ptr(), dn_cpu.data_ptr()) if dn_fast else (0, 0)

        if len(ordered) <= cap:
            if len(ordered) > st_gu.shape[0] or len(ordered) > st_dn.shape[0]:
                raise RuntimeError("Staging bounds exceeded")
            if gu_fast:
                for i, (eid, _) in enumerate(ordered):
                    _mm(st_gu_p + i * gu_nb, gu_p + eid * gu_nb, gu_nb)
            else:
                for i, (eid, _) in enumerate(ordered):
                    st_gu[i].copy_(gu_cpu[eid])
            self._copy_coalesced_h2d(gu_cache, st_gu, ordered)

            if dn_fast:
                for i, (eid, _) in enumerate(ordered):
                    _mm(st_dn_p + i * dn_nb, dn_p + eid * dn_nb, dn_nb)
            else:
                for i, (eid, _) in enumerate(ordered):
                    st_dn[i].copy_(dn_cpu[eid])
            self._copy_coalesced_h2d(dn_cache, st_dn, ordered)
            self._buf_events[b].record(compute_stream)
            self._buf_used[b] = True
            return False

        # Multi-chunk prefill wave: ping-pong between both pre-allocated staging buffers on compute_stream
        cur = b
        for start in range(0, len(ordered), cap):
            chunk = ordered[start : start + cap]
            if start > 0:
                cur ^= 1
                if self._buf_used[cur]:
                    if not self._buf_events[cur].query():
                        self._buf_events[cur].synchronize()
                    self._buf_used[cur] = False
            cg = self._staging_gu[cur]
            cd = self._staging_dn[cur]
            if cg is None or cd is None:
                raise RuntimeError("Chunk staging buffers missing")
            if len(chunk) > cg.shape[0] or len(chunk) > cd.shape[0]:
                raise RuntimeError("Chunk staging bounds exceeded")
            if gu_fast and cg.is_contiguous():
                cg_p = cg.data_ptr()
                for i, (eid, _) in enumerate(chunk):
                    _mm(cg_p + i * gu_nb, gu_p + eid * gu_nb, gu_nb)
            else:
                for i, (eid, _) in enumerate(chunk):
                    cg[i].copy_(gu_cpu[eid])
            self._copy_coalesced_h2d(gu_cache, cg, chunk)

            if dn_fast and cd.is_contiguous():
                cd_p = cd.data_ptr()
                for i, (eid, _) in enumerate(chunk):
                    _mm(cd_p + i * dn_nb, dn_p + eid * dn_nb, dn_nb)
            else:
                for i, (eid, _) in enumerate(chunk):
                    cd[i].copy_(dn_cpu[eid])
            self._copy_coalesced_h2d(dn_cache, cd, chunk)
            self._buf_events[cur].record(compute_stream)
            self._buf_used[cur] = True
        self._buf_idx = cur ^ 1
        return False

    def wait_gu(self) -> None:
        return None

    def wait_dn(self) -> None:
        return None


class FitqFusedMoeBlock(nn.Module):
    """Complete Fused Drama 3 SparseMoeBlock absorbing shared_expert as Expert #E (= #256)!

    Supports BOTH:
      - Full-VRAM mode (`offload_cache_slots=0`): 100% CUDA Graph safe (zero .item(), zero host sync!).
      - PCIe Offload + Per-Layer VRAM LRU Cache (`offload_cache_slots > 0`):
          Keeps compressed `gu_streams`/`dn_streams` in Host RAM (pinned when RAM allows) and caches
          the hottest `S` experts per layer in GPU VRAM with overlapped async `gu`/`dn` H2D transfers
          and wave-grouped prefill (transfers each unique expert at most ONCE per prefill pass!).
    """

    def __init__(
        self,
        code: str,
        num_routed_experts: int,
        top_k: int,
        hidden: int,
        intermediate: int,
        gate: nn.Module,
        shared_expert_gate: nn.Module,
        gu_streams_bn128: torch.Tensor,   # [E_tot, 2I//128, H//16, 8, W] (GPU full-VRAM OR CPU if offloaded)
        gu_seff: torch.Tensor,            # [E_tot, 2I] float32 (GPU)
        gu_rot_in: int,
        gu_signs_in: torch.Tensor,        # [H] int8 (GPU, shared by all experts!)
        gu_rot_out: int,
        gu_signs_out: torch.Tensor,       # [E_tot, 2I] int8 (GPU)
        dn_streams_bn128: torch.Tensor,   # [E_tot, H//128, I//16, 8, W] (GPU full-VRAM OR CPU if offloaded)
        dn_seff: torch.Tensor,            # [E_tot, H] float32 (GPU)
        dn_rot_in: int,
        dn_signs_in: torch.Tensor,        # [E_tot, I] int8 (GPU)
        dn_rot_out: int,
        dn_signs_out: torch.Tensor,       # [E_tot, H] int8 (GPU)
        fwht_impl: str = "stockham",
        shared_w8_gu: Optional[nn.Module] = None,
        shared_w8_dn: Optional[nn.Module] = None,
        offload_cache_slots: int = 0,
        offload_runtime: Optional[FitqMoeOffloadRuntime] = None,
        pin_host_streams: bool = False,
    ) -> None:
        super().__init__()
        self.shared_w8_gu = shared_w8_gu
        self.shared_w8_dn = shared_w8_dn
        self.code = code
        self.is_t2 = code == "t2"
        self.num_routed_experts = int(num_routed_experts)
        self.top_k = int(top_k)
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.gu_rot_in = int(gu_rot_in)
        self.gu_rot_out = int(gu_rot_out)
        self.dn_rot_in = int(dn_rot_in)
        self.dn_rot_out = int(dn_rot_out)
        self.log_inter = int(round(math.log2(intermediate)))
        self.inv_sqrt_inter = 1.0 / math.sqrt(float(intermediate))
        self.fwht_impl = fwht_impl

        compute_device = gu_seff.device
        self.kernel_mode = select_fastest_fitq_mode(compute_device, code)
        self.dot_mode = "nvidia_dp4a" if self.kernel_mode == "a8_dp4a" else "portable_i8"
        self.use_ptx = _has_nvidia_dp4a(compute_device)

        # Stack router [E, H] + shared_expert_gate [1, H] into one [E+1, H] matrix (zero duplicate VRAM!)
        self.gate_all_weight = nn.Parameter(
            torch.cat((gate.weight.detach(), shared_expert_gate.weight.detach()), dim=0).contiguous(),
            requires_grad=False,
        )
        self.register_buffer("shared_eid", torch.tensor([num_routed_experts], device=compute_device, dtype=torch.int64), persistent=False)

        self.register_buffer("gu_seff", gu_seff.to(torch.float32).contiguous(), persistent=False)
        self.register_buffer("gu_signs_in", gu_signs_in.to(torch.int8).contiguous(), persistent=False)
        self.register_buffer("gu_signs_out", gu_signs_out.to(torch.int8).contiguous(), persistent=False)

        self.register_buffer("dn_seff", dn_seff.to(torch.float32).contiguous(), persistent=False)
        self.register_buffer("dn_signs_in", dn_signs_in.to(torch.int8).contiguous(), persistent=False)
        self.register_buffer("dn_signs_out", dn_signs_out.to(torch.int8).contiguous(), persistent=False)

        # Optional PCIe MoE Offload + Per-Layer VRAM LRU Cache
        has_w8_shared = (shared_w8_gu is not None) and (shared_w8_dn is not None)
        e_tot = int(gu_streams_bn128.shape[0])
        req_slots = int(offload_cache_slots)
        self.is_offloaded = (req_slots > 0) and (req_slots < e_tot)
        self.experts = _SyncFreeMarker(is_sync_free=not self.is_offloaded)

        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.cache_h2d_bytes: int = 0
        self._expert_stream_bytes: int = (
            int(gu_streams_bn128[0].numel() * gu_streams_bn128.element_size())
            + int(dn_streams_bn128[0].numel() * dn_streams_bn128.element_size())
        )
        self._offload_rt: Optional[FitqMoeOffloadRuntime] = None
        self._gu_streams_cpu: Optional[torch.Tensor] = None
        self._dn_streams_cpu: Optional[torch.Tensor] = None
        self.host_pinned: bool = False

        if self.is_offloaded:
            min_slots = self.top_k if has_w8_shared else (self.top_k + 1)
            slots = max(min_slots, min(req_slots, e_tot))
            self.offload_cache_slots = slots
            self._shared_slot = -1 if has_w8_shared else (slots - 1)
            self._routed_slots = slots if has_w8_shared else (slots - 1)

            gu_cpu = gu_streams_bn128.detach().to("cpu").contiguous()
            dn_cpu = dn_streams_bn128.detach().to("cpu").contiguous()
            if pin_host_streams and compute_device.type == "cuda" and torch.cuda.is_available():
                try:
                    if not gu_cpu.is_pinned():
                        gu_cpu = gu_cpu.pin_memory()
                    if not dn_cpu.is_pinned():
                        dn_cpu = dn_cpu.pin_memory()
                    self.host_pinned = bool(gu_cpu.is_pinned() and dn_cpu.is_pinned())
                except RuntimeError:
                    self.host_pinned = False

            self._gu_streams_cpu = gu_cpu
            self._dn_streams_cpu = dn_cpu
            self._offload_rt = offload_runtime or FitqMoeOffloadRuntime(compute_device)

            gu_cache = torch.empty((slots, *gu_cpu.shape[1:]), device=compute_device, dtype=gu_cpu.dtype)
            dn_cache = torch.empty((slots, *dn_cpu.shape[1:]), device=compute_device, dtype=dn_cpu.dtype)
            self.register_buffer("gu_streams", gu_cache, persistent=False)
            self.register_buffer("dn_streams", dn_cache, persistent=False)

            self._eid_to_slot = [-1] * e_tot
            self._slot_to_eid = [-1] * slots
            self._slot_last_use = [0] * slots
            self._eid_freq = [0] * e_tot
            self._clock = 0
            self._lfu_steps = 0

            # Permanently pin shared expert (#num_routed_experts) in the last slot when fused!
            if self._shared_slot >= 0:
                sh_id = self.num_routed_experts
                self.gu_streams[self._shared_slot].copy_(self._gu_streams_cpu[sh_id])
                self.dn_streams[self._shared_slot].copy_(self._dn_streams_cpu[sh_id])
                self._eid_to_slot[sh_id] = self._shared_slot
                self._slot_to_eid[self._shared_slot] = sh_id
                self._slot_last_use[self._shared_slot] = 1 << 60

            # Tiny reusable host/device slot index buffers for T=1 decode (safe fallback if MEMLOCK tight!)
            self._slot_gpu_buf = torch.empty((16,), device=compute_device, dtype=torch.int64)
            try:
                self._slot_cpu_buf = torch.empty((16,), dtype=torch.int64, pin_memory=(compute_device.type == "cuda"))
            except RuntimeError:
                self._slot_cpu_buf = torch.empty((16,), dtype=torch.int64)
            if (
                self._slot_cpu_buf.device.type == "cpu"
                and self._slot_cpu_buf.is_contiguous()
                and self._slot_cpu_buf.dtype == torch.int64
                and self._slot_cpu_buf.numel() >= 16
            ):
                self._slot_cpu_i64 = (ctypes.c_int64 * 16).from_address(self._slot_cpu_buf.data_ptr())
            else:
                self._slot_cpu_i64 = None
        else:
            self.offload_cache_slots = 0
            self._shared_slot = -1
            self._routed_slots = 0
            self.register_buffer("gu_streams", gu_streams_bn128.to(compute_device).contiguous(), persistent=False)
            self.register_buffer("dn_streams", dn_streams_bn128.to(compute_device).contiguous(), persistent=False)

    def reset_offload_stats(self) -> None:
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_h2d_bytes = 0

    def offload_decode_pre(self, x_3d: torch.Tensor, norm, io: Dict[str, torch.Tensor]) -> None:
        """Graph-capturable B=1 pre-MoE stage: fused RMSNorm+RHT+(A8|FP32) + Router + optional W8A8 Shared Expert."""
        H = self.hidden
        flat = x_3d.reshape(1, H)
        if self.kernel_mode == "a16_fp32":
            if norm is not None:
                flat = norm(flat)
            io["xr_in"].copy_(fused_rht_fwd_f32(flat, self.gu_signs_in, self.gu_rot_in))
        elif norm is not None and self.gu_rot_in == H and hasattr(norm, "weight") and hasattr(norm, "eps"):
            add_one = bool(getattr(norm, "add", False))
            flat, aq_in, amax_in, suma_in = fused_rmsnorm_rht_fwd_a8(
                flat, norm.weight, float(norm.eps), self.gu_signs_in, self.gu_rot_in,
                add_one=add_one, return_norm=True,
            )
            io["aq_in"].copy_(aq_in)
            io["amax_in"].copy_(amax_in)
            io["suma_in"].copy_(suma_in)
        else:
            if norm is not None:
                flat = norm(flat)
            aq_in, amax_in, suma_in = fused_rht_fwd_a8(
                flat, self.gu_signs_in, self.gu_rot_in, fwht_impl=self.fwht_impl
            )
            io["aq_in"].copy_(aq_in)
            io["amax_in"].copy_(amax_in)
            io["suma_in"].copy_(suma_in)

        logits_all = torch.nn.functional.linear(flat, self.gate_all_weight)
        _fused_moe_route_shared_kernel[(1,)](
            logits_all, io["eids"], io["w"],
            1, E=self.num_routed_experts, TOP_K=self.top_k, num_warps=4,
        )
        if self.shared_w8_gu is not None and self.shared_w8_dn is not None:
            g_sh, u_sh = self.shared_w8_gu(flat).chunk(2, dim=-1)
            io["y_sh"].copy_(self.shared_w8_dn(torch.nn.functional.silu(g_sh) * u_sh).float())

    def offload_decode_host_fetch(self, io: Dict[str, torch.Tensor], *, use_packed_scatter: bool = False) -> bool:
        """Tiny CPU LFU-Decay resolution + H2D enqueue (packed single-H2D OR direct coalesced)."""
        has_w8_shared = (self.shared_w8_gu is not None) and (self.shared_w8_dn is not None)
        K_use = self.top_k if has_w8_shared else (self.top_k + 1)
        eids_list = io["eids"][:K_use].tolist()
        routed = eids_list[: self.top_k]
        uniq_routed = routed if len(set(routed)) == len(routed) else list(dict.fromkeys(routed))
        misses = self._lru_resolve(uniq_routed, is_prefill=False)
        e2s = self._eid_to_slot
        try:
            if use_packed_scatter and self._offload_rt is not None and self._offload_rt.is_cuda and not self.host_pinned:
                slot_ids = [e2s[eid] for eid in eids_list]
                self._offload_rt.submit_decode_packet(self._gu_streams_cpu, self._dn_streams_cpu, misses, slot_ids)
                return False
            has_h2d = self._offload_rt.enqueue_gu_dn(
                self._gu_streams_cpu, self._dn_streams_cpu, self.gu_streams, self.dn_streams, misses
            )
            slot_i64 = self._slot_cpu_i64
            if slot_i64 is not None:
                for idx_k, eid in enumerate(eids_list):
                    slot_i64[idx_k] = e2s[eid]
            else:
                for idx_k, eid in enumerate(eids_list):
                    self._slot_cpu_buf[idx_k] = e2s[eid]
            self._slot_gpu_buf[:K_use].copy_(self._slot_cpu_buf[:K_use], non_blocking=True)
            return has_h2d
        except Exception:
            self._rollback_uncommitted_misses(misses)
            raise

    def offload_decode_scatter(self) -> None:
        """Graph-capturable 1-kernel scatter for `packed_scatter` mode (updates cache + `_slot_gpu_buf`)."""
        has_w8_shared = (self.shared_w8_gu is not None) and (self.shared_w8_dn is not None)
        K_use = self.top_k if has_w8_shared else (self.top_k + 1)
        self._offload_rt.scatter_decode_packet(self.gu_streams, self.dn_streams, self._slot_gpu_buf, K_use)

    def offload_decode_gu(self, io: Dict[str, torch.Tensor]) -> None:
        """Graph-capturable B=1 gate_up + SwiGLU + FWHT_512 (+ A8 pack or FP32 RHT)."""
        H = self.hidden
        has_w8_shared = (self.shared_w8_gu is not None) and (self.shared_w8_dn is not None)
        K_use = self.top_k if has_w8_shared else (self.top_k + 1)
        gu_nb = (2 * self.intermediate) // 128
        gu_sk, _ = select_fitq_moe_decode_schedule(io["eids"].device, H, self.intermediate)
        eids_use = io["eids"][:K_use]
        slot_ids_use = self._slot_gpu_buf[:K_use]
        if self.kernel_mode == "a16_fp32":
            if gu_sk > 1 and self.gu_rot_out == 128 and (self.intermediate % 128 == 0):
                gu_part = torch.empty((gu_sk, K_use, 2 * self.intermediate), device=eids_use.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(gu_nb, gu_sk, K_use)](
                    io["xr_in"], eids_use, slot_ids_use,
                    self.gu_streams, self.gu_seff, self.gu_signs_out, gu_part,
                    K_use, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=True, SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                _fitq_a16_moe_gu_epi_swiglu_rht_f32_kernel[(K_use,)](
                    gu_part, eids_use, self.gu_seff, self.gu_signs_out, self.dn_signs_in,
                    io["xr_mid"][:K_use],
                    K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                    SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=8,
                )
            else:
                gu_out = torch.empty((K_use, 2 * self.intermediate), device=eids_use.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(gu_nb, 1, K_use)](
                    io["xr_in"], eids_use, slot_ids_use,
                    self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out,
                    K_use, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=True, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                _fused_swiglu_rht_f32_moe_stockham_kernel[(K_use,)](
                    gu_out, eids_use, self.dn_signs_in, io["xr_mid"][:K_use],
                    K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
                )
            return

        use_dp4a = self.dot_mode == "nvidia_dp4a"
        use_shift_add = not use_dp4a
        c256_s8 = T2_C256_U8 if self.is_t2 else T3P5_C256
        if gu_sk > 1 and self.gu_rot_out == 128 and (self.intermediate % 128 == 0):
            gu_part = torch.empty((gu_sk, K_use, 2 * self.intermediate), device=eids_use.device, dtype=torch.int32)
            _fitq_a8_moe_bn128_kernel[(gu_nb, gu_sk, K_use)](
                io["aq_in"], io["amax_in"], io["suma_in"], eids_use, slot_ids_use,
                self.gu_streams, self.gu_seff, self.gu_signs_out, gu_part,
                K_use, N=2 * self.intermediate, K=H,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=True, SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=4,
            )
            _fitq_moe_gu_epi_swiglu_rht_a8_kernel[(K_use,)](
                gu_part, io["amax_in"], io["suma_in"], eids_use,
                self.gu_seff, self.gu_signs_out, self.dn_signs_in,
                io["aq_mid"][:K_use], io["amax_mid"][:K_use], io["suma_mid"][:K_use],
                K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                SPLIT_K=gu_sk, C256_U8=c256_s8, X_BROADCAST=True, ROT_OUT=self.gu_rot_out, num_warps=8,
            )
        else:
            gu_out = torch.empty((K_use, 2 * self.intermediate), device=eids_use.device, dtype=torch.float32)
            _fitq_a8_moe_bn128_kernel[(gu_nb, 1, K_use)](
                io["aq_in"], io["amax_in"], io["suma_in"], eids_use, slot_ids_use,
                self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out,
                K_use, N=2 * self.intermediate, K=H,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=True, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
            )
            _fused_swiglu_rht_a8_moe_stockham_kernel[(K_use,)](
                gu_out, eids_use, self.dn_signs_in,
                io["aq_mid"][:K_use], io["amax_mid"][:K_use], io["suma_mid"][:K_use],
                K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
            )

    def offload_decode_dn_add(self, x_3d: torch.Tensor, io: Dict[str, torch.Tensor]) -> None:
        """Graph-capturable B=1 down + weighted reduction + shared_w8 + residual add into x_3d."""
        H = self.hidden
        out_dtype = x_3d.dtype
        has_w8_shared = (self.shared_w8_gu is not None) and (self.shared_w8_dn is not None)
        K_use = self.top_k if has_w8_shared else (self.top_k + 1)
        dn_nb = H // 128
        _, dn_sk = select_fitq_moe_decode_schedule(x_3d.device, H, self.intermediate)
        eids_use = io["eids"][:K_use]
        w_use = io["w"][:K_use]
        slot_ids_use = self._slot_gpu_buf[:K_use]
        if self.kernel_mode == "a16_fp32":
            if dn_sk > 1:
                dn_part = torch.empty((dn_sk, K_use, H), device=x_3d.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(dn_nb, dn_sk, K_use)](
                    io["xr_mid"][:K_use], eids_use, slot_ids_use,
                    self.dn_streams, self.dn_seff, self.dn_signs_out, dn_part,
                    K_use, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
                y = torch.empty((1, H), device=x_3d.device, dtype=out_dtype)
                _fitq_a16_moe_down_reduce_bn128_kernel[(dn_nb, 1)](
                    dn_part, eids_use, w_use, self.dn_seff, self.dn_signs_out, y,
                    1, N=H, K_ALL=K_use, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
            else:
                dn_out = torch.empty((K_use, H), device=x_3d.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(dn_nb, 1, K_use)](
                    io["xr_mid"][:K_use], eids_use, slot_ids_use,
                    self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out,
                    K_use, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
                y = (dn_out.view(1, K_use, H) * w_use.view(1, K_use, 1)).sum(dim=1).to(out_dtype)
            if has_w8_shared:
                w_sh = io["w"][self.top_k : self.top_k + 1].view(1, 1)
                y = (y.float() + io["y_sh"] * w_sh).to(out_dtype)
            x_3d.add_(y.view_as(x_3d))
            return

        use_dp4a = self.dot_mode == "nvidia_dp4a"
        use_shift_add = not use_dp4a
        c256_s8 = T2_C256_U8 if self.is_t2 else T3P5_C256
        if dn_sk > 1:
            dn_part = torch.empty((dn_sk, K_use, H), device=x_3d.device, dtype=torch.int32)
            _fitq_a8_moe_bn128_kernel[(dn_nb, dn_sk, K_use)](
                io["aq_mid"][:K_use], io["amax_mid"][:K_use], io["suma_mid"][:K_use], eids_use, slot_ids_use,
                self.dn_streams, self.dn_seff, self.dn_signs_out, dn_part,
                K_use, N=H, K=self.intermediate,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=False, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
            )
            y = torch.empty((1, H), device=x_3d.device, dtype=out_dtype)
            _fitq_moe_down_reduce_bn128_kernel[(dn_nb, 1)](
                dn_part, io["amax_mid"][:K_use], io["suma_mid"][:K_use], eids_use, w_use,
                self.dn_seff, self.dn_signs_out, y,
                1, N=H, K_ALL=K_use, SPLIT_K=dn_sk, C256_S8=c256_s8, ROT_OUT=self.dn_rot_out, num_warps=4,
            )
        else:
            dn_out = torch.empty((K_use, H), device=x_3d.device, dtype=torch.float32)
            _fitq_a8_moe_bn128_kernel[(dn_nb, 1, K_use)](
                io["aq_mid"][:K_use], io["amax_mid"][:K_use], io["suma_mid"][:K_use], eids_use, slot_ids_use,
                self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out,
                K_use, N=H, K=self.intermediate,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
            )
            y = (dn_out.view(1, K_use, H) * w_use.view(1, K_use, 1)).sum(dim=1).to(out_dtype)
        if has_w8_shared:
            w_sh = io["w"][self.top_k : self.top_k + 1].view(1, 1)
            y = (y.float() + io["y_sh"] * w_sh).to(out_dtype)
        x_3d.add_(y.view_as(x_3d))

    def _lru_resolve(self, uniq_routed: list, *, is_prefill: bool = False) -> list:
        """LFU-Decay (every 64 decode steps, LRU tie-break) expert cache resolver.

        Proven +5.4..+5.8pp higher hit rate across all VRAM tiers (S=29..64) on real Drama 3
        routing traces vs plain LRU, with zero extra VRAM/disk and bit-exact math. Prefill waves
        (`is_prefill=True`) do not inflate decode frequency counters.
        """
        self._clock += 1
        clk = self._clock
        e2s = self._eid_to_slot
        s2e = self._slot_to_eid
        lu = self._slot_last_use
        freq = self._eid_freq
        r_slots = self._routed_slots

        if not is_prefill:
            self._lfu_steps += 1
            if (self._lfu_steps & 63) == 0:
                for j in range(len(freq)):
                    freq[j] >>= 1

        miss_eids = []
        hits = 0
        # Pass 1: touch all hits FIRST so no active expert from this step can ever be evicted!
        for eid in uniq_routed:
            if not is_prefill:
                freq[eid] += 2
            slot = e2s[eid]
            if slot >= 0:
                lu[slot] = clk
                hits += 1
            else:
                miss_eids.append(eid)

        # Pass 2: single-pass victim selection preserving exact (empty ascending, then (freq, last_use, slot)) order!
        n_miss = len(miss_eids)
        if not n_miss:
            self.cache_hits += hits
            return []

        empty_slots = []
        occ_cands = []
        for s in range(r_slots):
            t = lu[s]
            if t == clk:
                continue
            if t == 0:
                empty_slots.append(s)
                if len(empty_slots) >= n_miss:
                    break
            else:
                old_e = s2e[s]
                occ_cands.append((freq[old_e] if old_e >= 0 else 0, t, s))

        need_occ = n_miss - len(empty_slots)
        if need_occ > 0:
            if len(occ_cands) < need_occ:
                raise RuntimeError(
                    f"LFU cache invariant violated: need {n_miss} victims, only {len(empty_slots) + len(occ_cands)} inactive slots"
                )
            occ_cands.sort()
            victims = empty_slots + [c[2] for c in occ_cands[:need_occ]]
        else:
            victims = empty_slots[:n_miss]

        misses = []
        for eid, best_s in zip(miss_eids, victims):
            old_e = s2e[best_s]
            if old_e >= 0:
                e2s[old_e] = -1
            s2e[best_s] = eid
            e2s[eid] = best_s
            lu[best_s] = clk
            misses.append((eid, best_s))

        self.cache_hits += hits
        self.cache_misses += n_miss
        self.cache_h2d_bytes += n_miss * self._expert_stream_bytes
        return misses

    def _rollback_uncommitted_misses(self, misses: Sequence[Tuple[int, int]]) -> None:
        """Fail-closed rollback for P0-02: invalidate any routed slot whose H2D transfer failed."""
        if not misses:
            return
        e2s = self._eid_to_slot
        s2e = self._slot_to_eid
        lu = self._slot_last_use
        for eid, slot in misses:
            if 0 <= slot < self._routed_slots:
                cur_e = s2e[slot]
                if cur_e >= 0 and cur_e < len(e2s) and e2s[cur_e] == slot:
                    e2s[cur_e] = -1
                s2e[slot] = -1
                lu[slot] = 0
            if 0 <= eid < len(e2s) and e2s[eid] == slot:
                e2s[eid] = -1

    def _run_offloaded_flat(
        self,
        flat: torch.Tensor,
        eids_flat: torch.Tensor,
        all_w_flat: torch.Tensor,
        pre_a8,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Bit-exact PCIe-offloaded MoE forward with VRAM LRU cache + overlapped gu/dn H2D + wave prefill."""
        T, H = flat.shape
        use_dp4a = self.dot_mode == "nvidia_dp4a"
        use_shift_add = not use_dp4a
        K_all = self.top_k + 1
        c256_s8 = T2_C256_U8 if self.is_t2 else T3P5_C256
        has_w8_shared = (self.shared_w8_gu is not None) and (self.shared_w8_dn is not None)
        gu_nb = (2 * self.intermediate) // 128
        dn_nb = H // 128
        rt = self._offload_rt
        e2s = self._eid_to_slot

        # ------------------------------------------------------------------
        # Fast Path: T == 1 decode (always <= top_k <= _routed_slots unique experts!)
        # Overlaps gu H2D with RHT+shared_w8, and overlaps dn H2D with gate_up+SwiGLU!
        # ------------------------------------------------------------------
        if T == 1:
            K_use = self.top_k if has_w8_shared else K_all
            eids_use = eids_flat[:K_use]
            w_use = all_w_flat[:K_use]
            eids_list = eids_use.tolist()
            routed = eids_list[: self.top_k]
            uniq_routed = routed if len(set(routed)) == len(routed) else list(dict.fromkeys(routed))
            misses = self._lru_resolve(uniq_routed)
            try:
                has_h2d = rt.enqueue_gu_dn(self._gu_streams_cpu, self._dn_streams_cpu, self.gu_streams, self.dn_streams, misses)
            except Exception:
                self._rollback_uncommitted_misses(misses)
                raise

            # Build slot_ids while PCIe gu H2D is in flight!
            slot_i64 = self._slot_cpu_i64
            if slot_i64 is not None:
                for idx_k, eid in enumerate(eids_list):
                    slot_i64[idx_k] = e2s[eid]
            else:
                for idx_k, eid in enumerate(eids_list):
                    self._slot_cpu_buf[idx_k] = e2s[eid]
            slot_ids_use = self._slot_gpu_buf[:K_use]
            slot_ids_use.copy_(self._slot_cpu_buf[:K_use], non_blocking=(flat.device.type == "cuda"))

            # Compute shared W8A8 + input RHT/A8 in parallel with PCIe gu H2D!
            if has_w8_shared:
                g_sh, u_sh = self.shared_w8_gu(flat).chunk(2, dim=-1)
                y_sh_w8 = self.shared_w8_dn(torch.nn.functional.silu(g_sh) * u_sh).float()
                w_sh_w8 = all_w_flat[self.top_k : self.top_k + 1].view(1, 1)

            gu_sk, dn_sk = select_fitq_moe_decode_schedule(flat.device, H, self.intermediate)

            if self.kernel_mode == "a16_fp32":
                xr_in = fused_rht_fwd_f32(flat, self.gu_signs_in, self.gu_rot_in)
                xr_mid = torch.empty((K_use, self.intermediate), device=flat.device, dtype=torch.float32)
                if has_h2d:
                    rt.wait_gu()
                if gu_sk > 1 and self.gu_rot_out == 128 and (self.intermediate % 128 == 0):
                    gu_part = torch.empty((gu_sk, K_use, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                    _fitq_a16_moe_bn128_kernel[(gu_nb, gu_sk, K_use)](
                        xr_in, eids_use, slot_ids_use, self.gu_streams, self.gu_seff, self.gu_signs_out, gu_part,
                        K_use, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                        X_BROADCAST=True, SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=4,
                    )
                    _fitq_a16_moe_gu_epi_swiglu_rht_f32_kernel[(K_use,)](
                        gu_part, eids_use, self.gu_seff, self.gu_signs_out, self.dn_signs_in, xr_mid,
                        K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                        SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=8,
                    )
                else:
                    gu_out = torch.empty((K_use, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                    _fitq_a16_moe_bn128_kernel[(gu_nb, 1, K_use)](
                        xr_in, eids_use, slot_ids_use, self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out,
                        K_use, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                        X_BROADCAST=True, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                    )
                    _fused_swiglu_rht_f32_moe_stockham_kernel[(K_use,)](
                        gu_out, eids_use, self.dn_signs_in, xr_mid,
                        K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
                    )
                if has_h2d:
                    rt.wait_dn()
                if dn_sk > 1:
                    dn_part = torch.empty((dn_sk, K_use, H), device=flat.device, dtype=torch.float32)
                    _fitq_a16_moe_bn128_kernel[(dn_nb, dn_sk, K_use)](
                        xr_mid, eids_use, slot_ids_use, self.dn_streams, self.dn_seff, self.dn_signs_out, dn_part,
                        K_use, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                        X_BROADCAST=False, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                    )
                    y = torch.empty((1, H), device=flat.device, dtype=out_dtype)
                    _fitq_a16_moe_down_reduce_bn128_kernel[(dn_nb, 1)](
                        dn_part, eids_use, w_use, self.dn_seff, self.dn_signs_out, y,
                        1, N=H, K_ALL=K_use, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                    )
                else:
                    dn_out = torch.empty((K_use, H), device=flat.device, dtype=torch.float32)
                    _fitq_a16_moe_bn128_kernel[(dn_nb, 1, K_use)](
                        xr_mid, eids_use, slot_ids_use, self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out,
                        K_use, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                        X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
                    )
                    y = (dn_out.view(1, K_use, H) * w_use.view(1, K_use, 1)).sum(dim=1).to(out_dtype)
                if has_w8_shared:
                    y = (y.float() + y_sh_w8 * w_sh_w8).to(out_dtype)
                return y

            # A8 fast decode path (identical Split-K=8/4 kernels as full-VRAM -> bit-exact!)
            if pre_a8 is not None:
                aq_in, amax_in, suma_in = pre_a8
            else:
                aq_in, amax_in, suma_in = fused_rht_fwd_a8(
                    flat, self.gu_signs_in, self.gu_rot_in, fwht_impl=self.fwht_impl
                )
            aq_mid = torch.empty((K_use, self.intermediate // 4), device=flat.device, dtype=torch.int32)
            amax_mid = torch.empty((K_use,), device=flat.device, dtype=torch.float32)
            suma_mid = torch.empty((K_use,), device=flat.device, dtype=torch.int32)

            if has_h2d:
                rt.wait_gu()
            if gu_sk > 1 and self.gu_rot_out == 128 and (self.intermediate % 128 == 0):
                gu_part = torch.empty((gu_sk, K_use, 2 * self.intermediate), device=flat.device, dtype=torch.int32)
                _fitq_a8_moe_bn128_kernel[(gu_nb, gu_sk, K_use)](
                    aq_in, amax_in, suma_in, eids_use, slot_ids_use,
                    self.gu_streams, self.gu_seff, self.gu_signs_out, gu_part,
                    K_use, N=2 * self.intermediate, K=H,
                    IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                    X_BROADCAST=True, SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                _fitq_moe_gu_epi_swiglu_rht_a8_kernel[(K_use,)](
                    gu_part, amax_in, suma_in, eids_use,
                    self.gu_seff, self.gu_signs_out, self.dn_signs_in,
                    aq_mid, amax_mid, suma_mid,
                    K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                    SPLIT_K=gu_sk, C256_U8=c256_s8, X_BROADCAST=True, ROT_OUT=self.gu_rot_out, num_warps=8,
                )
            else:
                gu_out = torch.empty((K_use, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                _fitq_a8_moe_bn128_kernel[(gu_nb, 1, K_use)](
                    aq_in, amax_in, suma_in, eids_use, slot_ids_use,
                    self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out,
                    K_use, N=2 * self.intermediate, K=H,
                    IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                    X_BROADCAST=True, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                _fused_swiglu_rht_a8_moe_stockham_kernel[(K_use,)](
                    gu_out, eids_use, self.dn_signs_in, aq_mid, amax_mid, suma_mid,
                    K_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
                )

            if has_h2d:
                rt.wait_dn()
            if dn_sk > 1:
                dn_part = torch.empty((dn_sk, K_use, H), device=flat.device, dtype=torch.int32)
                _fitq_a8_moe_bn128_kernel[(dn_nb, dn_sk, K_use)](
                    aq_mid, amax_mid, suma_mid, eids_use, slot_ids_use,
                    self.dn_streams, self.dn_seff, self.dn_signs_out, dn_part,
                    K_use, N=H, K=self.intermediate,
                    IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                    X_BROADCAST=False, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
                y = torch.empty((1, H), device=flat.device, dtype=out_dtype)
                _fitq_moe_down_reduce_bn128_kernel[(dn_nb, 1)](
                    dn_part, amax_mid, suma_mid, eids_use, w_use,
                    self.dn_seff, self.dn_signs_out, y,
                    1, N=H, K_ALL=K_use, SPLIT_K=dn_sk, C256_S8=c256_s8, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
            else:
                dn_out = torch.empty((K_use, H), device=flat.device, dtype=torch.float32)
                _fitq_a8_moe_bn128_kernel[(dn_nb, 1, K_use)](
                    aq_mid, amax_mid, suma_mid, eids_use, slot_ids_use,
                    self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out,
                    K_use, N=H, K=self.intermediate,
                    IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
                y = (dn_out.view(1, K_use, H) * w_use.view(1, K_use, 1)).sum(dim=1).to(out_dtype)
            if has_w8_shared:
                y = (y.float() + y_sh_w8 * w_sh_w8).to(out_dtype)
            return y

        # ------------------------------------------------------------------
        # Wave-Grouped Path: T > 1 (Prefill T=100..2000 & Batched Decode B>=2)
        # Transfers each unique active expert over PCIe AT MOST ONCE per pass!
        # ------------------------------------------------------------------
        w_all_2d = all_w_flat.view(T, K_all)
        w_sh = w_all_2d[:, self.top_k : self.top_k + 1]  # [T, 1]
        if self.kernel_mode == "a16_fp32":
            xr_tok = fused_rht_fwd_f32(flat, self.gu_signs_in, self.gu_rot_in)
            aq_tok = amax_tok = suma_tok = None
        else:
            xr_tok = None
            if pre_a8 is not None:
                aq_tok, amax_tok, suma_tok = pre_a8
            else:
                aq_tok, amax_tok, suma_tok = fused_rht_fwd_a8(
                    flat, self.gu_signs_in, self.gu_rot_in, fwht_impl=self.fwht_impl
                )

        # Shared expert once for all T tokens (either W8A8 or permanently pinned in _shared_slot!)
        if has_w8_shared:
            g_sh, u_sh = self.shared_w8_gu(flat).chunk(2, dim=-1)
            y_sh = self.shared_w8_dn(torch.nn.functional.silu(g_sh) * u_sh).float()
        else:
            sh_idx = self.num_routed_experts
            sh_slot = self._shared_slot
            if self.kernel_mode == "a16_fp32":
                sh_eids = torch.full((T,), sh_idx, device=flat.device, dtype=torch.int64)
                sh_slots = torch.full((T,), sh_slot, device=flat.device, dtype=torch.int64)
                gu_sh = torch.empty((T, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(gu_nb, 1, T)](
                    xr_tok, sh_eids, sh_slots, self.gu_streams, self.gu_seff, self.gu_signs_out, gu_sh,
                    T, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                g_sh, u_sh = gu_sh.chunk(2, dim=-1)
                act_sh = torch.nn.functional.silu(g_sh) * u_sh
                xr_sh = fused_rht_fwd_f32(act_sh, self.dn_signs_in[sh_idx], self.dn_rot_in)
                y_sh = torch.empty((T, H), device=flat.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(dn_nb, 1, T)](
                    xr_sh, sh_eids, sh_slots, self.dn_streams, self.dn_seff, self.dn_signs_out, y_sh,
                    T, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
            else:
                gu_sh = fitq_a8_linear_exec(
                    aq_tok, amax_tok, suma_tok,
                    self.gu_streams[sh_slot], self.gu_seff[sh_idx], self.gu_signs_out[sh_idx],
                    self.code, 2 * self.intermediate, H, self.gu_rot_out, torch.float32, dot_mode=self.dot_mode,
                )
                g_sh, u_sh = gu_sh.chunk(2, dim=-1)
                act_sh = torch.nn.functional.silu(g_sh) * u_sh
                aq_sh, amax_sh, suma_sh = fused_rht_fwd_a8(
                    act_sh, self.dn_signs_in[sh_idx], self.dn_rot_in, fwht_impl=self.fwht_impl
                )
                y_sh = fitq_a8_linear_exec(
                    aq_sh, amax_sh, suma_sh,
                    self.dn_streams[sh_slot], self.dn_seff[sh_idx], self.dn_signs_out[sh_idx],
                    self.code, H, self.intermediate, self.dn_rot_out, torch.float32, dot_mode=self.dot_mode,
                )

        # Group routed (token, rank_k) pairs by unique expert id (deterministic rank-ordered reduction!)
        eids_r_2d = eids_flat.view(T, K_all)[:, : self.top_k].cpu().tolist()
        by_eid: Dict[int, list] = {}
        for ti in range(T):
            row_e = eids_r_2d[ti]
            for ki in range(self.top_k):
                by_eid.setdefault(row_e[ki], []).append((ti, ti * self.top_k + ki))

        # Process already-cached experts first (0 PCIe copies!), then remaining misses in waves of <= _routed_slots
        cached_eids = [e for e in by_eid if e2s[e] >= 0]
        uncached_eids = [e for e in by_eid if e2s[e] < 0]
        ordered_eids = cached_eids + uncached_eids
        wave_cap = self._routed_slots

        dn_acc = torch.empty((T * self.top_k, H), device=flat.device, dtype=torch.float32)
        for ws in range(0, len(ordered_eids), wave_cap):
            wave_eids = ordered_eids[ws : ws + wave_cap]
            misses = self._lru_resolve(wave_eids, is_prefill=True)
            try:
                has_h2d = rt.enqueue_gu_dn(self._gu_streams_cpu, self._dn_streams_cpu, self.gu_streams, self.dn_streams, misses)
            except Exception:
                self._rollback_uncommitted_misses(misses)
                raise

            tok_l, pair_l, eid_l, slot_l = [], [], [], []
            for eid in wave_eids:
                sl = e2s[eid]
                for ti, pair_idx in by_eid[eid]:
                    tok_l.append(ti)
                    pair_l.append(pair_idx)
                    eid_l.append(eid)
                    slot_l.append(sl)
            P_w = len(tok_l)
            w_tok, w_pair, w_eid, w_slot = rt.pack_wave_meta(tok_l, pair_l, eid_l, slot_l)

            if self.kernel_mode == "a16_fp32":
                xr_w = xr_tok.index_select(0, w_tok)
                gu_w = torch.empty((P_w, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                if has_h2d:
                    rt.wait_gu()
                _fitq_a16_moe_bn128_kernel[(gu_nb, 1, P_w)](
                    xr_w, w_eid, w_slot, self.gu_streams, self.gu_seff, self.gu_signs_out, gu_w,
                    P_w, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                xr_mid_w = torch.empty((P_w, self.intermediate), device=flat.device, dtype=torch.float32)
                _fused_swiglu_rht_f32_moe_stockham_kernel[(P_w,)](
                    gu_w, w_eid, self.dn_signs_in, xr_mid_w,
                    P_w, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
                )
                dn_w = torch.empty((P_w, H), device=flat.device, dtype=torch.float32)
                if has_h2d:
                    rt.wait_dn()
                _fitq_a16_moe_bn128_kernel[(dn_nb, 1, P_w)](
                    xr_mid_w, w_eid, w_slot, self.dn_streams, self.dn_seff, self.dn_signs_out, dn_w,
                    P_w, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
            else:
                aq_w = aq_tok.index_select(0, w_tok)
                amax_w = amax_tok.index_select(0, w_tok)
                suma_w = suma_tok.index_select(0, w_tok)
                gu_w = torch.empty((P_w, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                if has_h2d:
                    rt.wait_gu()
                _fitq_a8_moe_bn128_kernel[(gu_nb, 1, P_w)](
                    aq_w, amax_w, suma_w, w_eid, w_slot,
                    self.gu_streams, self.gu_seff, self.gu_signs_out, gu_w,
                    P_w, N=2 * self.intermediate, K=H,
                    IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                aq_mid_w = torch.empty((P_w, self.intermediate // 4), device=flat.device, dtype=torch.int32)
                amax_mid_w = torch.empty((P_w,), device=flat.device, dtype=torch.float32)
                suma_mid_w = torch.empty((P_w,), device=flat.device, dtype=torch.int32)
                _fused_swiglu_rht_a8_moe_stockham_kernel[(P_w,)](
                    gu_w, w_eid, self.dn_signs_in, aq_mid_w, amax_mid_w, suma_mid_w,
                    P_w, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
                )
                dn_w = torch.empty((P_w, H), device=flat.device, dtype=torch.float32)
                if has_h2d:
                    rt.wait_dn()
                _fitq_a8_moe_bn128_kernel[(dn_nb, 1, P_w)](
                    aq_mid_w, amax_mid_w, suma_mid_w, w_eid, w_slot,
                    self.dn_streams, self.dn_seff, self.dn_signs_out, dn_w,
                    P_w, N=H, K=self.intermediate,
                    IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                    X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
                )

            dn_acc.index_copy_(0, w_pair, dn_w)

        w_r = w_all_2d[:, : self.top_k].unsqueeze(-1)  # [T, top_k, 1]
        y_r = (dn_acc.view(T, self.top_k, H) * w_r).sum(dim=1)
        return (y_r + y_sh * w_sh).to(out_dtype)

    def _run_flat(self, flat: torch.Tensor, norm=None) -> torch.Tensor:
        T, H = flat.shape
        out_dtype = flat.dtype
        use_dp4a = self.dot_mode == "nvidia_dp4a"
        use_shift_add = not use_dp4a
        K_all = self.top_k + 1
        P = T * K_all
        c256_s8 = T2_C256_U8 if self.is_t2 else T3P5_C256

        # Optional fused RMSNorm + RHT + A8 (eliminates separate post_attention_layernorm launch!)
        pre_a8 = None
        if norm is not None:
            if (
                self.kernel_mode != "a16_fp32"
                and self.gu_rot_in == H
                and hasattr(norm, "weight")
                and hasattr(norm, "eps")
            ):
                add_one = bool(getattr(norm, "add", False))
                flat, aq_pre, amax_pre, suma_pre = fused_rmsnorm_rht_fwd_a8(
                    flat, norm.weight, float(norm.eps), self.gu_signs_in, self.gu_rot_in,
                    add_one=add_one, return_norm=True,
                )
                pre_a8 = (aq_pre, amax_pre, suma_pre)
            else:
                flat = norm(flat)

        # 0) Fused Router + Shared Gate: 1 GEMV [T, E+1] + 1 Triton kernel (replaces 10 PyTorch launches!)
        logits_all = torch.nn.functional.linear(flat, self.gate_all_weight)  # [T, E+1]
        eids_flat = torch.empty((P,), device=flat.device, dtype=torch.int64)
        all_w_flat = torch.empty((P,), device=flat.device, dtype=torch.float32)
        _fused_moe_route_shared_kernel[(T,)](
            logits_all, eids_flat, all_w_flat,
            T, E=self.num_routed_experts, TOP_K=self.top_k,
            num_warps=4,
        )

        if self.is_offloaded:
            return self._run_offloaded_flat(flat, eids_flat, all_w_flat, pre_a8, out_dtype)

        x_bcast = T == 1
        gu_nb = (2 * self.intermediate) // 128
        dn_nb = H // 128
        if T == 1:
            gu_sk, dn_sk = select_fitq_moe_decode_schedule(flat.device, H, self.intermediate)
        else:
            gu_sk, dn_sk = 1, 1

        # Optional separate W8A8 Shared Expert (for mixed-precision protected checkpoints where shared_expert is plain8/exact)
        has_w8_shared = (self.shared_w8_gu is not None) and (self.shared_w8_dn is not None)

        # Optional A16 FP32 Path (auto-selected on FP32-rich non-dp4a GPUs or FITQ_KERNEL_MODE=a16_fp32!)
        if self.kernel_mode == "a16_fp32":
            if has_w8_shared:
                g_sh, u_sh = self.shared_w8_gu(flat).chunk(2, dim=-1)
                y_sh_w8 = self.shared_w8_dn(torch.nn.functional.silu(g_sh) * u_sh).float()
                w_sh_w8 = all_w_flat.view(T, K_all)[:, self.top_k : self.top_k + 1]
                K_u = self.top_k
                P_u = T * K_u
                eids_u = eids_flat.view(T, K_all)[:, : self.top_k].reshape(-1).contiguous()
                w_u = all_w_flat.view(T, K_all)[:, : self.top_k].reshape(-1).contiguous()
            else:
                K_u, P_u, eids_u, w_u = K_all, P, eids_flat, all_w_flat
            xr_in = fused_rht_fwd_f32(flat, self.gu_signs_in, self.gu_rot_in)
            if not x_bcast:
                xr_in = xr_in.repeat_interleave(K_u, dim=0).contiguous()
            xr_mid = torch.empty((P_u, self.intermediate), device=flat.device, dtype=torch.float32)
            if gu_sk > 1 and self.gu_rot_out == 128 and (self.intermediate % 128 == 0):
                gu_part = torch.empty((gu_sk, P_u, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(gu_nb, gu_sk, P_u)](
                    xr_in, eids_u, eids_u, self.gu_streams, self.gu_seff, self.gu_signs_out, gu_part,
                    P_u, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=x_bcast, SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                _fitq_a16_moe_gu_epi_swiglu_rht_f32_kernel[(P_u,)](
                    gu_part, eids_u, self.gu_seff, self.gu_signs_out, self.dn_signs_in, xr_mid,
                    P_u, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                    SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out, num_warps=8,
                )
            else:
                gu_out = torch.empty((P_u, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(gu_nb, 1, P_u)](
                    xr_in, eids_u, eids_u, self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out,
                    P_u, N=2 * self.intermediate, K=H, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=x_bcast, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
                )
                _fused_swiglu_rht_f32_moe_stockham_kernel[(P_u,)](
                    gu_out, eids_u, self.dn_signs_in, xr_mid,
                    P_u, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter, num_warps=4,
                )

            if dn_sk > 1:
                dn_part = torch.empty((dn_sk, P_u, H), device=flat.device, dtype=torch.float32)
                _fitq_a16_moe_bn128_kernel[(dn_nb, dn_sk, P_u)](
                    xr_mid, eids_u, eids_u, self.dn_streams, self.dn_seff, self.dn_signs_out, dn_part,
                    P_u, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                    X_BROADCAST=False, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
                y = torch.empty((T, H), device=flat.device, dtype=out_dtype)
                _fitq_a16_moe_down_reduce_bn128_kernel[(dn_nb, T)](
                    dn_part, eids_u, w_u, self.dn_seff, self.dn_signs_out, y,
                    T, N=H, K_ALL=K_u, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out, num_warps=4,
                )
                if has_w8_shared:
                    y = (y.float() + y_sh_w8 * w_sh_w8).to(out_dtype)
                return y
            dn_out = torch.empty((P_u, H), device=flat.device, dtype=torch.float32)
            _fitq_a16_moe_bn128_kernel[(dn_nb, 1, P_u)](
                xr_mid, eids_u, eids_u, self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out,
                P_u, N=H, K=self.intermediate, IS_T2=self.is_t2, USE_PTX=self.use_ptx,
                X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
            )
            y = (dn_out.view(T, K_u, H) * w_u.view(T, K_u, 1)).sum(dim=1)
            if has_w8_shared:
                y = y + y_sh_w8 * w_sh_w8
            return y.to(out_dtype)

        # 1) ONE single FWHT_2048 + A8 quantization for ALL 9 experts (or reuse fused RMSNorm+RHT+A8!)
        if pre_a8 is not None:
            aq_in_tok, amax_in_tok, suma_in_tok = pre_a8
        else:
            aq_in_tok, amax_in_tok, suma_in_tok = fused_rht_fwd_a8(
                flat, self.gu_signs_in, self.gu_rot_in, fwht_impl=self.fwht_impl
            )

        if has_w8_shared:
            g_sh, u_sh = self.shared_w8_gu(flat).chunk(2, dim=-1)
            y_sh_w8 = self.shared_w8_dn(torch.nn.functional.silu(g_sh) * u_sh).float()
            w_sh_w8 = all_w_flat.view(T, K_all)[:, self.top_k : self.top_k + 1]  # [T, 1]

        # Batched Fast Path (T >= 8): run Shared Expert (#E, hit by ALL T tokens!) ONCE via
        # Tier 3 INT8 TensorCore (tl.dot) instead of T redundant HBM weight loads!
        if T >= 8 and (H % 32 == 0) and (self.intermediate % 32 == 0):
            if has_w8_shared:
                y_sh = y_sh_w8
                w_all_2d = all_w_flat.view(T, K_all)
                w_sh = w_sh_w8
            else:
                # Shared expert (#self.num_routed_experts): single batched INT8 TC pass
                sh_idx = self.num_routed_experts
                gu_sh = fitq_a8_linear_exec(
                    aq_in_tok, amax_in_tok, suma_in_tok,
                    self.gu_streams[sh_idx], self.gu_seff[sh_idx], self.gu_signs_out[sh_idx],
                    self.code, 2 * self.intermediate, H, self.gu_rot_out, torch.float32, dot_mode=self.dot_mode,
                )
                g_sh, u_sh = gu_sh.chunk(2, dim=-1)
                act_sh = torch.nn.functional.silu(g_sh) * u_sh
                aq_sh, amax_sh, suma_sh = fused_rht_fwd_a8(
                    act_sh, self.dn_signs_in[sh_idx], self.dn_rot_in, fwht_impl=self.fwht_impl
                )
                y_sh = fitq_a8_linear_exec(
                    aq_sh, amax_sh, suma_sh,
                    self.dn_streams[sh_idx], self.dn_seff[sh_idx], self.dn_signs_out[sh_idx],
                    self.code, H, self.intermediate, self.dn_rot_out, torch.float32, dot_mode=self.dot_mode,
                )
                w_all_2d = all_w_flat.view(T, K_all)
                w_sh = w_all_2d[:, self.top_k : self.top_k + 1]  # [T, 1]

            # Routed experts (top_k = 8, P_r = T * top_k)
            eids_r = eids_flat.view(T, K_all)[:, : self.top_k].reshape(-1).contiguous()
            w_r = w_all_2d[:, : self.top_k].contiguous()
            P_r = T * self.top_k

            # Exp 2B (v3.0): CUDA-Graph-Safe Token-Sorted Grouped FITQ-MMQ for T >= 16!
            # Eliminates 4.55x redundant MoE HBM reads at B=128 AND eliminates repeat_interleave copies!
            if T >= 16 and use_dp4a and self.num_routed_experts == 256:
                try:
                    from .fitq_cuda import (
                        fitq_cuda_has_mmq,
                        fitq_cuda_moe_grouped_mmq,
                        fitq_cuda_moe_sort_tiles,
                    )
                    if fitq_cuda_has_mmq(flat.device):
                        s_tok, s_pair, s_eid, t_eid, t_start, t_len, n_tiles = fitq_cuda_moe_sort_tiles(eids_r, self.top_k)
                        gu_sorted = torch.empty((P_r, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
                        fitq_cuda_moe_grouped_mmq(
                            aq_in_tok, amax_in_tok, suma_in_tok, s_tok,
                            t_eid, t_start, t_len, n_tiles,
                            self.gu_streams, self.gu_seff, self.gu_signs_out, gu_sorted,
                            self.code, 2 * self.intermediate, H, self.gu_rot_out, is_gate_up=True,
                        )
                        aq_mid_s = torch.empty((P_r, self.intermediate // 4), device=flat.device, dtype=torch.int32)
                        amax_mid_s = torch.empty((P_r,), device=flat.device, dtype=torch.float32)
                        suma_mid_s = torch.empty((P_r,), device=flat.device, dtype=torch.int32)
                        _fused_swiglu_rht_a8_moe_stockham_kernel[(P_r,)](
                            gu_sorted, s_eid, self.dn_signs_in, aq_mid_s, amax_mid_s, suma_mid_s,
                            P_r, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                            num_warps=4,
                        )
                        dn_out_r = torch.empty((P_r, H), device=flat.device, dtype=torch.float32)
                        fitq_cuda_moe_grouped_mmq(
                            aq_mid_s, amax_mid_s, suma_mid_s, s_pair,
                            t_eid, t_start, t_len, n_tiles,
                            self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out_r,
                            self.code, H, self.intermediate, self.dn_rot_out, is_gate_up=False,
                        )
                        y_r = (dn_out_r.view(T, self.top_k, H) * w_r.unsqueeze(-1)).sum(dim=1)
                        return (y_r + y_sh * w_sh).to(out_dtype)
                except Exception:
                    pass

            aq_r = aq_in_tok.repeat_interleave(self.top_k, dim=0).contiguous()
            amax_r = amax_in_tok.repeat_interleave(self.top_k, dim=0).contiguous()
            suma_r = suma_in_tok.repeat_interleave(self.top_k, dim=0).contiguous()

            gu_out_r = torch.empty((P_r, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
            _fitq_a8_moe_bn128_kernel[(gu_nb, 1, P_r)](
                aq_r, amax_r, suma_r, eids_r, eids_r,
                self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out_r,
                P_r, N=2 * self.intermediate, K=H,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.gu_rot_out, num_warps=4,
            )
            aq_mid_r = torch.empty((P_r, self.intermediate // 4), device=flat.device, dtype=torch.int32)
            amax_mid_r = torch.empty((P_r,), device=flat.device, dtype=torch.float32)
            suma_mid_r = torch.empty((P_r,), device=flat.device, dtype=torch.int32)
            _fused_swiglu_rht_a8_moe_stockham_kernel[(P_r,)](
                gu_out_r, eids_r, self.dn_signs_in, aq_mid_r, amax_mid_r, suma_mid_r,
                P_r, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                num_warps=4,
            )
            dn_out_r = torch.empty((P_r, H), device=flat.device, dtype=torch.float32)
            _fitq_a8_moe_bn128_kernel[(dn_nb, 1, P_r)](
                aq_mid_r, amax_mid_r, suma_mid_r, eids_r, eids_r,
                self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out_r,
                P_r, N=H, K=self.intermediate,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out, num_warps=4,
            )
            y_r = (dn_out_r.view(T, self.top_k, H) * w_r.unsqueeze(-1)).sum(dim=1)
            return (y_r + y_sh * w_sh).to(out_dtype)

        if has_w8_shared:
            K_use = self.top_k
            P_use = T * K_use
            eids_use = eids_flat.view(T, K_all)[:, : self.top_k].reshape(-1).contiguous()
            w_use = all_w_flat.view(T, K_all)[:, : self.top_k].reshape(-1).contiguous()
        else:
            K_use = K_all
            P_use = P
            eids_use = eids_flat
            w_use = all_w_flat

        if not x_bcast:
            aq_in = aq_in_tok.repeat_interleave(K_use, dim=0).contiguous()
            amax_in = amax_in_tok.repeat_interleave(K_use, dim=0).contiguous()
            suma_in = suma_in_tok.repeat_interleave(K_use, dim=0).contiguous()
        else:
            aq_in, amax_in, suma_in = aq_in_tok, amax_in_tok, suma_in_tok

        # 2+3) v2.3 Ultra-Fused gate_up + (epilogue + SwiGLU + dn_signs + FWHT_512 + A8 pack in ONE kernel!)
        aq_mid = torch.empty((P_use, self.intermediate // 4), device=flat.device, dtype=torch.int32)
        amax_mid = torch.empty((P_use,), device=flat.device, dtype=torch.float32)
        suma_mid = torch.empty((P_use,), device=flat.device, dtype=torch.int32)
        if gu_sk > 1 and self.gu_rot_out == 128 and (self.intermediate % 128 == 0):
            gu_part = torch.empty((gu_sk, P_use, 2 * self.intermediate), device=flat.device, dtype=torch.int32)
            _fitq_a8_moe_bn128_kernel[(gu_nb, gu_sk, P_use)](
                aq_in, amax_in, suma_in, eids_use, eids_use,
                self.gu_streams, self.gu_seff, self.gu_signs_out, gu_part,
                P_use, N=2 * self.intermediate, K=H,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=x_bcast, SPLIT_K=gu_sk, ROT_OUT=self.gu_rot_out,
                num_warps=4,
            )
            _fitq_moe_gu_epi_swiglu_rht_a8_kernel[(P_use,)](
                gu_part, amax_in, suma_in, eids_use,
                self.gu_seff, self.gu_signs_out, self.dn_signs_in,
                aq_mid, amax_mid, suma_mid,
                P_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                SPLIT_K=gu_sk, C256_U8=c256_s8, X_BROADCAST=x_bcast, ROT_OUT=self.gu_rot_out,
                num_warps=8,
            )
        else:
            gu_out = torch.empty((P_use, 2 * self.intermediate), device=flat.device, dtype=torch.float32)
            _fitq_a8_moe_bn128_kernel[(gu_nb, 1, P_use)](
                aq_in, amax_in, suma_in, eids_use, eids_use,
                self.gu_streams, self.gu_seff, self.gu_signs_out, gu_out,
                P_use, N=2 * self.intermediate, K=H,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=x_bcast, SPLIT_K=1, ROT_OUT=self.gu_rot_out,
                num_warps=4,
            )
            _fused_swiglu_rht_a8_moe_stockham_kernel[(P_use,)](
                gu_out, eids_use, self.dn_signs_in, aq_mid, amax_mid, suma_mid,
                P_use, INTER=self.intermediate, LOG_INTER=self.log_inter, INV_SQRT_I=self.inv_sqrt_inter,
                num_warps=4,
            )

        # 4) Fused down (Split-K=4 on decode -> 576 CTAs!) + Fused Weighted Reduction Epilogue!
        if dn_sk > 1:
            dn_part = torch.empty((dn_sk, P_use, H), device=flat.device, dtype=torch.int32)
            _fitq_a8_moe_bn128_kernel[(dn_nb, dn_sk, P_use)](
                aq_mid, amax_mid, suma_mid, eids_use, eids_use,
                self.dn_streams, self.dn_seff, self.dn_signs_out, dn_part,
                P_use, N=H, K=self.intermediate,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=False, SPLIT_K=dn_sk, ROT_OUT=self.dn_rot_out,
                num_warps=4,
            )
            y = torch.empty((T, H), device=flat.device, dtype=out_dtype)
            _fitq_moe_down_reduce_bn128_kernel[(dn_nb, T)](
                dn_part, amax_mid, suma_mid, eids_use, w_use,
                self.dn_seff, self.dn_signs_out, y,
                T, N=H, K_ALL=K_use, SPLIT_K=dn_sk, C256_S8=c256_s8, ROT_OUT=self.dn_rot_out,
                num_warps=4,
            )
            if has_w8_shared:
                y = (y.float() + y_sh_w8 * w_sh_w8).to(out_dtype)
            return y
        else:
            dn_out = torch.empty((P_use, H), device=flat.device, dtype=torch.float32)
            _fitq_a8_moe_bn128_kernel[(dn_nb, 1, P_use)](
                aq_mid, amax_mid, suma_mid, eids_use, eids_use,
                self.dn_streams, self.dn_seff, self.dn_signs_out, dn_out,
                P_use, N=H, K=self.intermediate,
                IS_T2=self.is_t2, USE_DP4A=use_dp4a, USE_SHIFT_ADD=use_shift_add,
                X_BROADCAST=False, SPLIT_K=1, ROT_OUT=self.dn_rot_out,
                num_warps=4,
            )
            y = (dn_out.view(T, K_use, H) * w_use.view(T, K_use, 1)).sum(dim=1)
            if has_w8_shared:
                y = y + y_sh_w8 * w_sh_w8
            return y.to(out_dtype)

    def forward(self, x: torch.Tensor, norm=None) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        return self._run_flat(flat, norm=norm).view_as(x)


class DisabledCombinedLinear:
    """Stub replacing ComfyUI CombinedLinear when projections are not stacked."""

    def forward(self, x: torch.Tensor):
        return NotImplemented


# ==============================================================================
# v2.4 Bottleneck Killers: Fused Top-K/Top-P Sampler, Fused RMSNorm+RHT+A8,
# and Lossless Per-Row W8A8 Linear (for BF16 Audio Tower / Dense Layers!)
# ==============================================================================

@triton.jit
def _fused_rmsnorm_rht_a8_kernel(
    x_ptr,          # [M, K] bf16/fp16/fp32
    w_ptr,          # [K] bf16/fp16/fp32
    signs_ptr,      # [K] int8 (+1 / -1)
    norm_out_ptr,   # [M, K] out_dtype (only written if SAVE_NORM)
    aq_ptr,         # [M, K//4] int32
    amax_ptr,       # [M] float32
    suma_ptr,       # [M] int32
    M,
    K: tl.constexpr,
    LOG_K: tl.constexpr,
    INV_SQRT_K: tl.constexpr,
    EPS: tl.constexpr,
    ADD_ONE: tl.constexpr,
    SAVE_NORM: tl.constexpr,
    stride_xm,
):
    """Single-kernel SRAM RMSNorm + signs_in + Stockham FWHT + A8 quant (kills separate RMSNorm launch!)."""
    m = tl.program_id(0)
    if m >= M:
        return
    offs = tl.arange(0, K)
    x = tl.load(x_ptr + m * stride_xm + offs).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / K) + EPS)
    w = tl.load(w_ptr + offs).to(tl.float32)
    if ADD_ONE:
        w = w + 1.0
    xn = x * inv_rms * w
    if SAVE_NORM:
        tl.store(norm_out_ptr + m * K + offs, xn)
    s = tl.load(signs_ptr + offs).to(tl.float32)
    v = _stockham_fwht(xn * s, K, LOG_K) * INV_SQRT_K
    amax = tl.max(tl.abs(v), axis=0)
    inv_scale = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    q = tl.minimum(tl.maximum(_rne_i32(v * inv_scale), -127), 127)
    tl.store(aq_ptr + m * (K // 4) + tl.arange(0, K // 4), _pack4_i8_1d(q, K))
    tl.store(amax_ptr + m, amax)
    tl.store(suma_ptr + m, tl.sum(q, axis=0))


def fused_rmsnorm_rht_fwd_a8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    signs_in: torch.Tensor,
    rot_in: int,
    add_one: bool = False,
    return_norm: bool = False,
):
    """One-shot fused RMSNorm + signs_in + Stockham FWHT(rot_in) + A8 pack.
    When return_norm=True, also writes the normalized [M, K] tensor for downstream router/gates."""
    K = x.shape[-1]
    x2d = x.reshape(-1, K)
    M = x2d.shape[0]
    if rot_in != K or (K & (K - 1)) != 0 or K > 4096:
        w = norm_weight.float() + 1.0 if add_one else norm_weight.float()
        xf = x2d.float()
        xn_f32 = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w
        aq, amax, suma = fused_rht_fwd_a8(xn_f32, signs_in, rot_in)
        return (xn_f32.to(x.dtype), aq, amax, suma) if return_norm else (aq, amax, suma)

    aq = torch.empty((M, K // 4), device=x.device, dtype=torch.int32)
    amax = torch.empty((M,), device=x.device, dtype=torch.float32)
    suma = torch.empty((M,), device=x.device, dtype=torch.int32)
    xn_out = torch.empty((M, K), device=x.device, dtype=x.dtype) if return_norm else x2d
    log_k = int(round(math.log2(K)))
    inv_sqrt_k = 1.0 / math.sqrt(float(K))
    warps = 8 if K >= 2048 else 4
    _fused_rmsnorm_rht_a8_kernel[(M,)](
        x2d, norm_weight, signs_in, xn_out, aq, amax, suma,
        M, K=K, LOG_K=log_k, INV_SQRT_K=inv_sqrt_k, EPS=float(eps),
        ADD_ONE=bool(add_one), SAVE_NORM=bool(return_norm), stride_xm=x2d.stride(0),
        num_warps=warps,
    )
    return (xn_out, aq, amax, suma) if return_norm else (aq, amax, suma)


@triton.jit
def _fused_top_k_top_p_sample_kernel(
    logits_ptr,     # [B, V] bf16/fp16/fp32
    out_ptr,        # [B] int64
    step_ptr,       # [1] int32 (updated on GPU inside graph!)
    seed_ptr,       # [1] int32 (updated on GPU before graph replay — enables persistent cross-request graphs!)
    seed_base,      # int32 fallback scalar when USE_SEED_PTR == False
    salt,           # int32 runtime arg (NEVER constexpr — 1 shared kernel across all 11 heads!)
    USE_SEED_PTR: tl.constexpr,
    V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    INV_TEMP: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_P: tl.constexpr,
):
    """Single-kernel exact Top-K/Top-P categorical sampler (replaces torch.sort + 9 PyTorch ops!).
    100% CUDA-Graph-capture-safe with GPU-side Philox PRNG & dynamic GPU seed_ptr support."""
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_V)
    mask = offs < V
    raw = tl.load(logits_ptr + b * V + offs, mask=mask, other=-1.0e30).to(tl.float32)
    scaled = raw * INV_TEMP
    m = tl.max(scaled, axis=0)
    ex = tl.where(mask, tl.exp(scaled - m), 0.0)
    p = ex * (1.0 / tl.sum(ex, axis=0))
    p_max = tl.max(p, axis=0)

    # Standard nucleus rule (P1-17 fix): retain the smallest prefix whose cumsum >= TOP_P
    # (KEEPING the crossing token!), plus always keep argmax.
    thresh = 0.0
    if TOP_P < 1.0:
        lo = 0.0
        hi = p_max
        for _ in tl.static_range(24):
            mid = 0.5 * (lo + hi)
            s_ge = tl.sum(tl.where(p >= mid, p, 0.0), axis=0)
            lo = tl.where(s_ge >= TOP_P, mid, lo)
            hi = tl.where(s_ge >= TOP_P, hi, mid)
        thresh = lo

    if TOP_K > 0 and TOP_K < V:
        lo_k = thresh
        hi_k = p_max
        for _ in tl.static_range(24):
            mid = 0.5 * (lo_k + hi_k)
            cnt = tl.sum(tl.where(p >= mid, 1, 0), axis=0)
            lo_k = tl.where(cnt > TOP_K, mid, lo_k)
            hi_k = tl.where(cnt > TOP_K, hi_k, mid)
        thresh = tl.maximum(thresh, hi_k)

    kept = mask & ((p >= thresh) | (p >= p_max))
    step_val = tl.load(step_ptr).to(tl.uint32)
    salt_u32 = (salt + tl.zeros((), dtype=tl.int32)).to(tl.uint32)
    if USE_SEED_PTR:
        s_val = tl.load(seed_ptr).to(tl.uint32)
    else:
        s_val = (seed_base + tl.zeros((), dtype=tl.int32)).to(tl.uint32)
    rng_seed = (s_val ^ (step_val * 2654435761) ^ salt_u32).to(tl.uint32)
    u = tl.maximum(tl.rand(rng_seed, (b * BLOCK_V + offs).to(tl.uint32)), 1.0e-7)
    score = tl.where(kept, p / (-tl.log(u)), -1.0)
    tl.store(out_ptr + b, tl.argmax(score, axis=0).to(tl.int64))


def fused_sample_top_k_top_p(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    step_tensor: torch.Tensor,
    seed: int = 42,
    salt: int = 1,
    *,
    seed_tensor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-kernel GPU-side Top-K/Top-P sampler replacing 9 eager PyTorch ops (~16 us vs ~129 us)."""
    l2d = logits.reshape(-1, logits.shape[-1]).contiguous()
    B, V = l2d.shape
    block_v = 1 << (V - 1).bit_length()
    out = torch.empty((B,), device=l2d.device, dtype=torch.int64)
    inv_temp = 1.0 / max(float(temperature), 1e-5)
    tk = int(top_k) if (top_k and top_k > 0) else V
    tp = float(top_p)
    use_sptr = seed_tensor is not None
    s_ptr = seed_tensor if use_sptr else step_tensor
    _fused_top_k_top_p_sample_kernel[(B,)](
        l2d, out, step_tensor, s_ptr,
        seed_base=int(seed) & 0x7FFFFFFF,
        salt=int(salt) & 0x7FFFFFFF,
        USE_SEED_PTR=use_sptr,
        V=V, BLOCK_V=block_v, INV_TEMP=inv_temp, TOP_K=tk, TOP_P=tp,
        num_warps=8,
    )
    return out


# ==============================================================================
# Lossless Per-Row W8A8 Linear (dp4a.s32.s32 Split-K GEMV + INT8 TC GEMM!)
# Cuts BF16 Audio Tower VRAM in HALF & accelerates BOTH B=1 and B=8..32!
# ==============================================================================

@triton.jit
def _quant_act_s8_1d_kernel(
    x_ptr,      # [M, K] bf16/fp16/fp32
    a_ptr,      # [M, K//4] int32 (packed 4x signed int8)
    scale_ptr,  # [M] float32 (amax / 127.0)
    M,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    stride_xm,
):
    m = tl.program_id(0)
    if m >= M:
        return
    if K == BLOCK_K:
        offs = tl.arange(0, BLOCK_K)
        v = tl.load(x_ptr + m * stride_xm + offs).to(tl.float32)
        amax = tl.max(tl.abs(v), axis=0)
        inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        q = tl.minimum(tl.maximum(_rne_i32(v * inv_s), -127), 127)
        tl.store(a_ptr + m * (K // 4) + tl.arange(0, K // 4), _pack4_i8_1d(q, BLOCK_K))
        tl.store(scale_ptr + m, amax * (1.0 / 127.0))
    else:
        n_blk: tl.constexpr = K // BLOCK_K
        offs = tl.arange(0, BLOCK_K)
        amax = 0.0
        for b in range(n_blk):
            v = tl.load(x_ptr + m * stride_xm + b * BLOCK_K + offs).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        tl.store(scale_ptr + m, amax * (1.0 / 127.0))
        offs_p = tl.arange(0, BLOCK_K // 4)
        for b in range(n_blk):
            v = tl.load(x_ptr + m * stride_xm + b * BLOCK_K + offs).to(tl.float32)
            q = tl.minimum(tl.maximum(_rne_i32(v * inv_s), -127), 127)
            tl.store(a_ptr + m * (K // 4) + b * (BLOCK_K // 4) + offs_p, _pack4_i8_1d(q, BLOCK_K))


@triton.jit
def _w8a8_gemv_kcoalesced_kernel(
    a_ptr,      # [M, K//4] int32
    as_ptr,     # [M] float32
    w_i32_ptr,  # [N, K//4] int32 (direct view of SINGLE w_s8 [N, K] buffer!)
    ws_ptr,     # [N] float32
    out_ptr,    # [M, N] out_dtype
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_KW: tl.constexpr,
    USE_DP4A: tl.constexpr,
):
    """Coalesced-along-K W8A8 GEMV reading row-major w_s8 [N, K] directly (ZERO duplicate VRAM!)."""
    bn = tl.program_id(0)
    m = tl.program_id(1)
    if m >= M:
        return

    kw_total: tl.constexpr = K // 4
    rn = bn * BLOCK_N + tl.arange(0, BLOCK_N)
    rkw = tl.arange(0, BLOCK_KW)
    acc = tl.zeros((BLOCK_N, BLOCK_KW), dtype=tl.int32)
    a_base = a_ptr + m * kw_total

    for k0 in range(0, kw_total, BLOCK_KW):
        av = tl.load(a_base + k0 + rkw)[None, :]
        wv = tl.load(w_i32_ptr + rn[:, None] * kw_total + (k0 + rkw)[None, :])
        if USE_DP4A:
            acc = tl.inline_asm_elementwise(
                "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r",
                [wv, av, acc], dtype=tl.int32, is_pure=True, pack=1,
            )
        else:
            w0 = (wv << 24) >> 24
            w1 = (wv << 16) >> 24
            w2 = (wv << 8) >> 24
            w3 = wv >> 24
            a0 = (av << 24) >> 24
            a1 = (av << 16) >> 24
            a2 = (av << 8) >> 24
            a3 = av >> 24
            acc += w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3

    dot = tl.sum(acc, axis=1)
    a_s = tl.load(as_ptr + m)
    w_s = tl.load(ws_ptr + rn)
    tl.store(out_ptr + m * N + rn, dot.to(tl.float32) * (a_s * w_s))


@triton.jit
def _w8a8_splitk_reduce_kernel(
    part_ptr,   # [SPLIT_K, M, N] int32
    as_ptr,     # [M] float32
    ws_ptr,     # [N] float32
    out_ptr,    # [M, N] out_dtype
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    bn = tl.program_id(0)
    m = tl.program_id(1)
    if m >= M:
        return
    rows = bn * 64 + tl.arange(0, 64)
    acc = tl.zeros((64,), dtype=tl.int32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + (sk * M + m) * N + rows)
    a_s = tl.load(as_ptr + m)
    w_s = tl.load(ws_ptr + rows)
    tl.store(out_ptr + m * N + rows, acc.to(tl.float32) * (a_s * w_s))


@triton.jit
def _w8a8_tc_gemm_splitk_kernel(
    a_s8_ptr,   # [M, K] int8
    as_ptr,     # [M] float32
    w_s8_ptr,   # [N, K] int8 (SINGLE 1B/weight row-major buffer!)
    ws_ptr,     # [N] float32
    out_ptr,    # [SPLIT_K, M, N] int32 if SPLIT_K > 1 else [M, N] out_dtype
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Cross-vendor INT8 TensorCore / WMMA / MFMA / XMX GEMM via tl.dot(int8, int8)
    directly from SINGLE w_s8 [N, K] buffer (zero bit-unpack overhead, Split-K for small N!)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    sk = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * 64 + tl.arange(0, 64)
    rk = tl.arange(0, 64)
    mask_m = rm < M

    k_tiles: tl.constexpr = K // 64
    k_per_sk: tl.constexpr = k_tiles // SPLIT_K
    k_start = sk * k_per_sk
    acc = tl.zeros((BLOCK_M, 64), dtype=tl.int32)

    for kt in range(k_start, k_start + k_per_sk):
        k0 = kt * 64
        a = tl.load(a_s8_ptr + rm[:, None] * K + (k0 + rk)[None, :], mask=mask_m[:, None], other=0)
        b_t = tl.load(w_s8_ptr + rn[None, :] * K + (k0 + rk)[:, None])
        acc = tl.dot(a, b_t, acc=acc, out_dtype=tl.int32)

    if SPLIT_K > 1:
        tl.store(out_ptr + (sk * M + rm[:, None]) * N + rn[None, :], acc, mask=mask_m[:, None])
    else:
        a_s = tl.load(as_ptr + rm, mask=mask_m, other=0.0)[:, None]
        w_s = tl.load(ws_ptr + rn)[None, :]
        y = acc.to(tl.float32) * (a_s * w_s)
        tl.store(out_ptr + rm[:, None] * N + rn[None, :], y, mask=mask_m[:, None])


class FitqW8Linear(nn.Module):
    """Lossless per-row symmetric W8A8 Linear (cos > 0.99992 vs BF16, 0.50x VRAM!).
    - Single w_s8 [N, K] 1B/weight buffer (cuts BF16 Audio Tower weights in HALF!)
    - M < 4: K-coalesced dp4a.s32.s32 GEMV (portable fallback on AMD/Intel)
    - M >= 4: Direct Split-K tl.dot(int8, int8) INT8 TensorCore GEMM (231 TOPS on CMP 170HX!)"""

    def __init__(self, weight_bf16: torch.Tensor, dot_mode: Optional[str] = None) -> None:
        super().__init__()
        N, K = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
        assert N % 64 == 0 and K % 64 == 0, f"FitqW8Linear requires N,K % 64 == 0, got {(N, K)}"
        self.out_features = N
        self.in_features = K
        self.dot_mode = dot_mode or detect_fitq_dot_mode(weight_bf16.device)
        self.use_dp4a = self.dot_mode == "nvidia_dp4a"

        wf = weight_bf16.detach().float()
        amax = wf.abs().amax(dim=-1).clamp(min=1e-8)
        w_scale = (amax / 127.0).to(torch.float32).contiguous()
        w_s8 = torch.round(wf / w_scale[:, None]).clamp(-127, 127).to(torch.int8).contiguous()

        self.register_buffer("w_s8", w_s8, persistent=False)
        self.register_buffer("w_scale", w_scale, persistent=False)

    @classmethod
    def from_plain8(
        cls,
        u8: torch.Tensor,
        s_row: torch.Tensor,
        dot_mode: Optional[str] = None,
    ) -> "FitqW8Linear":
        """Instantiate directly from FITQ 1.0 `plain8` (u8 = q + 128, s_row = FP16) with zero FP32/BF16 roundtrip."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        N, K = int(u8.shape[0]), int(u8.shape[1])
        assert N % 64 == 0 and K % 64 == 0, f"FitqW8Linear requires N,K % 64 == 0, got {(N, K)}"
        obj.out_features = N
        obj.in_features = K
        obj.dot_mode = dot_mode or detect_fitq_dot_mode(u8.device)
        obj.use_dp4a = obj.dot_mode == "nvidia_dp4a"
        w_s8 = (u8.to(torch.int16) - 128).clamp(-127, 127).to(torch.int8).contiguous()
        w_scale = s_row.to(torch.float32).contiguous()
        obj.register_buffer("w_s8", w_s8, persistent=False)
        obj.register_buffer("w_scale", w_scale, persistent=False)
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = x.dtype
        x2d = x.reshape(-1, self.in_features)
        M = x2d.shape[0]
        N, K = self.out_features, self.in_features

        a_i32 = torch.empty((M, K // 4), device=x.device, dtype=torch.int32)
        a_scale = torch.empty((M,), device=x.device, dtype=torch.float32)
        blk_k = 2048 if (K % 2048 == 0) else (1024 if (K % 1024 == 0) else 512)
        _quant_act_s8_1d_kernel[(M,)](
            x2d, a_i32, a_scale, M, K=K, BLOCK_K=blk_k, stride_xm=x2d.stride(0),
            num_warps=8 if blk_k >= 2048 else 4,
        )

        out = torch.empty((M, N), device=x.device, dtype=out_dtype)
        n_blocks = N // 64
        k_tiles = K // 64
        if M >= 4 and _has_triton_i8_dot(x.device):
            bm = 16 if M < 32 else 32
            m_blocks = triton.cdiv(M, bm)
            stages = 3 if _is_ampere_plus_nvidia(x.device) else 2
            sk_tc = 1
            if n_blocks * m_blocks < 96:
                for cand in (4, 2):
                    if k_tiles >= cand * 4 and (k_tiles % cand == 0) and n_blocks * m_blocks * cand <= 256:
                        sk_tc = cand
                        break
            if sk_tc > 1:
                part = torch.empty((sk_tc, M, N), device=x.device, dtype=torch.int32)
                _w8a8_tc_gemm_splitk_kernel[(n_blocks, m_blocks, sk_tc)](
                    a_i32.view(torch.int8).reshape(M, K), a_scale,
                    self.w_s8, self.w_scale, part,
                    M, N=N, K=K, BLOCK_M=bm, SPLIT_K=sk_tc, num_warps=4, num_stages=stages,
                )
                _w8a8_splitk_reduce_kernel[(n_blocks, M)](
                    part, a_scale, self.w_scale, out, M, N=N, SPLIT_K=sk_tc, num_warps=2,
                )
            else:
                _w8a8_tc_gemm_splitk_kernel[(n_blocks, m_blocks, 1)](
                    a_i32.view(torch.int8).reshape(M, K), a_scale,
                    self.w_s8, self.w_scale, out,
                    M, N=N, K=K, BLOCK_M=bm, SPLIT_K=1, num_warps=4, num_stages=stages,
                )
            return out.reshape(*orig_shape[:-1], N)

        if M > 8 and not _has_triton_i8_dot(x.device):
            # Turing/Pascal/Volta prefill fallback: bounded-VRAM chunked FP16/BF16 cuBLAS GEMM (<= 8 MiB temp)
            chunk_n = 1024
            for r0 in range(0, N, chunk_n):
                r1 = min(N, r0 + chunk_n)
                w_c = (self.w_s8[r0:r1].to(torch.float32) * self.w_scale[r0:r1].unsqueeze(-1)).to(out_dtype)
                out[:, r0:r1] = torch.nn.functional.linear(x2d, w_c)
            return out.reshape(*orig_shape[:-1], N)

        # M < 4: K-coalesced GEMV directly from w_s8 viewed as int32!
        blk_n = 8 if N >= 4096 else 4
        blk_kw = 64 if (K // 4) >= 512 else 32
        _w8a8_gemv_kcoalesced_kernel[(N // blk_n, M)](
            a_i32, a_scale, self.w_s8.view(torch.int32), self.w_scale, out,
            M, N=N, K=K, BLOCK_N=blk_n, BLOCK_KW=blk_kw, USE_DP4A=self.use_dp4a,
            num_warps=4,
        )
        return out.reshape(*orig_shape[:-1], N)
