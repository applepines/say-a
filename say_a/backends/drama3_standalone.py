# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Say-A Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone pure-PyTorch + Triton Apache-2.0 Fish Audio Drama 3 Runtime.

Implements the complete FishOmniModel architecture (Qwen3-Next 30L Gated
DeltaNet + 10L Full GQA Attention with output gates + 256-expert MoE + Shared
Expert + 13L Codebook MTP Audio Tower) with ZERO `comfy.*` and ZERO `drama3.*`
(GPL-3.0) imports, while exposing the exact model/cache facade used by Say-A's
FITQ v3.2 Super-Graph & Split-Offload-Graph decoder.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

AUDIO_HEAD_KEY = "audio_head.weight"
LINE_HEAD_IDS = (198, 252196)
RAS_WINDOW = 16
RAS_TEMPERATURE = 1.0
RAS_TOP_K = 30
RAS_TOP_P = 0.95


# ==============================================================================
# Configuration
# ==============================================================================


@dataclass
class StandaloneTowerConfig:
    dim: int = 2048
    n_head: int = 16
    n_local_heads: int = 2
    head_dim: int = 256
    intermediate_size: int = 6144
    n_layer: int = 4
    shared_enrichment_layers: int = 4
    num_codebooks: int = 10
    vocab_size: int = 4096
    norm_eps: float = 1e-6
    rope_base: float = 10000000.0
    rotary_percent: float = 0.25
    rotary_interleaved: bool = True
    attention_output_gate: bool = True
    vq_backbone_codebooks: int = 1


@dataclass
class StandaloneTextConfig:
    hidden_size: int = 2048
    vocab_size: int = 252288
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    rotary_interleaved: bool = False
    attn_output_gate: bool = True
    use_qk_norm: bool = True
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_value_head_dim: int = 128
    linear_num_value_heads: int = 32
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    layer_types: List[str] = field(default_factory=list)


@dataclass
class StandaloneDrama3Config:
    text: StandaloneTextConfig
    tower: StandaloneTowerConfig
    eos_token_id: int = 248046
    pad_token_id: int = 248044
    semantic_start_token_id: int = 248099
    semantic_end_token_id: int = 252194
    fp8_experts: bool = False

    @classmethod
    def from_raw(cls, raw: Dict[str, Any]) -> "StandaloneDrama3Config":
        tc = raw["text_config"]
        ac = raw["audio_decoder_config"]
        rp = tc.get("rope_parameters") or {}
        text_cfg = StandaloneTextConfig(
            hidden_size=int(tc.get("hidden_size", 2048)),
            vocab_size=int(tc.get("vocab_size", 252288)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", 0.25)),
            rotary_interleaved=bool(tc.get("rotary_interleaved", False)),
            attn_output_gate=bool(tc.get("attn_output_gate", True)),
            use_qk_norm=bool(tc.get("use_qk_norm", True)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            layer_types=list(tc.get("layer_types") or ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10),
        )
        tower_cfg = StandaloneTowerConfig(
            dim=int(ac.get("dim", 2048)),
            n_head=int(ac.get("n_head", 16)),
            n_local_heads=int(ac.get("n_local_heads", 2)),
            head_dim=int(ac.get("head_dim", 256)),
            intermediate_size=int(ac.get("intermediate_size", 6144)),
            n_layer=int(ac.get("n_layer", 4)),
            shared_enrichment_layers=int(ac.get("shared_enrichment_layers", 4)),
            num_codebooks=int(ac.get("num_codebooks", 10)),
            vocab_size=int(ac.get("vocab_size", 4096)),
            norm_eps=float(ac.get("norm_eps", 1e-6)),
            rope_base=float(ac.get("rope_base", 10000000.0)),
            rotary_percent=float(ac.get("rotary_percent", 0.25)),
            rotary_interleaved=bool(ac.get("rotary_interleaved", True)),
            attention_output_gate=bool(ac.get("attention_output_gate", True)),
            vq_backbone_codebooks=int(ac.get("vq_backbone_codebooks", 1)),
        )
        return cls(
            text=text_cfg,
            tower=tower_cfg,
            eos_token_id=int(raw.get("eos_token_id", 248046)),
            pad_token_id=int(raw.get("pad_token_id", 248044)),
            semantic_start_token_id=int(raw.get("semantic_start_token_id", 248099)),
            semantic_end_token_id=int(raw.get("semantic_end_token_id", 252194)),
        )


# ==============================================================================
# Normalization & Rotary Embeddings
# ==============================================================================


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm with zero-centered weight parameter: y = rmsnorm(x) * (1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.add = True  # Consumed by FitqFusedMoeBlock fused_rmsnorm_rht_fwd_a8!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


class GatedRMSNorm(nn.Module):
    """Gated DeltaNet output RMSNorm: ordinary weight (NO +1) followed by SiLU(z)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        y = y * self.weight.float()
        return (y * F.silu(z.float())).to(x.dtype)


def _apply_rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]; cos/sin: [B or 1, 1, T, rot_dim // 2]
    half = cos.shape[-1]
    rot_d = 2 * half
    x_rot = x[..., :rot_d]
    x_pass = x[..., rot_d:]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2, x_pass), dim=-1)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]; cos/sin: [B or 1, 1, T, rot_dim // 2]
    half = cos.shape[-1]
    rot_d = 2 * half
    x_rot = x[..., :rot_d]
    x_pass = x[..., rot_d:]
    xe = x_rot[..., 0::2]
    xo = x_rot[..., 1::2]
    ye = xe * cos - xo * sin
    yo = xe * sin + xo * cos
    y = torch.stack((ye, yo), dim=-1).flatten(-2)
    return torch.cat((y, x_pass), dim=-1)


# ==============================================================================
# Caches (100% CUDA-Graph-Safe & Snapshot/Rollback-Safe!)
# ==============================================================================


class StandaloneKVCache:
    """Fixed-capacity KV cache shared across batch rows with GPU-resident seqlen/position."""

    def __init__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        position: torch.Tensor,
        seqlen: torch.Tensor,
        *,
        is_first: bool = True,
        is_last: bool = True,
    ) -> None:
        self.k = k                    # [B, H_kv, capacity, D]
        self.v = v                    # [B, H_kv, capacity, D]
        self.key = k                  # compatibility alias
        self.value = v                # compatibility alias
        self.position = position      # [B] int64
        self.seqlen = seqlen          # [B] int64
        self.capacity = int(k.shape[2])
        self.index = 0
        self.tracker: Dict[str, Any] = {"step": -1}
        self._is_first = is_first
        self._is_last = is_last

    def prepare(self, n: int) -> None:
        if self._is_first:
            self.position.copy_(self.seqlen)

    def advance(self, n: int) -> None:
        if self._is_last:
            self.seqlen.add_(n).clamp_(max=self.capacity - 2)


class StandaloneLinearKV:
    """Gated DeltaNet recurrent + conv1d state cache (no deferred double-buffer complexity)."""

    def __init__(
        self,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        ctl: torch.Tensor,
    ) -> None:
        self.conv_state = conv_state  # [B, 8192, 3]
        self.ssm_state = ssm_state    # [B, 32, 128, 128] float32
        self.key = conv_state
        self.value = ssm_state
        self.ctl = ctl
        self.index = 0
        self.uncommitted = 0
        self.g_decay = None
        self.dt_bias = None
        self.norm_weight = None
        self.ctl_tracker: Dict[str, Any] = {"parity": 0, "single": torch.zeros((2,), dtype=torch.int32)}


# ==============================================================================
# Triton 1-Token Gated DeltaNet Recurrent Kernel (CUDA-Graph Safe!)
# ==============================================================================


if _HAS_TRITON:
    @triton.jit
    def _deltanet_step_kernel(
        Q_ptr, K_ptr, V_ptr, G_ptr, B_ptr,
        S_ptr, Y_ptr,
        stride_qb, stride_qh,
        stride_kb, stride_kh,
        stride_vb, stride_vh,
        stride_gb, stride_gh,
        stride_bb, stride_bh,
        stride_sb, stride_sh, stride_sk, stride_sv,
        stride_yb, stride_yh,
        H_V: tl.constexpr,
        GROUPS: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_V
        hv = pid % H_V
        hk = hv // GROUPS

        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV)

        # Load q [DK], k [DK], v [DV] in fp32
        q = tl.load(Q_ptr + b * stride_qb + hk * stride_qh + offs_k).to(tl.float32)
        k = tl.load(K_ptr + b * stride_kb + hk * stride_kh + offs_k).to(tl.float32)
        v = tl.load(V_ptr + b * stride_vb + hv * stride_vh + offs_v).to(tl.float32)

        # L2-normalize q and k with eps=1e-6; scale q by 1/sqrt(DK)
        q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
        k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * (q_inv * SCALE)
        k = k * k_inv

        g = tl.load(G_ptr + b * stride_gb + hv * stride_gh).to(tl.float32)
        beta = tl.load(B_ptr + b * stride_bb + hv * stride_bh).to(tl.float32)
        decay = tl.exp(g)

        s_ptrs = S_ptr + b * stride_sb + hv * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv
        s = tl.load(s_ptrs).to(tl.float32)

        # Qwen3-Next Gated Delta Rule: decay -> project -> delta update -> query
        s = s * decay
        kv_mem = tl.sum(s * k[:, None], axis=0)          # [DV]
        delta = (v - kv_mem) * beta                      # [DV]
        s = s + k[:, None] * delta[None, :]              # [DK, DV]
        y = tl.sum(s * q[:, None], axis=0)               # [DV]

        tl.store(s_ptrs, s)
        tl.store(Y_ptr + b * stride_yb + hv * stride_yh + offs_v, y)

    @triton.jit
    def _gqa_decode_attn_kernel(
        Q_ptr, K_ptr, V_ptr, Pos_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_od,
        CAP: tl.constexpr,
        GROUPS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """Zero-copy 1-kernel GQA T=1 decode attention reading ONLY 0..pos[b] directly from K/V cache!
        Eliminates 8x repeat_interleave KV materialization (368 MiB..1.44 GiB/step across 23 layers)
        and works identically across NVIDIA (sm_75+), AMD ROCm (gfx1200+), and Intel XPU."""
        b = tl.program_id(0)
        hq = tl.program_id(1)
        hkv = hq // GROUPS
        pos_val = tl.load(Pos_ptr + b).to(tl.int32)
        seq_len = tl.minimum(pos_val + 1, CAP)

        offs_d = tl.arange(0, D)
        q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32) * SCALE

        m_i = -1.0e30
        l_i = 0.0
        acc = tl.zeros((D,), dtype=tl.float32)
        offs_n = tl.arange(0, BLOCK_N)
        k_base = K_ptr + b * stride_kb + hkv * stride_kh
        v_base = V_ptr + b * stride_vb + hkv * stride_vh

        n0 = 0
        while n0 < seq_len:
            n_idx = n0 + offs_n
            n_mask = n_idx < seq_len
            k_blk = tl.load(
                k_base + n_idx[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k_blk * q[None, :], axis=1)
            qk = tl.where(n_mask, qk, -1.0e30)
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(n_mask, tl.exp(qk - m_new), 0.0)
            v_blk = tl.load(
                v_base + n_idx[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            n0 += BLOCK_N

        out = acc * (1.0 / tl.maximum(l_i, 1.0e-30))
        tl.store(Out_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od, out)


def _gqa_decode_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
) -> torch.Tensor:
    """Zero-copy T=1 GQA decode attention (q: [B, H_q, 1, D], k/v_cache: [B, H_kv, cap, D], pos: [B])."""
    B, H_q, _, D = q.shape
    cap = int(k_cache.shape[2])
    if _HAS_TRITON and q.is_cuda and (D & (D - 1)) == 0 and D <= 256 and (num_heads % num_kv_heads == 0):
        q_3d = q[:, :, 0, :].contiguous()
        out = torch.empty((B, H_q, D), device=q.device, dtype=q.dtype)
        groups = num_heads // num_kv_heads
        scale = 1.0 / math.sqrt(float(D))
        _gqa_decode_attn_kernel[(B, H_q)](
            q_3d, k_cache, v_cache, pos, out,
            q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            CAP=cap, GROUPS=groups, D=D, BLOCK_N=16, SCALE=scale,
            num_warps=4,
        )
        return out.unsqueeze(2)
    arange_cap = torch.arange(cap, device=q.device, dtype=torch.long)
    attn_mask = arange_cap[None, None, None, :] <= pos[:, None, None, None]
    k_all = k_cache.repeat_interleave(num_heads // num_kv_heads, dim=1)
    v_all = v_cache.repeat_interleave(num_heads // num_kv_heads, dim=1)
    return F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)


def _deltanet_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
) -> torch.Tensor:
    """Single-token Gated DeltaNet recurrent step updating ssm_state [B, 32, 128, 128] in-place."""
    B, H_k, D_k = q.shape
    H_v, D_v = v.shape[1], v.shape[2]
    groups = H_v // H_k
    scale = 1.0 / math.sqrt(float(D_k))

    if _HAS_TRITON and q.is_cuda and D_k == 128 and D_v == 128:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        g_c = g.contiguous()
        b_c = beta.contiguous()
        y = torch.empty((B, H_v, D_v), device=q.device, dtype=torch.float32)
        _deltanet_step_kernel[(B * H_v,)](
            q_c, k_c, v_c, g_c, b_c,
            ssm_state, y,
            q_c.stride(0), q_c.stride(1),
            k_c.stride(0), k_c.stride(1),
            v_c.stride(0), v_c.stride(1),
            g_c.stride(0), g_c.stride(1),
            b_c.stride(0), b_c.stride(1),
            ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2), ssm_state.stride(3),
            y.stride(0), y.stride(1),
            H_V=H_v, GROUPS=groups, DK=128, DV=128, SCALE=scale,
            num_warps=4,
        )
        return y

    # Pure PyTorch fallback (CPU / non-CUDA) — exact same rsqrt(sum + eps) as Triton kernel!
    qf_raw = q.float()
    kf_raw = k.float()
    qf = qf_raw * (torch.rsqrt((qf_raw * qf_raw).sum(dim=-1, keepdim=True) + 1e-6) * scale)
    kf = kf_raw * torch.rsqrt((kf_raw * kf_raw).sum(dim=-1, keepdim=True) + 1e-6)
    if groups > 1:
        qf = qf.repeat_interleave(groups, dim=1)
        kf = kf.repeat_interleave(groups, dim=1)
    vf = v.float()
    ssm_state.mul_(g.float().exp()[:, :, None, None])
    kv_mem = (ssm_state * kf[:, :, :, None]).sum(dim=-2)
    delta = (vf - kv_mem) * beta.float()[:, :, None]
    ssm_state.add_(kf[:, :, :, None] * delta[:, :, None, :])
    return (ssm_state * qf[:, :, :, None]).sum(dim=-2)


def _deltanet_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunk-64 Qwen3-Next Gated DeltaNet prefill updating ssm_state in-place (FP32 state)."""
    # q, k: [B, T, H_k, D_k]; v: [B, T, H_v, D_v]; g, beta: [B, T, H_v]
    B, T, H_k, D_k = q.shape
    H_v, D_v = v.shape[2], v.shape[3]
    C = chunk_size

    # Fast exact path for T < chunk_size: skip 64x64 WY matrix construction & 63-step inverse completely!
    if T < C:
        out_seq = torch.empty((B, T, H_v, D_v), device=q.device, dtype=torch.float32)
        for ti in range(T):
            out_seq[:, ti] = _deltanet_step(q[:, ti], k[:, ti], v[:, ti], g[:, ti], beta[:, ti], ssm_state)
        return out_seq

    groups = H_v // H_k
    scale = 1.0 / math.sqrt(float(D_k))
    n_full = T // C
    T_full = n_full * C

    qf_raw = q[:, :T_full].float()
    kf_raw = k[:, :T_full].float()
    qf = qf_raw * (torch.rsqrt((qf_raw * qf_raw).sum(dim=-1, keepdim=True) + 1e-6) * scale)
    kf = kf_raw * torch.rsqrt((kf_raw * kf_raw).sum(dim=-1, keepdim=True) + 1e-6)
    if groups > 1:
        qf = qf.repeat_interleave(groups, dim=2)
        kf = kf.repeat_interleave(groups, dim=2)
    vf = v[:, :T_full].float()
    gf = g[:, :T_full].float()
    bf = beta[:, :T_full].float()

    # Transpose to [B, H_v, T_full, D]
    qf = qf.transpose(1, 2).contiguous()
    kf = kf.transpose(1, 2).contiguous()
    vf = vf.transpose(1, 2).contiguous()
    gf = gf.transpose(1, 2).contiguous()
    bf = bf.transpose(1, 2).contiguous()

    v_beta = vf * bf.unsqueeze(-1)
    k_beta = kf * bf.unsqueeze(-1)

    q_c = qf.view(B, H_v, n_full, C, D_k)
    k_c = kf.view(B, H_v, n_full, C, D_k)
    kb_c = k_beta.view(B, H_v, n_full, C, D_k)
    vb_c = v_beta.view(B, H_v, n_full, C, D_v)
    g_c = gf.view(B, H_v, n_full, C).cumsum(dim=-1)

    tri_strict_upper = torch.triu(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=0)
    tri_upper = torch.triu(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=1)

    # Solve WY lower-triangular matrix (I + strictly_lower(decay * k_beta @ k^T))^{-1}
    decay_mat = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).masked_fill(tri_strict_upper, -1e9).exp().masked_fill(tri_strict_upper, 0.0)
    attn_wy = -(kb_c @ k_c.transpose(-1, -2)) * decay_mat
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    # Forward-substitution inverse of unit lower-triangular (I - attn_wy)
    for i in range(1, C):
        row = attn_wy[..., i, :i].clone()
        sub = attn_wy[..., :i, :i]
        attn_wy[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(dim=-2)
    attn_wy = attn_wy + eye

    u_all = attn_wy @ vb_c
    w_all = attn_wy @ (kb_c * g_c.exp().unsqueeze(-1))

    g_diff = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).masked_fill(tri_upper, -1e9).exp().masked_fill(tri_upper, 0.0)
    qk_all = (q_c @ k_c.transpose(-1, -2)) * g_diff

    out_full = torch.empty((B, H_v, n_full, C, D_v), device=q.device, dtype=torch.float32)
    S = ssm_state
    for ci in range(n_full):
        q_i = q_c[:, :, ci]
        k_i = k_c[:, :, ci]
        u_i = u_all[:, :, ci]
        w_i = w_all[:, :, ci]
        g_i = g_c[:, :, ci]

        v_new = u_i - w_i @ S
        o_inter = (q_i * g_i.exp().unsqueeze(-1)) @ S
        out_full[:, :, ci] = o_inter + qk_all[:, :, ci] @ v_new

        g_last = g_i[:, :, -1:]
        k_scaled = k_i * (g_last - g_i).exp().unsqueeze(-1)
        S = S * g_last.exp().unsqueeze(-1) + k_scaled.transpose(-1, -2) @ v_new

    ssm_state.copy_(S)

    if T_full == T:
        return out_full.reshape(B, H_v, T, D_v).transpose(1, 2).contiguous()

    out = torch.empty((B, T, H_v, D_v), device=q.device, dtype=torch.float32)
    out[:, :T_full] = out_full.reshape(B, H_v, T_full, D_v).transpose(1, 2)
    for ti in range(T_full, T):
        out[:, ti] = _deltanet_step(q[:, ti], k[:, ti], v[:, ti], g[:, ti], beta[:, ti], ssm_state)
    return out


# ==============================================================================
# Backbone Layers (Gated DeltaNet + Full GQA Attention)
# ==============================================================================


class StandaloneGatedDeltaNet(nn.Module):
    def __init__(self, cfg: StandaloneTextConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim     # 2048
        self.val_dim = self.num_v_heads * self.head_v_dim     # 4096
        self.conv_dim = 2 * self.key_dim + self.val_dim       # 8192
        self.conv_kernel = cfg.linear_conv_kernel_dim         # 4

        self.combined_qkvz: Optional[nn.Module] = None
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.val_dim, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel,
            groups=self.conv_dim, bias=False, padding=0,
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = GatedRMSNorm(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.val_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: Any = None,
        optimized_attention: Any = None,
        past_key_value: Optional[StandaloneLinearKV] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        if self.combined_qkvz is not None:
            qkvz = self.combined_qkvz(x)
            qkv = qkvz[..., : self.conv_dim]
            z = qkvz[..., self.conv_dim :]
        else:
            qkv = self.in_proj_qkv(x)
            z = self.in_proj_z(x)

        a = self.in_proj_a(x)  # [B, T, 32]
        b = self.in_proj_b(x)  # [B, T, 32]
        beta = torch.sigmoid(b.float())
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        conv_w = self.conv1d.weight[:, 0, :]  # [8192, 4]

        if T == 1 and past_key_value is not None:
            # Fast CUDA-Graph-safe 1-token causal depthwise conv1d + SiLU + Triton DeltaNet step!
            qkv_col = qkv[:, 0, :].unsqueeze(-1)  # [B, 8192, 1]
            c_in = torch.cat((past_key_value.conv_state, qkv_col), dim=-1)  # [B, 8192, 4]
            past_key_value.conv_state.copy_(c_in[:, :, 1:])
            qkv_act = F.silu((c_in * conv_w.unsqueeze(0)).sum(dim=-1))      # [B, 8192]

            q = qkv_act[:, : self.key_dim].view(B, self.num_k_heads, self.head_k_dim)
            k = qkv_act[:, self.key_dim : 2 * self.key_dim].view(B, self.num_k_heads, self.head_k_dim)
            v = qkv_act[:, 2 * self.key_dim :].view(B, self.num_v_heads, self.head_v_dim)

            y = _deltanet_step(q, k, v, g[:, 0], beta[:, 0], past_key_value.ssm_state)  # [B, 32, 128]
            z_h = z[:, 0].view(B, self.num_v_heads, self.head_v_dim)
            y_norm = self.norm(y, z_h).reshape(B, 1, self.val_dim).to(x.dtype)
            return self.out_proj(y_norm)

        # Prefill / multi-token path
        qkv_t = qkv.transpose(1, 2)  # [B, 8192, T]
        if past_key_value is not None:
            c_in = torch.cat((past_key_value.conv_state, qkv_t), dim=-1)  # [B, 8192, 3+T]
            past_key_value.conv_state.copy_(c_in[:, :, - (self.conv_kernel - 1) :])
        else:
            c_in = F.pad(qkv_t, (self.conv_kernel - 1, 0))
        qkv_conv = F.silu(F.conv1d(c_in, self.conv1d.weight, bias=None, groups=self.conv_dim)).transpose(1, 2)

        q = qkv_conv[..., : self.key_dim].view(B, T, self.num_k_heads, self.head_k_dim)
        k = qkv_conv[..., self.key_dim : 2 * self.key_dim].view(B, T, self.num_k_heads, self.head_k_dim)
        v = qkv_conv[..., 2 * self.key_dim :].view(B, T, self.num_v_heads, self.head_v_dim)

        ssm = past_key_value.ssm_state if past_key_value is not None else torch.zeros(
            (B, self.num_v_heads, self.head_k_dim, self.head_v_dim), device=x.device, dtype=torch.float32
        )
        y = _deltanet_chunk_prefill(q, k, v, g, beta, ssm, chunk_size=64)  # [B, T, 32, 128]
        z_h = z.view(B, T, self.num_v_heads, self.head_v_dim)
        y_norm = self.norm(y, z_h).reshape(B, T, self.val_dim).to(x.dtype)
        return self.out_proj(y_norm)


class StandaloneFullAttention(nn.Module):
    def __init__(self, cfg: StandaloneTextConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_heads * self.head_dim        # 4096
        self.kv_dim = self.num_kv_heads * self.head_dim    # 512
        self.output_gate = cfg.attn_output_gate

        self.combined_qkv: Optional[nn.Module] = None
        self.q_proj = nn.Linear(cfg.hidden_size, self.q_dim * (2 if self.output_gate else 1), bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: Tuple[torch.Tensor, torch.Tensor],
        optimized_attention: Any = None,
        past_key_value: Optional[StandaloneKVCache] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q_out_w = self.q_dim * (2 if self.output_gate else 1)
        if self.combined_qkv is not None:
            qkv = self.combined_qkv(x)
            q_raw = qkv[..., :q_out_w]
            k = qkv[..., q_out_w : q_out_w + self.kv_dim]
            v = qkv[..., q_out_w + self.kv_dim :]
        else:
            q_raw = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)

        if self.output_gate:
            # Per-head interleaved [Q_h | gate_h] layout (Qwen3-Next official!)
            qg = q_raw.view(B, T, self.num_heads, 2 * self.head_dim)
            q, gate = qg.chunk(2, dim=-1)
            gate = gate.reshape(B, T, self.q_dim)
        else:
            q = q_raw.view(B, T, self.num_heads, self.head_dim)
            gate = None

        k = k.view(B, T, self.num_kv_heads, self.head_dim)
        v = v.view(B, T, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, 16, T, 256]
        k = self.k_norm(k).transpose(1, 2)  # [B, 2, T, 256]
        v = v.transpose(1, 2)               # [B, 2, T, 256]

        cos, sin = freqs_cis
        q = _apply_rope_split_half(q, cos, sin)
        k = _apply_rope_split_half(k, cos, sin)

        if past_key_value is not None:
            if T == 1:
                # CUDA-Graph-safe per-row scatter + zero-copy Triton GQA decode (reads ONLY 0..pos!)
                pos = past_key_value.position  # [B] int64
                idx = pos[:, None, None, None].expand(B, self.num_kv_heads, 1, self.head_dim)
                past_key_value.k.scatter_(2, idx, k)
                past_key_value.v.scatter_(2, idx, v)
                out = _gqa_decode_attn(q, past_key_value.k, past_key_value.v, pos, self.num_heads, self.num_kv_heads)
            else:
                # Prefill / multi-token write at contiguous start position (avoid GPU .item() when CPU index synced)
                if past_key_value.index >= 0 and B == 1:
                    start0 = int(past_key_value.index)
                else:
                    start0 = int(past_key_value.position[0].item())
                    if not bool((past_key_value.position == start0).all().item()):
                        raise RuntimeError("Ragged multi-token prefill requires aligned start positions")
                past_key_value.k[:, :, start0 : start0 + T, :].copy_(k)
                past_key_value.v[:, :, start0 : start0 + T, :].copy_(v)
                k_use = past_key_value.k[:, :, : start0 + T, :].repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
                v_use = past_key_value.v[:, :, : start0 + T, :].repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
                if start0 == 0:
                    out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=True)
                else:
                    q_pos = torch.arange(start0, start0 + T, device=x.device)
                    k_pos = torch.arange(start0 + T, device=x.device)
                    mask = k_pos[None, :] <= q_pos[:, None]
                    out = F.scaled_dot_product_attention(q, k_use, v_use, attn_mask=mask)
        else:
            k_all = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
            v_all = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(T > 1))

        out = out.transpose(1, 2).reshape(B, T, self.q_dim)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class StandaloneTransformerBlock(nn.Module):
    def __init__(self, cfg: StandaloneTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.input_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.linear_attn = StandaloneGatedDeltaNet(cfg)
        else:
            self.self_attn = StandaloneFullAttention(cfg)
        # Placeholder replaced by FitqFusedMoeBlock at load time
        self.mlp: nn.Module = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: Any = None,
        optimized_attention: Any = None,
        past_key_value: Any = None,
    ) -> Tuple[torch.Tensor]:
        residual = x
        h = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            h = self.linear_attn(h, freqs_cis=freqs_cis, optimized_attention=optimized_attention, past_key_value=past_key_value)
        else:
            h = self.self_attn(h, freqs_cis=freqs_cis, optimized_attention=optimized_attention, past_key_value=past_key_value)
        x = residual + h
        if hasattr(self.mlp, "offload_decode_pre"):
            x = x + self.mlp(x, norm=self.post_attention_layernorm)
        else:
            x = x + self.mlp(self.post_attention_layernorm(x))
        return (x,)


class StandaloneBackbone(nn.Module):
    def __init__(self, cfg: StandaloneTextConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([StandaloneTransformerBlock(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self._rot_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        self._rope_theta = float(cfg.rope_theta)

    def compute_freqs_cis(self, pos_ids: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: [1, T] or [B, T] -> returns (cos, sin) shaped [B, 1, T, rot_dim // 2]
        half = self._rot_dim // 2
        inv = 1.0 / (self._rope_theta ** (torch.arange(0, self._rot_dim, 2, device=device, dtype=torch.float32)[:half] / float(self._rot_dim)))
        freqs = pos_ids.to(device=device, dtype=torch.float32).unsqueeze(-1) * inv[None, None, :]  # [B, T, half]
        cos = freqs.cos().unsqueeze(1)  # [B, 1, T, half]
        sin = freqs.sin().unsqueeze(1)
        return cos, sin

    def init_batch_caches(
        self,
        batch_size: int,
        capacity: int,
        layers: Sequence[nn.Module],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        pos_shared = torch.zeros((batch_size,), device=device, dtype=torch.long)
        seq_shared = torch.zeros((batch_size,), device=device, dtype=torch.long)
        lin_ctl = torch.zeros((4,), device=device, dtype=torch.int32)
        caches: List[Any] = []
        cfg = self.config
        conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        for layer in layers:
            if layer.layer_type == "linear_attention":
                conv_s = torch.zeros((batch_size, conv_dim, cfg.linear_conv_kernel_dim - 1), device=device, dtype=dtype)
                ssm_s = torch.zeros((batch_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim), device=device, dtype=torch.float32)
                caches.append(StandaloneLinearKV(conv_s, ssm_s, lin_ctl))
            else:
                k = torch.zeros((batch_size, cfg.num_key_value_heads, capacity, cfg.head_dim), device=device, dtype=dtype)
                v = torch.zeros((batch_size, cfg.num_key_value_heads, capacity, cfg.head_dim), device=device, dtype=dtype)
                caches.append(StandaloneKVCache(k, v, pos_shared, seq_shared))
        return caches, {"pos": pos_shared, "seq": seq_shared, "ctl": lin_ctl}

    def row_caches(self, caches: List[Any], row_idx: int, side: Dict[str, Any]) -> List[Any]:
        """Return a 1-row view into batch caches for independent per-row prefill."""
        r = int(row_idx)
        pos_r = side["pos"][r : r + 1]
        seq_r = side["seq"][r : r + 1]
        out: List[Any] = []
        for c in caches:
            if isinstance(c, StandaloneLinearKV):
                out.append(StandaloneLinearKV(c.conv_state[r : r + 1], c.ssm_state[r : r + 1], c.ctl))
            else:
                out.append(StandaloneKVCache(c.k[r : r + 1], c.v[r : r + 1], pos_r, seq_r))
        return out

    def adopt_row(self, caches: List[Any], own: List[Any], row_idx: int) -> None:
        # Views already share storage in-place! Nothing extra to copy.
        return None

    def run_layers(
        self,
        x: torch.Tensor,
        caches: List[Any],
        layers: Sequence[nn.Module],
        devices: Sequence[torch.device],
    ) -> torch.Tensor:
        B, T, _ = x.shape
        device = x.device
        kv_first = next(c for c in caches if isinstance(c, StandaloneKVCache))
        start_pos = int(kv_first.index) if (B == 1 and kv_first.index >= 0) else int(kv_first.seqlen[0].item())
        kv_first.position.copy_(kv_first.seqlen)
        pos_ids = torch.arange(start_pos, start_pos + T, device=device, dtype=torch.long)[None].expand(B, T)
        cos, sin = self.compute_freqs_cis(pos_ids, device)
        freqs = (cos.to(x.dtype), sin.to(x.dtype))
        for layer, cache in zip(layers, caches):
            x = layer(x, freqs_cis=freqs, past_key_value=cache)[0]
            if isinstance(cache, StandaloneKVCache) and cache.index >= 0:
                cache.index = start_pos + T
        kv_first.advance(T)
        return x


# ==============================================================================
# 13-Layer Codebook MTP Audio Tower
# ==============================================================================


class StandaloneTowerAttention(nn.Module):
    def __init__(self, cfg: StandaloneTowerConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_local_heads = cfg.n_local_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.n_head * self.head_dim
        self.kv_dim = self.n_local_heads * self.head_dim
        self.output_gate = cfg.attention_output_gate
        q_w = self.q_dim * (2 if self.output_gate else 1)
        self.wqkv = nn.Linear(cfg.dim, q_w + 2 * self.kv_dim, bias=False)
        self.wo = nn.Linear(self.q_dim, cfg.dim, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, freqs: Tuple[torch.Tensor, torch.Tensor], cache: StandaloneKVCache) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.wqkv(x)
        if self.output_gate:
            # Audio Tower wqkv layout is contiguous [Q (q_dim) | gate (q_dim) | K (kv_dim) | V (kv_dim)]
            q_flat, gate, k, v = qkv.split((self.q_dim, self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_flat.view(B, T, self.n_head, self.head_dim)
        else:
            q_flat, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_flat.view(B, T, self.n_head, self.head_dim)
            gate = None

        k = k.view(B, T, self.n_local_heads, self.head_dim)
        v = v.view(B, T, self.n_local_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = freqs
        q = _apply_rope_interleaved(q, cos, sin)
        k = _apply_rope_interleaved(k, cos, sin)

        if T == 1:
            pos = cache.position
            idx = pos[:, None, None, None].expand(B, self.n_local_heads, 1, self.head_dim)
            cache.k.scatter_(2, idx, k)
            cache.v.scatter_(2, idx, v)
            out = _gqa_decode_attn(q, cache.k, cache.v, pos, self.n_head, self.n_local_heads)
        else:
            start0 = int(cache.index) if (B == 1 and cache.index >= 0) else int(cache.position[0].item())
            cache.k[:, :, start0 : start0 + T, :].copy_(k)
            cache.v[:, :, start0 : start0 + T, :].copy_(v)
            k_use = cache.k[:, :, : start0 + T, :].repeat_interleave(self.n_head // self.n_local_heads, dim=1)
            v_use = cache.v[:, :, : start0 + T, :].repeat_interleave(self.n_head // self.n_local_heads, dim=1)
            if start0 == 0:
                out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=True)
            else:
                q_pos = torch.arange(start0, start0 + T, device=x.device)
                k_pos = torch.arange(start0 + T, device=x.device)
                mask = k_pos[None, :] <= q_pos[:, None]
                out = F.scaled_dot_product_attention(q, k_use, v_use, attn_mask=mask)
            if cache.index >= 0:
                cache.index = start0 + T

        out = out.transpose(1, 2).reshape(B, T, self.q_dim)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.wo(out)


class StandaloneTowerFFN(nn.Module):
    def __init__(self, cfg: StandaloneTowerConfig) -> None:
        super().__init__()
        self.w13 = nn.Linear(cfg.dim, 2 * cfg.intermediate_size, bias=False)
        self.w2 = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(g) * u)


class StandaloneTowerLayer(nn.Module):
    def __init__(self, cfg: StandaloneTowerConfig) -> None:
        super().__init__()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.enorm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.hnorm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.eh_proj = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        self.attention_norm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attention = StandaloneTowerAttention(cfg)
        self.ffn_norm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.feed_forward = StandaloneTowerFFN(cfg)
        self.final_layernorm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        codes: torch.Tensor,
        is_sem: torch.Tensor,
        ctx: Tuple[torch.Tensor, torch.Tensor],
        cache: StandaloneKVCache,
        extra_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e = self.embedding(codes.clamp(0, self.embedding.num_embeddings - 1))
        e = torch.where(is_sem.unsqueeze(-1), e, 0.0)
        if extra_emb is not None:
            e = e + extra_emb
        x = self.eh_proj(torch.cat((self.enorm(e), self.hnorm(hidden)), dim=-1))
        x = x + self.attention(self.attention_norm(x), ctx, cache)
        x = x + self.feed_forward(self.ffn_norm(x))
        return self.final_layernorm(x)


class StandaloneAudioTower(nn.Module):
    def __init__(self, cfg: StandaloneDrama3Config) -> None:
        super().__init__()
        tc = cfg.tower
        self.config = tc
        self.cfg = tc
        tc.backbone_codebooks = tc.vq_backbone_codebooks
        self.sem_start = int(cfg.semantic_start_token_id)
        self.sem_end = int(cfg.semantic_end_token_id)
        self.num_codebooks = int(tc.num_codebooks)
        self.vocab_size = int(tc.vocab_size)
        self.codebook_embeddings = nn.Embedding(self.num_codebooks * self.vocab_size, tc.dim)
        self.shared_layers = nn.ModuleList([StandaloneTowerLayer(tc) for _ in range(tc.shared_enrichment_layers)])
        self.residual_layers = nn.ModuleList([StandaloneTowerLayer(tc) for _ in range(self.num_codebooks - 1)])
        self.heads = nn.ModuleList([nn.Linear(tc.dim, tc.vocab_size, bias=False) for _ in range(self.num_codebooks - 1)])
        self._rot_dim = int(tc.head_dim * tc.rotary_percent)
        self._rope_base = float(tc.rope_base)

    def is_semantic(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens >= self.sem_start) & (tokens <= self.sem_end)

    def embedding_sum(self, frames: torch.Tensor, start_cb: int, end_cb: int, dtype: torch.dtype) -> torch.Tensor:
        if end_cb <= start_cb:
            return torch.zeros((*frames.shape[:-1], self.config.dim), device=frames.device, dtype=dtype)
        offs = torch.arange(start_cb, end_cb, device=frames.device, dtype=torch.long) * self.vocab_size
        idx = frames[..., 1 + start_cb : 1 + end_cb].clamp(0, self.vocab_size - 1) + offs
        return self.codebook_embeddings(idx).sum(dim=-2).to(dtype)

    def embed_backbone(self, frames: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        # frames: [..., 1 + C], text_emb: [..., D]
        # col 0 = sem_start + c0 (embedded by text_emb); col 1 = c0; col 2..10 = c1..c9.
        # vq_backbone_codebooks=1 adds c1 (cb index 1) and scales by 1/sqrt(1 + k_bb).
        is_sem = self.is_semantic(frames[..., 0])
        k_bb = int(self.config.vq_backbone_codebooks)
        if k_bb <= 0:
            return text_emb
        cb_sum = self.embedding_sum(frames, 1, 1 + k_bb, text_emb.dtype)
        scale = 1.0 / math.sqrt(float(1 + k_bb))
        combined = (text_emb + cb_sum) * scale
        return torch.where(is_sem.unsqueeze(-1), combined.to(text_emb.dtype), text_emb)

    def unseen_embeddings(self, prev_frames: torch.Tensor) -> torch.Tensor:
        k_bb = int(self.config.vq_backbone_codebooks)
        return self.embedding_sum(prev_frames, 1 + k_bb, self.num_codebooks, self.codebook_embeddings.weight.dtype)

    def context(self, positions: torch.Tensor, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        half = self._rot_dim // 2
        inv = 1.0 / (self._rope_base ** (torch.arange(0, self._rot_dim, 2, device=device, dtype=torch.float32)[:half] / float(self._rot_dim)))
        pos = positions.to(device=device, dtype=torch.float32)
        if pos.ndim == 1:
            freqs = pos[None, :, None] * inv[None, None, :]  # [1, T, half]
        else:
            freqs = pos.unsqueeze(-1) * inv[None, None, :]   # [B, T, half]
        return freqs.cos().unsqueeze(1).to(dtype), freqs.sin().unsqueeze(1).to(dtype)

    def init_batch_caches(self, batch_size: int, capacity: int, device: torch.device, dtype: torch.dtype) -> List[StandaloneKVCache]:
        pos_shared = torch.zeros((batch_size,), device=device, dtype=torch.long)
        seq_shared = torch.zeros((batch_size,), device=device, dtype=torch.long)
        n_tot = len(self.shared_layers) + len(self.residual_layers)
        caches = []
        for idx in range(n_tot):
            k = torch.zeros((batch_size, self.config.n_local_heads, capacity, self.config.head_dim), device=device, dtype=dtype)
            v = torch.zeros((batch_size, self.config.n_local_heads, capacity, self.config.head_dim), device=device, dtype=dtype)
            caches.append(StandaloneKVCache(k, v, pos_shared, seq_shared, is_first=(idx == 0), is_last=(idx == n_tot - 1)))
        return caches

    def row_caches(self, caches: List[StandaloneKVCache], row_idx: int) -> List[StandaloneKVCache]:
        r = int(row_idx)
        pos_r = caches[0].position[r : r + 1]
        seq_r = caches[0].seqlen[r : r + 1]
        n_tot = len(caches)
        return [
            StandaloneKVCache(c.k[r : r + 1], c.v[r : r + 1], pos_r, seq_r, is_first=(i == 0), is_last=(i == n_tot - 1))
            for i, c in enumerate(caches)
        ]

    def adopt_row(self, caches: List[StandaloneKVCache], own: List[StandaloneKVCache], row_idx: int) -> None:
        return None

    def run(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        prev_frames: torch.Tensor,
        ctx: Tuple[torch.Tensor, torch.Tensor],
        caches: List[StandaloneKVCache],
    ) -> torch.Tensor:
        # Prefill: hidden [1, T, D], labels [T, 1+C] or [B, T, 1+C], prev_frames [T, 1+C] or [B, T, 1+C]
        if labels.ndim == 2:
            labels = labels.unsqueeze(0)
        if prev_frames.ndim == 2:
            prev_frames = prev_frames.unsqueeze(0)
        B, T, _ = hidden.shape
        is_sem = self.is_semantic(labels[:, :, 0])
        unseen = self.unseen_embeddings(prev_frames)
        unseen = torch.where(self.is_semantic(prev_frames[:, :, 0]).unsqueeze(-1), unseen, 0.0)
        h = hidden
        for ti, layer in enumerate(self.shared_layers):
            c = caches[ti]
            c.prepare(T)
            h = layer(h, labels[:, :, 1], is_sem, ctx, c, unseen if ti == 0 else None)
            c.advance(T)
        for ti, layer in enumerate(self.residual_layers):
            c = caches[len(self.shared_layers) + ti]
            c.prepare(T)
            h = layer(h, labels[:, :, 1 + ti], is_sem, ctx, c)
            c.advance(T)
        return h

    def step(
        self,
        main_tok: torch.Tensor,
        hidden: torch.Tensor,
        prev_frame: torch.Tensor,
        caches: List[StandaloneKVCache],
        sample_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        # main_tok: [B], hidden: [B, 1, D], prev_frame: [B, 1+C]
        B = main_tok.shape[0]
        device = hidden.device
        dtype = hidden.dtype
        is_sem = self.is_semantic(main_tok).unsqueeze(1)  # [B, 1]
        c0 = (main_tok - self.sem_start).clamp(0, self.vocab_size - 1).unsqueeze(1)  # [B, 1]

        pos = caches[0].position.unsqueeze(1)  # [B, 1]
        ctx = self.context(pos, 1, device, dtype)

        unseen = self.unseen_embeddings(prev_frame.unsqueeze(1))
        unseen = torch.where(self.is_semantic(prev_frame[:, 0])[:, None, None], unseen, 0.0)

        h = hidden
        for ti, layer in enumerate(self.shared_layers):
            h = layer(h, c0, is_sem, ctx, caches[ti], unseen if ti == 0 else None)

        codes_out = [main_tok, c0[:, 0]]
        prev_c = c0
        for ti, (layer, head) in enumerate(zip(self.residual_layers, self.heads)):
            h = layer(h, prev_c, is_sem, ctx, caches[len(self.shared_layers) + ti])
            cb_logits = head(h[:, 0])
            nxt = sample_fn(cb_logits)  # [B]
            codes_out.append(nxt)
            prev_c = nxt.unsqueeze(1)
        return torch.stack(codes_out, dim=-1)


# ==============================================================================
# Top-Level Standalone Model & Handle
# ==============================================================================


class StandaloneDrama3Model(nn.Module):
    def __init__(self, cfg: StandaloneDrama3Config, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.config = cfg
        self.dtype = dtype
        self.model = StandaloneBackbone(cfg.text)
        self.tower = StandaloneAudioTower(cfg)
        self.audio_head = nn.Linear(cfg.text.hidden_size, 1 + cfg.tower.vocab_size, bias=False)


class StandaloneDrama3Handle:
    """Zero-GPL Apache-2.0 Drama 3 handle drop-in compatible with Say-A fast decoder."""

    is_standalone = True

    def __init__(
        self,
        model: StandaloneDrama3Model,
        config: StandaloneDrama3Config,
        tokenizer: Any,
        line_head_weight: torch.Tensor,
        device: torch.device,
    ) -> None:
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.line_head = (torch.tensor(LINE_HEAD_IDS, dtype=torch.long), line_head_weight)
        self._device = device
        self.repeatable = True
        self._session_lock = threading.RLock()
        self._prefix_kv_cache: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()
        self._prefix_kv_bytes: int = 0
        self.prefix_cache_save_ram: bool = True
        self._persistent_runner: Optional[Dict[str, Any]] = None
        self._model_gen: int = id(self)

    def clear_prefix_cache(self) -> None:
        with self._session_lock:
            self._prefix_kv_cache.clear()
            self._prefix_kv_bytes = 0

    def clear_persistent_runner(self) -> None:
        with self._session_lock:
            runner = self._persistent_runner
            self._persistent_runner = None
            if runner is not None:
                dev = runner.get("device")
                if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
                    try:
                        torch.cuda.synchronize(dev)
                    except Exception:
                        pass
                sp = runner.get("split_stepper")
                if sp is not None and hasattr(sp, "cleanup"):
                    sp.cleanup(release_packet=True)
                sg = runner.get("super_graph")
                if sg is not None and hasattr(sg, "reset"):
                    try:
                        sg.reset()
                    except Exception:
                        pass
                runner.clear()
                # Release local references BEFORE gc.collect() + empty_cache() (Astra B5 fix!)
                del sp, sg, runner
                import gc as _gc
                _gc.collect()
                if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def parts(self):
        layers = list(self.model.model.layers)
        devices = [self._device] * len(layers)
        return layers, devices, self.model.model.norm, self.model.audio_head, self.model.tower

    @contextlib.contextmanager
    def session(self, _rows: int = 0):
        with self._session_lock:
            yield

    def encode_prompt(self, text: str, references=(), history=()):
        from .drama3_prompt import build_prompt
        return build_prompt(self.tokenizer, self.config, text, references=references, history=history)
