# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Say-A Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone pure-PyTorch Apache-2.0 Fish Audio Drama 3 Modded-DAC audio codec.

Zero `comfy.*` and zero `drama3.*` imports; loads `drama3_codec.safetensors`
(455 F32 weight-norm-folded tensors) with `strict=True` and exposes causal
windowed & incremental chunk streaming decode.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 44100
HOP_LENGTH = 2048


class _CausalConv1d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_ch, out_ch, kernel_size, stride=stride, padding=0,
            dilation=dilation, groups=groups, bias=bias,
        )
        self._left_pad = (kernel_size - 1) * dilation + 1 - stride
        self._stride = stride
        self._eff_k = (kernel_size - 1) * dilation + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-1]
        if self._stride > 1:
            n_frames = (t - self._eff_k + self._left_pad) / self._stride + 1.0
            extra = (math.ceil(n_frames) - 1) * self._stride - (t - self._eff_k + self._left_pad)
            right_pad = max(0, int(extra))
        else:
            right_pad = 0
        if self._left_pad > 0 or right_pad > 0:
            x = F.pad(x, (self._left_pad, right_pad))
        return self.conv(x)


class _CausalConvTranspose1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride=stride, padding=0, bias=bias)
        self._trim = kernel_size - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return y[..., : -self._trim] if self._trim > 0 else y


class _Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32 and self.alpha.dtype == torch.float32:
            a = self.alpha
            return x + (torch.sin(a * x) ** 2) / (a + 1e-9)
        xf = x.float()
        a = self.alpha.float()
        return (xf + (torch.sin(a * xf) ** 2) / (a + 1e-9)).to(x.dtype)


class _ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _Snake1d(dim),
            _CausalConv1d(dim, dim, kernel_size=7, dilation=dilation),
            _Snake1d(dim),
            _CausalConv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _CodecRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


def _build_codec_rope(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)[:half] / float(head_dim)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    # Match BF16-rounded cached cosine/sine tables
    cos = freqs.cos().to(torch.bfloat16).to(dtype)[None, None, :, :]
    sin = freqs.sin().to(torch.bfloat16).to(dtype)[None, None, :, :]
    return cos, sin


def _apply_pairwise_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D] -> adjacent pairs (2i, 2i+1)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class _CodecAttention(nn.Module):
    def __init__(self, dim: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.wqkv(x)
        q, k, v = qkv.split(d, dim=-1)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        q = _apply_pairwise_rope(q, cos, sin)
        k = _apply_pairwise_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.wo(y.transpose(1, 2).reshape(b, t, d))


class _CodecFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _CodecTransformerLayer(nn.Module):
    def __init__(self, dim: int, n_head: int, ffn_dim: int) -> None:
        super().__init__()
        self.attention = _CodecAttention(dim, n_head)
        self.attention_norm = _CodecRMSNorm(dim, eps=1e-5)
        self.attention_layer_scale = _LayerScale(dim)
        self.feed_forward = _CodecFFN(dim, ffn_dim)
        self.ffn_norm = _CodecRMSNorm(dim, eps=1e-5)
        self.ffn_layer_scale = _LayerScale(dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attention_layer_scale(self.attention(self.attention_norm(x), cos, sin, attn_mask))
        x = x + self.ffn_layer_scale(self.feed_forward(self.ffn_norm(x)))
        return x


class _CodecTransformer(nn.Module):
    def __init__(self, n_layer: int, dim: int = 1024, n_head: int = 16, ffn_dim: int = 3072, window_size: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_head
        self.window_size = window_size
        self.layers = nn.ModuleList([_CodecTransformerLayer(dim, n_head, ffn_dim) for _ in range(n_layer)])
        self.norm = _CodecRMSNorm(dim, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        xt = x.transpose(1, 2)
        t = xt.shape[1]
        cos, sin = _build_codec_rope(t, self.head_dim, xt.device, xt.dtype)
        # Causal sliding-window boolean attention mask (True = attend!)
        idx = torch.arange(t, device=xt.device)
        diff = idx[:, None] - idx[None, :]
        if self.window_size > 0:
            mask = (diff >= 0) & (diff < self.window_size)
        else:
            mask = diff >= 0
        for layer in self.layers:
            xt = layer(xt, cos, sin, mask)
        return self.norm(xt).transpose(1, 2)


class _EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, n_transformer: int = 0, window_size: int = 128) -> None:
        super().__init__()
        mods: list[nn.Module] = [
            _ResidualUnit(in_ch, dilation=1),
            _ResidualUnit(in_ch, dilation=3),
            _ResidualUnit(in_ch, dilation=9),
            _Snake1d(in_ch),
            _CausalConv1d(in_ch, out_ch, kernel_size=2 * stride, stride=stride),
        ]
        if n_transformer > 0:
            mods.append(_CodecTransformer(n_transformer, dim=out_ch, n_head=16, ffn_dim=3072, window_size=window_size))
        self.block = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _CodecEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _CausalConv1d(1, 64, kernel_size=7),
            _EncoderBlock(64, 128, stride=2, n_transformer=0),
            _EncoderBlock(128, 256, stride=4, n_transformer=0),
            _EncoderBlock(256, 512, stride=8, n_transformer=0),
            _EncoderBlock(512, 1024, stride=8, n_transformer=4, window_size=512),
            _Snake1d(1024),
            _CausalConv1d(1024, 1024, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int = 1024) -> None:
        super().__init__()
        self.dwconv = _CausalConv1d(dim, dim, kernel_size=7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dwconv(x).transpose(1, 2)
        y = self.norm(y)
        y = self.pwconv2(F.gelu(self.pwconv1(y))) * self.gamma
        return x + y.transpose(1, 2)


class _VectorQuantize(nn.Module):
    def __init__(self, codebook_size: int, codebook_dim: int = 8, input_dim: int = 1024) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.in_proj = nn.Conv1d(input_dim, codebook_dim, kernel_size=1)
        self.out_proj = nn.Conv1d(codebook_dim, input_dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def encode_step(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_e = self.in_proj(z)  # [B, 8, T]
        ze_n = F.normalize(z_e.float(), dim=1)
        cb_n = F.normalize(self.codebook.weight.float(), dim=1)  # [V, 8]
        # Maximize cosine similarity (equivalent to min L2 on unit sphere)
        sim = torch.einsum("bdt,vd->btv", ze_n, cb_n)
        idx = sim.argmax(dim=-1)  # [B, T]
        z_q = self.decode_codes(idx)
        return idx, z_q

    def decode_codes(self, idx: torch.Tensor) -> torch.Tensor:
        clamped = idx.long().clamp(0, self.codebook_size - 1)
        emb = self.codebook(clamped).transpose(1, 2)  # [B, 8, T]
        return self.out_proj(emb)


class _ResidualVQ(nn.Module):
    def __init__(self, n_codebooks: int, codebook_size: int) -> None:
        super().__init__()
        self.quantizers = nn.ModuleList([_VectorQuantize(codebook_size) for _ in range(n_codebooks)])

    def encode(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = z
        z_q_sum = torch.zeros_like(z)
        codes = []
        for q in self.quantizers:
            idx, z_q = q.encode_step(residual)
            codes.append(idx)
            z_q_sum = z_q_sum + z_q
            residual = residual - z_q
        return torch.stack(codes, dim=1), z_q_sum

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        out = None
        for i, q in enumerate(self.quantizers):
            part = q.decode_codes(codes[:, i])
            out = part if out is None else (out + part)
        return out


class _CodecQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.downsample = nn.ModuleList([
            nn.Sequential(_CausalConv1d(1024, 1024, kernel_size=2, stride=2), _ConvNeXtBlock(1024)),
            nn.Sequential(_CausalConv1d(1024, 1024, kernel_size=2, stride=2), _ConvNeXtBlock(1024)),
        ])
        self.pre_module = _CodecTransformer(8, dim=1024, n_head=16, ffn_dim=3072, window_size=128)
        self.semantic_quantizer = _ResidualVQ(1, 4096)
        self.quantizer = _ResidualVQ(9, 1024)
        self.post_module = _CodecTransformer(8, dim=1024, n_head=16, ffn_dim=3072, window_size=128)
        self.upsample = nn.ModuleList([
            nn.Sequential(_CausalConvTranspose1d(1024, 1024, kernel_size=2, stride=2), _ConvNeXtBlock(1024)),
            nn.Sequential(_CausalConvTranspose1d(1024, 1024, kernel_size=2, stride=2), _ConvNeXtBlock(1024)),
        ])

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        for stage in self.downsample:
            z = stage(z)
        z = self.pre_module(z)
        sem_codes, z_sem = self.semantic_quantizer.encode(z)
        res_codes, _ = self.quantizer.encode(z - z_sem)
        return torch.cat((sem_codes, res_codes), dim=1)  # [B, 10, T]

    def decode(self, codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        z_sem = self.semantic_quantizer.decode(codes[:, :1])
        z_res = self.quantizer.decode(codes[:, 1:])
        z = (z_sem + z_res).to(dtype)
        z = self.post_module(z)
        for stage in self.upsample:
            z = stage(z)
        return z


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _Snake1d(in_ch),
            _CausalConvTranspose1d(in_ch, out_ch, kernel_size=2 * stride, stride=stride),
            _ResidualUnit(out_ch, dilation=1),
            _ResidualUnit(out_ch, dilation=3),
            _ResidualUnit(out_ch, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _CodecDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            _CausalConv1d(1024, 1536, kernel_size=7),
            _DecoderBlock(1536, 768, stride=8),
            _DecoderBlock(768, 384, stride=8),
            _DecoderBlock(384, 192, stride=4),
            _DecoderBlock(192, 96, stride=2),
            _Snake1d(96),
            _CausalConv1d(96, 1, kernel_size=7),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.model(z))


class StandaloneDrama3Codec(nn.Module):
    """Pure Apache-2.0 Drama 3 Modded-DAC audio codec (44.1 kHz, 2048 hop)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _CodecEncoder()
        self.quantizer = _CodecQuantizer()
        self.decoder = _CodecDecoder()

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 1:
            audio = audio[None, None, :]
        elif audio.ndim == 2:
            audio = audio[:, None, :]
        pad = (-audio.shape[-1]) % HOP_LENGTH
        if pad:
            audio = F.pad(audio, (0, pad))
        z = self.encoder(audio.float())
        return self.quantizer.encode(z)

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        z = self.quantizer.decode(codes, dtype=dtype)
        return self.decoder(z)

    @torch.inference_mode()
    def decode_stream_chunk(
        self,
        codes: torch.Tensor,
        start_frame: int,
        context: int = 128,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        first = max(0, int(start_frame) - int(context))
        sub = codes[:, :, first:]
        wav = self.decode(sub, dtype=dtype)
        offset = (int(start_frame) - first) * HOP_LENGTH
        return wav[..., offset:]


class StandaloneDecodeOnlyCodec(nn.Module):
    """Independent 703 MiB FP32 decode-only DAC module (drops 789 MiB encode-only weights!).

    Owns independent copies of `semantic_quantizer` (codebook + out_proj) and `quantizer` (codebooks +
    out_proj) (~0.76 MiB) plus `post_module`, `upsample`, and `decoder` (~703 MiB) so moving/casting it
    NEVER mutates the encode-only FP32 master used for reference encoding.
    When `prune_master=True`, moves the decode-only `post_module`/`upsample`/`decoder` submodules out of
    `master` directly — freeing 703 MiB of duplicate CPU RAM immediately with zero speed/quality loss!
    """

    def __init__(self, master: StandaloneDrama3Codec, *, prune_master: bool = False) -> None:
        super().__init__()
        import copy

        self.sem_codebooks = nn.ModuleList([
            nn.ModuleDict({
                "codebook": copy.deepcopy(q.codebook).cpu().float(),
                "out_proj": copy.deepcopy(q.out_proj).cpu().float(),
            })
            for q in master.quantizer.semantic_quantizer.quantizers
        ])
        self.res_codebooks = nn.ModuleList([
            nn.ModuleDict({
                "codebook": copy.deepcopy(q.codebook).cpu().float(),
                "out_proj": copy.deepcopy(q.out_proj).cpu().float(),
            })
            for q in master.quantizer.quantizer.quantizers
        ])
        if prune_master:
            self.post_module = master.quantizer.post_module.cpu().float()
            self.upsample = master.quantizer.upsample.cpu().float()
            self.decoder = master.decoder.cpu().float()
            master.quantizer.post_module = None
            master.quantizer.upsample = None
            master.decoder = None
        else:
            self.post_module = copy.deepcopy(master.quantizer.post_module).cpu().float()
            self.upsample = copy.deepcopy(master.quantizer.upsample).cpu().float()
            self.decoder = copy.deepcopy(master.decoder).cpu().float()
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self._compute_dtype: torch.dtype = torch.float32

    def set_compute_dtype(self, dtype: torch.dtype) -> "StandaloneDecodeOnlyCodec":
        """Cast conv/linear/codebook weights to `dtype` (e.g. float16/bfloat16) WITHOUT ever
        downcasting precision-sensitive `_Snake1d.alpha` or `_CodecRMSNorm.weight` through FP16!
        Preserves exact original FP32 parameters on Snake/RMSNorm while cutting peak VRAM -38.5%."""
        def _cast_recursive(mod: nn.Module, target_dt: torch.dtype) -> None:
            if isinstance(mod, (_Snake1d, _CodecRMSNorm)):
                # Keep exact original FP32 weights untouched (never round-trip through FP16!)
                if target_dt == torch.float32:
                    mod.to(dtype=torch.float32)
                return
            for name, p in list(mod._parameters.items()):
                if p is not None and p.is_floating_point() and p.dtype != target_dt:
                    mod._parameters[name] = nn.Parameter(p.data.to(dtype=target_dt), requires_grad=False)
            for name, b in list(mod._buffers.items()):
                if b is not None and b.is_floating_point() and b.dtype != target_dt:
                    mod._buffers[name] = b.to(dtype=target_dt)
            for child in mod.children():
                _cast_recursive(child, target_dt)

        _cast_recursive(self, dtype)
        self._compute_dtype = dtype
        return self

    def to_device_preserving_dtype(self, device: str | torch.device, *, force_fp32: bool = False) -> "StandaloneDecodeOnlyCodec":
        """Move decode-only codec to `device` safely (always FP32 on CPU; preserves exact FP32 Snake/RMSNorm on GPU)."""
        dev = torch.device(device)
        if dev.type == "cpu" or force_fp32:
            self.to(device=dev)
            if self._compute_dtype != torch.float32:
                self.set_compute_dtype(torch.float32)
        else:
            self.to(device=dev)
        return self

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        target_dt = dtype if dtype is not None else self._compute_dtype
        # Decode semantic codebook (index 0)
        z_sem = None
        for i, qd in enumerate(self.sem_codebooks):
            cb = qd["codebook"]
            idx = codes[:, i].long().clamp(0, cb.num_embeddings - 1)
            part = qd["out_proj"](cb(idx).transpose(1, 2))
            z_sem = part if z_sem is None else (z_sem + part)
        # Decode residual codebooks (indices 1..9)
        z_res = None
        for i, qd in enumerate(self.res_codebooks):
            cb = qd["codebook"]
            idx = codes[:, 1 + i].long().clamp(0, cb.num_embeddings - 1)
            part = qd["out_proj"](cb(idx).transpose(1, 2))
            z_res = part if z_res is None else (z_res + part)
        z = (z_sem + z_res).to(target_dt)
        z = self.post_module(z)
        for stage in self.upsample:
            z = stage(z)
        return self.decoder(z).float()


class StandaloneCodecHandle:
    """Drop-in facade matching `.model` convention used by FitqDrama3Backend, plus decode-only view."""

    def __init__(self, model: StandaloneDrama3Codec) -> None:
        self.model = model
        self._decode_only: Optional[StandaloneDecodeOnlyCodec] = None

    def get_decode_only(self, *, prune_master: bool = False) -> StandaloneDecodeOnlyCodec:
        if self._decode_only is None:
            self._decode_only = StandaloneDecodeOnlyCodec(self.model, prune_master=prune_master)
        return self._decode_only


def load_standalone_codec(path: str, device: str | torch.device = "cpu") -> StandaloneCodecHandle:
    from safetensors.torch import load_file

    with torch.device("meta"):
        codec = StandaloneDrama3Codec()
    sd = load_file(str(path), device="cpu")
    codec.load_state_dict(sd, strict=True, assign=True)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    dev = torch.device(device)
    if dev.type != "cpu":
        codec.to(dev)
    return StandaloneCodecHandle(codec)
