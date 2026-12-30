"""Stateful causal streaming adapter for Drama 3 Modded-DAC (`StandaloneDecodeOnlyCodec`).

Follows the standard open-source streaming neural-codec pattern (Kyutai Moshi/Mimi `StreamingModule`
& SGLang-Omni Fish Audio Drama 3 `stateful_decode=true`) while keeping `drama3_codec_standalone.py`
100% byte-frozen in the Core Engine Vault.

Key invariants:
  - Strictly read-only over `StandaloneDecodeOnlyCodec` parameters/submodules (zero monkey-patching).
  - Transactional: `decode_chunk(codes, state)` NEVER mutates `state` in place; it returns
    `(pcm_np, candidate_next_state)` so any GPU OOM leaves committed state N intact for exact
    once-only CPU FP32 recovery via `transfer_state()`.
  - Fixed-shape friendly: right-aligned fixed-capacity KV buffers (`window_size - 1`) and
    zero-initialized initial conv/transpose histories give identical tensor shapes from chunk 0
    onward (minimizing ROCm MIOpen kernel variability).
  - Exact causality: handles arbitrary chunk lengths down to `T = 1` frame, preserves BF16-rounded
    absolute RoPE positions, applies sliding attention `0 <= q - k < window_size` BEFORE evicting
    old keys, and discards uncommitted transpose-conv tails at EOS.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

DAC_HOP_LENGTH = 2048


@dataclass(frozen=True)
class StreamingDacState:
    """Immutable snapshot of all temporal causal histories across the Drama 3 decode-only DAC."""

    offset: int                                 # total committed semantic frames so far
    kv_k: Tuple[Any, ...]                       # per transformer layer: [B, H, window-1, D] (right-aligned)
    kv_v: Tuple[Any, ...]                       # per transformer layer: [B, H, window-1, D] (right-aligned)
    upsample_conv_hist: Tuple[Any, ...]         # per upsample ConvNeXt dwconv: [B, C, left_pad]
    in_conv_hist: Any                           # decoder.model[0] CausalConv1d: [B, 1024, 6]
    block_tconv_prev: Tuple[Any, ...]           # per DecoderBlock CausalConvTranspose1d: [B, in_ch, 1]
    block_res_hists: Tuple[Tuple[Any, ...], ...]  # per DecoderBlock -> per ResidualUnit CausalConv1d(k=7,d=1/3/9)
    out_conv_hist: Any                          # decoder.model[-1] CausalConv1d: [B, 96, 6]


def _apply_pairwise_rope(x: Any, cos: Any, sin: Any) -> Any:
    import torch

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _build_offset_rope(
    offset: int,
    seq_len: int,
    head_dim: int,
    device: Any,
    dtype: Any,
    base: float = 10000.0,
) -> Tuple[Any, Any]:
    """Exact BF16-rounded RoPE tables at absolute positions `offset .. offset + seq_len - 1`."""
    import torch

    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)[:half] / float(head_dim)))
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    cos = freqs.cos().to(torch.bfloat16).to(dtype)[None, None, :, :]
    sin = freqs.sin().to(torch.bfloat16).to(dtype)[None, None, :, :]
    return cos, sin


def _step_causal_conv1d(mod: Any, x: Any, hist: Any) -> Tuple[Any, Any]:
    """Run stride-1 `_CausalConv1d` incrementally without re-applying initial left-padding."""
    import torch

    p_l = int(mod._left_pad)
    if p_l <= 0:
        return mod.conv(x), hist
    x_in = torch.cat((hist, x), dim=-1)
    y = mod.conv(x_in)
    next_hist = x_in[..., -p_l:].contiguous()
    return y, next_hist


def _step_causal_conv_transpose1d(mod: Any, x: Any, prev_x: Any) -> Tuple[Any, Any]:
    """Run `_CausalConvTranspose1d(k=2s, s=s)` incrementally via 1-frame input prepend (exact bias!)."""
    import torch

    trim = int(mod._trim)
    if trim <= 0:
        return mod.conv(x), prev_x
    stride = int(mod.conv.stride[0])
    x_in = torch.cat((prev_x, x), dim=-1)
    y_full = mod(x_in)
    y = y_full[..., stride:]
    next_prev = x[..., -1:].contiguous()
    return y, next_prev


class StreamingCausalDac:
    """Topology-verified stateful causal runner driving frozen `StandaloneDecodeOnlyCodec` submodules."""

    def __init__(self, dec_mod: Any) -> None:
        self._dec_mod = dec_mod
        self._validate_topology(dec_mod)
        pm = dec_mod.post_module
        self.n_transformer_layers: int = len(pm.layers)
        self.dim: int = int(pm.dim)
        self.head_dim: int = int(pm.head_dim)
        self.n_head: int = self.dim // self.head_dim
        self.window_size: int = int(pm.window_size)
        self.kv_hist_len: int = max(0, self.window_size - 1) if self.window_size > 0 else 0

    @classmethod
    def supports(cls, dec_mod: Any) -> bool:
        try:
            cls._validate_topology(dec_mod)
            return True
        except Exception:
            return False

    @staticmethod
    def _validate_topology(dec_mod: Any) -> None:
        if dec_mod is None:
            raise ValueError("decode_codec is None")
        for attr in ("sem_codebooks", "res_codebooks", "post_module", "upsample", "decoder"):
            if not hasattr(dec_mod, attr) or getattr(dec_mod, attr) is None:
                raise ValueError(f"Unsupported decode codec topology: missing {attr}")
        pm = dec_mod.post_module
        if int(getattr(pm, "window_size", 0)) <= 0 or not hasattr(pm, "layers") or len(pm.layers) == 0:
            raise ValueError("post_module must have causal sliding window_size > 0")
        for st in dec_mod.upsample:
            if len(st) != 2:
                raise ValueError("Unexpected upsample stage length")
            tconv, cnx = st[0], st[1]
            if int(getattr(tconv, "_trim", -1)) != 0:
                raise ValueError("Expected zero-overlap upsample ConvTranspose1d (k=2, s=2)")
            if int(getattr(cnx.dwconv, "_stride", 0)) != 1:
                raise ValueError("Expected stride-1 ConvNeXt dwconv")
        seq = dec_mod.decoder.model
        if len(seq) < 4:
            raise ValueError("Unexpected decoder.model length")
        if int(getattr(seq[0], "_stride", 0)) != 1 or int(getattr(seq[-1], "_stride", 0)) != 1:
            raise ValueError("Expected stride-1 decoder input/output CausalConv1d")
        for blk in seq[1:-2]:
            bseq = blk.block
            if len(bseq) != 5:
                raise ValueError("Unexpected DecoderBlock structure")
            tconv = bseq[1]
            if int(getattr(tconv, "_trim", -1)) != int(tconv.conv.stride[0]):
                raise ValueError("Expected k=2*stride DecoderBlock CausalConvTranspose1d")
            for ru in bseq[2:]:
                if int(getattr(ru.block[1], "_stride", 0)) != 1 or int(getattr(ru.block[3], "_stride", 0)) != 1:
                    raise ValueError("Expected stride-1 ResidualUnit convolutions")
                if int(getattr(ru.block[3], "_left_pad", -1)) != 0:
                    raise ValueError("Expected kernel_size=1 second ResidualUnit convolution")

    def initial_state(self, device: Any, dtype: Any, *, batch_size: int = 1) -> StreamingDacState:
        """Allocate zero-initialized causal histories (exact equivalence to t=0 left zero-padding)."""
        import torch

        B = int(batch_size)
        dev = torch.device(device)
        dt = dtype
        kv_k = tuple(
            torch.zeros((B, self.n_head, self.kv_hist_len, self.head_dim), device=dev, dtype=dt)
            for _ in range(self.n_transformer_layers)
        )
        kv_v = tuple(
            torch.zeros((B, self.n_head, self.kv_hist_len, self.head_dim), device=dev, dtype=dt)
            for _ in range(self.n_transformer_layers)
        )
        upsample_hist = tuple(
            torch.zeros((B, int(st[1].dwconv.conv.in_channels), int(st[1].dwconv._left_pad)), device=dev, dtype=dt)
            for st in self._dec_mod.upsample
        )
        seq = self._dec_mod.decoder.model
        in_conv = seq[0]
        in_conv_hist = torch.zeros((B, int(in_conv.conv.in_channels), int(in_conv._left_pad)), device=dev, dtype=dt)

        block_tconv_prev: List[Any] = []
        block_res_hists: List[Tuple[Any, ...]] = []
        for blk in seq[1:-2]:
            bseq = blk.block
            tconv = bseq[1]
            block_tconv_prev.append(torch.zeros((B, int(tconv.conv.in_channels), 1), device=dev, dtype=dt))
            ru_hs = tuple(
                torch.zeros(
                    (B, int(ru.block[1].conv.in_channels), int(ru.block[1]._left_pad)),
                    device=dev,
                    dtype=dt,
                )
                for ru in bseq[2:]
            )
            block_res_hists.append(ru_hs)

        out_conv = seq[-1]
        out_conv_hist = torch.zeros((B, int(out_conv.conv.in_channels), int(out_conv._left_pad)), device=dev, dtype=dt)

        return StreamingDacState(
            offset=0,
            kv_k=kv_k,
            kv_v=kv_v,
            upsample_conv_hist=upsample_hist,
            in_conv_hist=in_conv_hist,
            block_tconv_prev=tuple(block_tconv_prev),
            block_res_hists=tuple(block_res_hists),
            out_conv_hist=out_conv_hist,
        )

    @staticmethod
    def transfer_state(state: StreamingDacState, device: Any, dtype: Any) -> StreamingDacState:
        """Migrate committed causal state cleanly across devices/dtypes (e.g. GPU FP16 -> CPU FP32 OOM recovery)."""
        import torch

        dev = torch.device(device)

        def _mv(t: Any) -> Any:
            return t.detach().to(device=dev, dtype=dtype).contiguous()

        return StreamingDacState(
            offset=state.offset,
            kv_k=tuple(_mv(t) for t in state.kv_k),
            kv_v=tuple(_mv(t) for t in state.kv_v),
            upsample_conv_hist=tuple(_mv(t) for t in state.upsample_conv_hist),
            in_conv_hist=_mv(state.in_conv_hist),
            block_tconv_prev=tuple(_mv(t) for t in state.block_tconv_prev),
            block_res_hists=tuple(tuple(_mv(t) for t in blk_h) for blk_h in state.block_res_hists),
            out_conv_hist=_mv(state.out_conv_hist),
        )

    def decode_chunk(
        self,
        codes_np: np.ndarray,
        state: Optional[StreamingDacState],
        *,
        device: Any,
        dac_fp16: bool,
        pad_to_frames: int = 0,
    ) -> Tuple[np.ndarray, StreamingDacState]:
        """Transactionally decode one `[10, T]` semantic chunk without mutating `state`.

        When `pad_to_frames > real_t` (used ONLY on final partial flush for ROCm fixed-shape MIOpen),
        pads right with zeros, crops audio to `real_t * 2048`, and advances state only by `real_t`
        (callers discard final state on flush anyway).
        """
        import torch
        import torch.nn.functional as F

        dev = torch.device(device)
        target_dt = torch.float16 if (dac_fp16 and dev.type == "cuda") else torch.float32
        cur_state = self.initial_state(dev, target_dt, batch_size=1) if state is None else state

        sub = torch.from_numpy(np.ascontiguousarray(codes_np, dtype=np.int64)).unsqueeze(0).to(dev)
        real_t = int(sub.shape[-1])
        if real_t <= 0:
            return np.zeros((0,), dtype=np.float32), cur_state

        padded = bool(pad_to_frames and int(pad_to_frames) > real_t and dev.type == "cuda")
        sub_in = F.pad(sub, (0, int(pad_to_frames) - real_t)) if padded else sub
        T = int(sub_in.shape[-1])

        try:
            with torch.inference_mode():
                dec_mod = self._dec_mod
                # 1) Codebooks + out_proj (exact accumulation order of StandaloneDecodeOnlyCodec.decode)
                z_sem = None
                for i, qd in enumerate(dec_mod.sem_codebooks):
                    cb = qd["codebook"]
                    idx = sub_in[:, i].long().clamp(0, cb.num_embeddings - 1)
                    part = qd["out_proj"](cb(idx).transpose(1, 2))
                    z_sem = part if z_sem is None else (z_sem + part)
                z_res = None
                for i, qd in enumerate(dec_mod.res_codebooks):
                    cb = qd["codebook"]
                    idx = sub_in[:, 1 + i].long().clamp(0, cb.num_embeddings - 1)
                    part = qd["out_proj"](cb(idx).transpose(1, 2))
                    z_res = part if z_res is None else (z_res + part)
                z = (z_sem + z_res).to(target_dt)

                # 2) Causal sliding-window Transformer (`post_module`) with right-aligned fixed KV buffer
                pm = dec_mod.post_module
                xt = z.transpose(1, 2)  # [1, T, 1024]
                b = int(xt.shape[0])
                offset = int(cur_state.offset)
                hist_len = self.kv_hist_len
                valid_hist = min(offset, hist_len)

                cos, sin = _build_offset_rope(offset, T, self.head_dim, dev, target_dt)
                # Build exact rectangular causal sliding mask [T, hist_len + T]
                q_pos = torch.arange(offset, offset + T, device=dev, dtype=torch.long)[:, None]
                k_hist_slots = torch.arange(hist_len, device=dev, dtype=torch.long)
                k_hist_pos = offset - (hist_len - k_hist_slots)
                k_hist_valid = k_hist_slots >= (hist_len - valid_hist)
                k_new_pos = torch.arange(offset, offset + T, device=dev, dtype=torch.long)
                k_new_valid = torch.ones((T,), device=dev, dtype=torch.bool)
                k_pos = torch.cat((k_hist_pos, k_new_pos), dim=0)[None, :]
                k_valid = torch.cat((k_hist_valid, k_new_valid), dim=0)[None, :]
                diff = q_pos - k_pos
                attn_mask = k_valid & (diff >= 0) & (diff < self.window_size)

                next_kv_k: List[Any] = []
                next_kv_v: List[Any] = []
                for li, layer in enumerate(pm.layers):
                    h_norm = layer.attention_norm(xt)
                    qkv = layer.attention.wqkv(h_norm)
                    q, k, v = qkv.split(self.dim, dim=-1)
                    q = q.view(b, T, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(b, T, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(b, T, self.n_head, self.head_dim).transpose(1, 2)
                    q = _apply_pairwise_rope(q, cos, sin)
                    k = _apply_pairwise_rope(k, cos, sin)

                    # Attend over full [prev_hist, new_chunk] BEFORE evicting oldest keys!
                    k_all = torch.cat((cur_state.kv_k[li], k), dim=2) if hist_len > 0 else k
                    v_all = torch.cat((cur_state.kv_v[li], v), dim=2) if hist_len > 0 else v
                    y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
                    xt = xt + layer.attention_layer_scale(layer.attention.wo(y.transpose(1, 2).reshape(b, T, self.dim)))
                    xt = xt + layer.ffn_layer_scale(layer.feed_forward(layer.ffn_norm(xt)))

                    if hist_len > 0:
                        next_kv_k.append(k_all[:, :, -hist_len:, :].contiguous())
                        next_kv_v.append(v_all[:, :, -hist_len:, :].contiguous())
                    else:
                        next_kv_k.append(cur_state.kv_k[li])
                        next_kv_v.append(cur_state.kv_v[li])

                z = pm.norm(xt).transpose(1, 2)

                # 3) Quantizer upsample stages (ConvTranspose1d k=2,s=2 zero-overlap + ConvNeXt dwconv)
                next_up_hists: List[Any] = []
                for si, stage in enumerate(dec_mod.upsample):
                    tconv, cnx = stage[0], stage[1]
                    z = tconv(z)
                    y_dw, next_dw_h = _step_causal_conv1d(cnx.dwconv, z, cur_state.upsample_conv_hist[si])
                    next_up_hists.append(next_dw_h)
                    y_c = cnx.norm(y_dw.transpose(1, 2))
                    y_c = cnx.pwconv2(F.gelu(cnx.pwconv1(y_c))) * cnx.gamma
                    z = z + y_c.transpose(1, 2)

                # 4) Decoder sequential: in_conv -> 4x DecoderBlock -> Snake -> out_conv -> tanh
                seq = dec_mod.decoder.model
                z, next_in_hist = _step_causal_conv1d(seq[0], z, cur_state.in_conv_hist)

                next_blk_tprev: List[Any] = []
                next_blk_rhists: List[Tuple[Any, ...]] = []
                for bi, blk in enumerate(seq[1:-2]):
                    bseq = blk.block
                    z = bseq[0](z)  # _Snake1d (pointwise)
                    z, next_tp = _step_causal_conv_transpose1d(bseq[1], z, cur_state.block_tconv_prev[bi])
                    next_blk_tprev.append(next_tp)
                    ru_hs: List[Any] = []
                    for ri, ru in enumerate(bseq[2:]):
                        r_in = ru.block[0](z)  # _Snake1d
                        r_c1, next_rh = _step_causal_conv1d(ru.block[1], r_in, cur_state.block_res_hists[bi][ri])
                        ru_hs.append(next_rh)
                        r_c2 = ru.block[3](ru.block[2](r_c1))  # _Snake1d -> k=1 conv
                        z = z + r_c2
                    next_blk_rhists.append(tuple(ru_hs))

                z = seq[-2](z)  # _Snake1d
                z, next_out_hist = _step_causal_conv1d(seq[-1], z, cur_state.out_conv_hist)
                wav = torch.tanh(z)[:, 0]
                if padded:
                    wav = wav[:, : real_t * DAC_HOP_LENGTH]
                out_np = np.ascontiguousarray(wav[0].float().cpu().numpy().reshape(-1), dtype=np.float32)

                next_state = StreamingDacState(
                    offset=offset + real_t,
                    kv_k=tuple(next_kv_k),
                    kv_v=tuple(next_kv_v),
                    upsample_conv_hist=tuple(next_up_hists),
                    in_conv_hist=next_in_hist,
                    block_tconv_prev=tuple(next_blk_tprev),
                    block_res_hists=tuple(next_blk_rhists),
                    out_conv_hist=next_out_hist,
                )
                return out_np, next_state
        finally:
            del sub_in, sub
