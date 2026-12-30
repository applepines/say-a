"""Drama 3 prefill paths (batched shared-prefix, 64-aligned CPU prefix cache, standard per-row)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..drama3_standalone import RAS_WINDOW, StandaloneLinearKV as LinearKV
from .prefix import PrefixCacheStore, make_prefix_key


@dataclass(frozen=True)
class PrefillOutcome:
    prefix_cache_hit: bool
    prefix_cache_len: int


def _estimate_prefix_snapshot_bytes(
    prefix_cpu: torch.Tensor,
    own: Sequence[Any],
    own_tower: Sequence[Any],
    aligned_prefix: int,
    h_prefix_last: torch.Tensor,
    prefix_last: torch.Tensor,
) -> int:
    total = int(prefix_cpu.numel() * prefix_cpu.element_size())
    for c_src in own:
        if isinstance(c_src, LinearKV):
            total += int(c_src.conv_state.numel() * c_src.conv_state.element_size())
            total += int(c_src.ssm_state.numel() * 4)
        else:
            total += int(c_src.k[:, :, :aligned_prefix, :].numel() * c_src.k.element_size())
            total += int(c_src.v[:, :, :aligned_prefix, :].numel() * c_src.v.element_size())
    for tc_src in own_tower:
        total += int(tc_src.k[:, :, : aligned_prefix - 1, :].numel() * tc_src.k.element_size())
        total += int(tc_src.v[:, :, : aligned_prefix - 1, :].numel() * tc_src.v.element_size())
    total += int(
        h_prefix_last.numel() * h_prefix_last.element_size()
        + prefix_last.numel() * prefix_last.element_size()
    )
    return total


def _snapshot_prefix_to_cpu(
    prefix_cpu: torch.Tensor,
    own: Sequence[Any],
    own_tower: Sequence[Any],
    aligned_prefix: int,
    h_prefix_last: torch.Tensor,
    prefix_last: torch.Tensor,
) -> Tuple[Dict[str, Any], int]:
    bb_snap = []
    tw_snap = []
    snap_bytes = int(prefix_cpu.numel() * prefix_cpu.element_size())
    for c_src in own:
        if isinstance(c_src, LinearKV):
            cs = c_src.conv_state.detach().to("cpu").contiguous().clone()
            ss = c_src.ssm_state.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            bb_snap.append((cs, ss))
            snap_bytes += int(cs.numel() * cs.element_size() + ss.numel() * ss.element_size())
        else:
            ks = c_src.k[:, :, :aligned_prefix, :].detach().to("cpu").contiguous().clone()
            vs = c_src.v[:, :, :aligned_prefix, :].detach().to("cpu").contiguous().clone()
            bb_snap.append((ks, vs))
            snap_bytes += int(ks.numel() * ks.element_size() + vs.numel() * vs.element_size())
    for tc_src in own_tower:
        tk = tc_src.k[:, :, : aligned_prefix - 1, :].detach().to("cpu").contiguous().clone()
        tv = tc_src.v[:, :, : aligned_prefix - 1, :].detach().to("cpu").contiguous().clone()
        tw_snap.append((tk, tv))
        snap_bytes += int(tk.numel() * tk.element_size() + tv.numel() * tv.element_size())
    h_last_cpu = h_prefix_last.detach().to("cpu").contiguous().clone()
    p_last_cpu = prefix_last.detach().to("cpu").contiguous().clone()
    snap_bytes += int(
        h_last_cpu.numel() * h_last_cpu.element_size() + p_last_cpu.numel() * p_last_cpu.element_size()
    )
    payload = {
        "bb_caches": bb_snap,
        "tw_caches": tw_snap,
        "h_prefix_last": h_last_cpu,
        "prefix_last": p_last_cpu,
    }
    return payload, snap_bytes


def run_prefill(
    *,
    drama3: Any,
    run_prompts: Sequence[torch.Tensor],
    backbone: Any,
    layers: Sequence[Any],
    devices: Sequence[Any],
    norm: Any,
    tower: Any,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    caches: Sequence[Any],
    side: Any,
    tower_caches: Sequence[Any],
    kv_cache_first: Any,
    lin_cache_first: Any,
    tower_kv_first: Any,
    lin_ctl: torch.Tensor,
    state: Dict[str, torch.Tensor],
    device: Any,
    dtype: Any,
    capacity: int,
    codebooks: int,
    active_guidance: float,
    prefix_store: Optional[PrefixCacheStore] = None,
) -> PrefillOutcome:
    """Populate backbone & tower caches + step-0 hidden/frame/history from `run_prompts`."""
    B = len(run_prompts)

    # Path 1: Shared-Prefix Batched Prefill (ONLY when B > 1 genuinely shares a substantial
    # prefix >= 64 rows AND ragged length delta `max_rem <= 32`; otherwise parallel per-row
    # prefill in Path 3 avoids O(max_rem) token-by-token loops and 60 MiB/row DeltaNet snapshots!)
    common_len = 0
    max_rem_est = 0
    if B > 1:
        min_len = min(len(p) for p in run_prompts)
        max_len = max(len(p) for p in run_prompts)
        max_rem_est = max_len - min_len + 1
        if min_len >= 72 and max_rem_est <= 32:
            p0_cpu = run_prompts[0]
            lcp = min_len - 8
            for raw_p in run_prompts[1:]:
                diff = (raw_p[:lcp] != p0_cpu[:lcp]).any(dim=-1)
                if diff.any():
                    lcp = int(diff.nonzero(as_tuple=False)[0].item())
                if lcp < 64:
                    lcp = 0
                    break
            common_len = lcp

    if common_len >= 64 and max_rem_est <= 32:
        p_gpus = [raw_p.to(device) for raw_p in run_prompts]
        prefix_gpu = p_gpus[0][:common_len]
        own0 = backbone.row_caches(caches, 0, side)
        own0_tower = tower.row_caches(tower_caches, 0)
        h_prefix = norm(backbone.run_layers(embed_fn(prefix_gpu)[None], own0, layers, devices))
        tower.run(
            h_prefix[:, :-1],
            prefix_gpu[1:],
            prefix_gpu[:-1],
            tower.context(torch.arange(common_len - 1, device=device), common_len - 1, device, dtype),
            own0_tower,
        )
        h_prefix_last = h_prefix[:, -1:].contiguous()
        prefix_last = prefix_gpu[-1:].contiguous()

        for cache, one0 in zip(caches, own0):
            if isinstance(cache, LinearKV):
                if cache.g_decay is None:
                    cache.g_decay, cache.dt_bias, cache.norm_weight = one0.g_decay, one0.dt_bias, one0.norm_weight
                cache.key[1:].copy_(cache.key[0:1])
                cache.value[1:].copy_(cache.value[0:1])
                cache.uncommitted = 0
            else:
                cache.key[1:, :, :common_len, :].copy_(cache.key[0:1, :, :common_len, :])
                cache.value[1:, :, :common_len, :].copy_(cache.value[0:1, :, :common_len, :])
            cache.index = common_len
        for tc in tower_caches:
            tc.key[1:, :, : common_len - 1, :].copy_(tc.key[0:1, :, : common_len - 1, :])
            tc.value[1:, :, : common_len - 1, :].copy_(tc.value[0:1, :, : common_len - 1, :])
            tc.index = common_len - 1
        kv_cache_first.seqlen.fill_(common_len)
        kv_cache_first.tracker["step"] = -1
        tower_kv_first.seqlen.fill_(common_len - 1)
        tower_kv_first.tracker["step"] = -1

        def _tower_run_batched(h_b: torch.Tensor, lbl_b: torch.Tensor, frm_b: torch.Tensor, pos_start: int) -> None:
            tb_seq = int(h_b.shape[1])
            sem_b = tower.is_semantic(lbl_b[:, :, 0])
            unseen_b = tower.embedding_sum(
                frm_b.reshape(-1, codebooks),
                1 + tower.cfg.backbone_codebooks,
                tower.cfg.num_codebooks,
                h_b.dtype,
            ).reshape(B, tb_seq, -1)
            unseen_b = torch.where(tower.is_semantic(frm_b[:, :, 0])[:, :, None], unseen_b, 0.0)
            t_ctx = tower.context(
                torch.arange(pos_start, pos_start + tb_seq, device=device),
                tb_seq,
                device,
                dtype,
            )
            h_tw = h_b
            for ti, tlayer in enumerate(tower.shared_layers):
                tc = tower_caches[ti]
                tc.prepare(tb_seq)
                h_tw = tlayer(h_tw, lbl_b[:, :, 1], sem_b, t_ctx, tc, unseen_b if ti == 0 else None)
                tc.advance(tb_seq)
            for ti, tlayer in enumerate(tower.residual_layers):
                idx_t = len(tower.shared_layers) + ti
                tc = tower_caches[idx_t]
                tc.prepare(tb_seq)
                h_tw = tlayer(h_tw, lbl_b[:, :, 1 + ti], sem_b, t_ctx, tc)
                tc.advance(tb_seq)

        suf_lens = [len(p) - common_len for p in p_gpus]
        core_len = min(suf_lens) - 1
        suf_core = torch.stack([p[common_len : common_len + core_len] for p in p_gpus], dim=0)
        x_core = embed_fn(suf_core.reshape(-1, codebooks)).reshape(B, core_len, -1)
        h_core = norm(backbone.run_layers(x_core, caches, layers, devices))

        h_tw_core = torch.cat((h_prefix_last.expand(B, 1, -1), h_core[:, :-1, :]), dim=1)
        frm_tw_core = torch.cat((prefix_last.unsqueeze(0).expand(B, 1, -1), suf_core[:, :-1, :]), dim=1)
        _tower_run_batched(h_tw_core, suf_core, frm_tw_core, common_len - 1)

        rem_lens = [sl - core_len for sl in suf_lens]
        max_rem = max(rem_lens)
        prev_h = h_core[:, -1:, :].contiguous()
        prev_frm = suf_core[:, -1:, :].contiguous()
        lin_caches = [c for c in caches if isinstance(c, LinearKV)]
        saved_early: Dict[int, Dict[str, Any]] = {}

        for step_t in range(max_rem):
            pos_cur = common_len + core_len + step_t
            cur_frm = torch.stack([p[pos_cur] if pos_cur < len(p) else p[-1] for p in p_gpus], dim=0).unsqueeze(1)
            _tower_run_batched(prev_h, cur_frm, prev_frm, pos_cur - 1)
            x_step = embed_fn(cur_frm[:, 0])[:, None, :]
            h_step = norm(backbone.run_layers(x_step, caches, layers, devices))

            for r in range(B):
                if step_t == rem_lens[r] - 1:
                    state["hidden"][r].copy_(h_step[r])
                    state["frame"][r].copy_(cur_frm[r, 0])
                    if step_t < max_rem - 1:
                        saved_early[r] = {
                            "key": [lc.conv_state[r].clone() for lc in lin_caches],
                            "val": [lc.ssm_state[r].clone() for lc in lin_caches],
                        }
            prev_h = h_step
            prev_frm = cur_frm

        final_par = lin_cache_first.ctl_tracker["parity"]
        if saved_early:
            for r, snap in saved_early.items():
                for li_i, lc in enumerate(lin_caches):
                    lc.conv_state[r].copy_(snap["key"][li_i])
                    lc.ssm_state[r].copy_(snap["val"][li_i])
            del saved_early

        for r, p_gpu in enumerate(p_gpus):
            kv_cache_first.seqlen[r] = len(p_gpu)
            tower_kv_first.seqlen[r] = len(p_gpu) - 1
            w_len = min(RAS_WINDOW, len(p_gpu))
            state["history"][r, RAS_WINDOW - w_len :].copy_(p_gpu[-w_len:, 0])
        lin_ctl[0] = 1
        lin_ctl[1] = final_par
        return PrefillOutcome(prefix_cache_hit=False, prefix_cache_len=0)

    # Path 2: 64-Token-Aligned Cross-Request CPU Prefix KV Snapshot Cache (B == 1, no CFG)
    raw_sys_len = int(getattr(run_prompts[0], "_say_a_sys_prefix_len", 0)) if B == 1 else 0
    aligned_prefix = (raw_sys_len // 64) * 64
    prefix_cache_enabled = (
        B == 1
        and active_guidance == 0.0
        and prefix_store is not None
        and aligned_prefix >= 64
        and (len(run_prompts[0]) - aligned_prefix) >= 3
        and capacity > len(run_prompts[0]) + 2
        and os.environ.get("SAY_A_PREFIX_CACHE", "1").strip() != "0"
    )
    if prefix_cache_enabled:
        assert prefix_store is not None
        raw_p = run_prompts[0]
        p_gpu = raw_p.to(device)
        own = backbone.row_caches(caches, 0, side)
        own_tower = tower.row_caches(tower_caches, 0)
        prefix_cpu = raw_p[:aligned_prefix].detach().to(device="cpu", dtype=torch.int64).contiguous()
        prefix_bytes = prefix_cpu.numpy().tobytes()
        layout_ver = 2 if bool(getattr(tower, "_say_a_w8a8_quantized", False)) else 1
        key = make_prefix_key(
            generation=int(getattr(drama3, "_model_gen", id(drama3))),
            aligned_rows_bytes=prefix_bytes,
            n_rows=aligned_prefix,
            dtype=str(dtype),
            device=str(device),
            layout_version=layout_ver,
        )
        entry = prefix_store.get(key, prefix_bytes)
        prefix_hit = False
        if entry is not None:
            for c_dst, snap_c in zip(own, entry["bb_caches"]):
                if isinstance(c_dst, LinearKV):
                    c_dst.conv_state.copy_(snap_c[0], non_blocking=False)
                    c_dst.ssm_state.copy_(snap_c[1], non_blocking=False)
                else:
                    c_dst.k[:, :, :aligned_prefix, :].copy_(snap_c[0], non_blocking=False)
                    c_dst.v[:, :, :aligned_prefix, :].copy_(snap_c[1], non_blocking=False)
                c_dst.index = aligned_prefix
            for tc_dst, (tk, tv) in zip(own_tower, entry["tw_caches"]):
                tc_dst.k[:, :, : aligned_prefix - 1, :].copy_(tk, non_blocking=False)
                tc_dst.v[:, :, : aligned_prefix - 1, :].copy_(tv, non_blocking=False)
                tc_dst.index = aligned_prefix - 1
            kv_cache_first.seqlen.fill_(aligned_prefix)
            kv_cache_first.position.fill_(aligned_prefix)
            tower_kv_first.seqlen.fill_(aligned_prefix - 1)
            tower_kv_first.position.fill_(aligned_prefix - 1)
            h_prefix_last = entry["h_prefix_last"].to(device=device, dtype=dtype)
            prefix_last = entry["prefix_last"].to(device=device)
            prefix_hit = True
        else:
            prefix_gpu = p_gpu[:aligned_prefix]
            h_prefix = norm(backbone.run_layers(embed_fn(prefix_gpu)[None], own, layers, devices))
            tower.run(
                h_prefix[:, :-1],
                prefix_gpu[1:],
                prefix_gpu[:-1],
                tower.context(torch.arange(aligned_prefix - 1, device=device), aligned_prefix - 1, device, dtype),
                own_tower,
            )
            h_prefix_last = h_prefix[:, -1:].contiguous()
            prefix_last = prefix_gpu[-1:].contiguous()
            est_bytes = _estimate_prefix_snapshot_bytes(
                prefix_cpu, own, own_tower, aligned_prefix, h_prefix_last, prefix_last
            )
            prefix_store.put(
                key,
                prefix_bytes,
                lambda: _snapshot_prefix_to_cpu(
                    prefix_cpu, own, own_tower, aligned_prefix, h_prefix_last, prefix_last
                ),
                est_bytes,
            )

        suf_pre = p_gpu[aligned_prefix:-1]
        h_suf_pre = norm(backbone.run_layers(embed_fn(suf_pre)[None], own, layers, devices))
        h_tw_suf = torch.cat((h_prefix_last, h_suf_pre), dim=1)
        lbl_tw_suf = p_gpu[aligned_prefix:]
        prev_tw_suf = torch.cat((prefix_last, suf_pre), dim=0)
        tw_cnt = int(lbl_tw_suf.shape[0])
        tower.run(
            h_tw_suf,
            lbl_tw_suf,
            prev_tw_suf,
            tower.context(torch.arange(aligned_prefix - 1, aligned_prefix - 1 + tw_cnt, device=device), tw_cnt, device, dtype),
            own_tower,
        )
        h_last = norm(backbone.run_layers(embed_fn(p_gpu[-1:])[None], own, layers, devices))
        state["hidden"][0].copy_(h_last[0])
        state["frame"][0].copy_(p_gpu[-1])
        backbone.adopt_row(caches, own, 0)
        tower.adopt_row(tower_caches, own_tower, 0)
        w_len = min(RAS_WINDOW, len(p_gpu))
        state["history"][0, RAS_WINDOW - w_len :].copy_(p_gpu[-w_len:, 0])
        return PrefillOutcome(prefix_cache_hit=prefix_hit, prefix_cache_len=aligned_prefix)

    # Path 3: Standard per-row prefill
    for row_idx, raw_p in enumerate(run_prompts):
        p_gpu = raw_p.to(device)
        own = backbone.row_caches(caches, row_idx, side)
        own_tower = tower.row_caches(tower_caches, row_idx)
        if len(p_gpu) > 1:
            h_pre = norm(backbone.run_layers(embed_fn(p_gpu[:-1])[None], own, layers, devices))
            count = len(p_gpu) - 1
            tower.run(
                h_pre,
                p_gpu[1:],
                p_gpu[:-1],
                tower.context(torch.arange(count, device=device), count, device, dtype),
                own_tower,
            )
        h_last = norm(backbone.run_layers(embed_fn(p_gpu[-1:])[None], own, layers, devices))
        state["hidden"][row_idx].copy_(h_last[0])
        state["frame"][row_idx].copy_(p_gpu[-1])
        backbone.adopt_row(caches, own, row_idx)
        tower.adopt_row(tower_caches, own_tower, row_idx)
        w_len = min(RAS_WINDOW, len(p_gpu))
        state["history"][row_idx, RAS_WINDOW - w_len :].copy_(p_gpu[-w_len:, 0])
    return PrefillOutcome(prefix_cache_hit=False, prefix_cache_len=0)
