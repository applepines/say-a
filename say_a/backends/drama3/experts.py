"""Mechanical bn128 expert repacking & RAM-bounded sliding-window loader (0 SSD writes)."""
from __future__ import annotations

import concurrent.futures
import math
from typing import Any, Iterator, List, Sequence, Tuple

import numpy as np


def repack_bn128_np(arr: np.ndarray) -> np.ndarray:
    """Repack `[..., N/16, K/16, W]` streams into bn128 kernel layout `[..., N/128, K/16, 8, W]`."""
    *lead, n16, k16, w = arr.shape
    return np.ascontiguousarray(
        arr.reshape(*lead, n16 // 8, 8, k16, w).swapaxes(-3, -2)
    )


def sort_layers_by_file_offset(fitq_file: Any, num_layers: int) -> List[int]:
    """Order layers by physical byte offset in `model.fitq` to prevent random seeks."""
    def _layer_min_offset(li: int) -> int:
        epfx = f"model.language_model.layers.{li}.mlp.experts"
        e0 = fitq_file.tensors.get(f"{epfx}.0.gate_up", {}).get("parts", {}).get("streams")
        return int(e0[0]) if e0 else li

    return sorted(range(num_layers), key=_layer_min_offset)


def repack_layer_moe_cpu(
    fitq_file: Any,
    li: int,
    *,
    num_experts: int,
    hidden: int,
    moe_inter: int,
) -> Tuple[Any, ...]:
    """Pure CPU repack of one layer's MoE experts in physical file-offset order (exact unchanged math)."""
    inv_out128 = 1.0 / math.sqrt(128.0)
    scale_k = inv_out128 / 256.0
    n16_gu = (2 * moe_inter) // 16
    k16_gu = hidden // 16
    n16_dn = hidden // 16
    k16_dn = moe_inter // 16
    gu_n8 = n16_gu // 8
    dn_n8 = n16_dn // 8

    src_pfx = f"model.language_model.layers.{li}"
    epfx = f"{src_pfx}.mlp.experts"
    e0_gu = fitq_file.entry(f"{epfx}.0.gate_up")
    e0_dn = fitq_file.entry(f"{epfx}.0.down")
    code = e0_gu["code"]
    W = 16 if code == "t2" else 28

    sg_n = f"{src_pfx}.mlp.shared_expert.gate_proj.weight"
    su_n = f"{src_pfx}.mlp.shared_expert.up_proj.weight"
    sd_n = f"{src_pfx}.mlp.shared_expert.down_proj.weight"
    sg_e, su_e, sd_e = fitq_file.entry(sg_n), fitq_file.entry(su_n), fitq_file.entry(sd_n)
    shared_is_w8 = (
        (sg_e["kind"] in ("plain8", "exact"))
        and (su_e["kind"] in ("plain8", "exact"))
        and (sd_e["kind"] in ("plain8", "exact"))
    )
    if shared_is_w8:
        E_tot = num_experts
    else:
        assert (
            sg_e.get("code") == code
            and su_e.get("code") == code
            and sd_e.get("code") == code
            and sg_e["sign_in"] == e0_gu["sign_in"]
            and su_e["sign_in"] == e0_gu["sign_in"]
            and int(e0_gu["rot_out"]) == 128
            and int(e0_dn["rot_out"]) == 128
        ), f"Layer {li}: shared_expert incompatible with Expert #256 fusion!"
        E_tot = num_experts + 1

    gu_bn_np = np.empty((E_tot, gu_n8, k16_gu, 8, W), dtype=np.int32)
    gu_seff_cpu = np.empty((E_tot, 2 * moe_inter), dtype=np.float32)
    gu_so_np = np.empty((E_tot, 2 * moe_inter), dtype=np.int8)

    dn_bn_np = np.empty((E_tot, dn_n8, k16_dn, 8, W), dtype=np.int32)
    dn_seff_cpu = np.empty((E_tot, hidden), dtype=np.float32)
    dn_si_np = np.empty((E_tot, moe_inter), dtype=np.int8)
    dn_so_np = np.empty((E_tot, hidden), dtype=np.int8)

    e0_sign_in = e0_gu["sign_in"]
    min_off = 1 << 62
    max_end = 0

    exp_order = sorted(
        range(num_experts),
        key=lambda ei: fitq_file.tensors[f"{epfx}.{ei}.gate_up"]["parts"]["streams"][0],
    )
    for ei in exp_order:
        g_key = f"{epfx}.{ei}.gate_up"
        ge = fitq_file.entry(g_key)
        if ge["sign_in"] != e0_sign_in:
            raise AssertionError(f"Layer {li} expert {ei} sign_in mismatch")
        goff, glen = ge["parts"]["streams"]
        if goff < min_off:
            min_off = goff
        if goff + glen > max_end:
            max_end = goff + glen
        g_raw = fitq_file.part_i32(g_key, "streams", (gu_n8, 8, k16_gu, W))
        gu_bn_np[ei] = g_raw.swapaxes(1, 2)
        gu_seff_cpu[ei] = fitq_file.part_f16(g_key, "s_row").astype(np.float32) * (float(ge["unit"]) * scale_k)
        gu_so_np[ei] = fitq_file.unpack_out_signs_pm1(g_key, 2 * moe_inter)

        d_key = f"{epfx}.{ei}.down"
        de = fitq_file.entry(d_key)
        doff, dlen = de["parts"]["streams"]
        if doff < min_off:
            min_off = doff
        if doff + dlen > max_end:
            max_end = doff + dlen
        d_raw = fitq_file.part_i32(d_key, "streams", (dn_n8, 8, k16_dn, W))
        dn_bn_np[ei] = d_raw.swapaxes(1, 2)
        dn_seff_cpu[ei] = fitq_file.part_f16(d_key, "s_row").astype(np.float32) * (float(de["unit"]) * scale_k)
        dn_si_np[ei] = fitq_file.signs_pm1(de["sign_in"])
        dn_so_np[ei] = fitq_file.unpack_out_signs_pm1(d_key, hidden)

    if not shared_is_w8:
        half_n8 = (moe_inter // 16) // 8
        gu_bn_np[num_experts, :half_n8] = fitq_file.part_i32(sg_n, "streams", (half_n8, 8, k16_gu, W)).swapaxes(1, 2)
        gu_bn_np[num_experts, half_n8:] = fitq_file.part_i32(su_n, "streams", (half_n8, 8, k16_gu, W)).swapaxes(1, 2)
        gu_seff_cpu[num_experts, :moe_inter] = fitq_file.part_f16(sg_n, "s_row").astype(np.float32) * (float(sg_e["unit"]) * scale_k)
        gu_seff_cpu[num_experts, moe_inter:] = fitq_file.part_f16(su_n, "s_row").astype(np.float32) * (float(su_e["unit"]) * scale_k)
        gu_so_np[num_experts, :moe_inter] = fitq_file.unpack_out_signs_pm1(sg_n, moe_inter)
        gu_so_np[num_experts, moe_inter:] = fitq_file.unpack_out_signs_pm1(su_n, moe_inter)

        dn_bn_np[num_experts] = fitq_file.part_i32(sd_n, "streams", (dn_n8, 8, k16_dn, W)).swapaxes(1, 2)
        dn_seff_cpu[num_experts] = fitq_file.part_f16(sd_n, "s_row").astype(np.float32) * (float(sd_e["unit"]) * scale_k)
        dn_si_np[num_experts] = fitq_file.signs_pm1(sd_e["sign_in"])
        dn_so_np[num_experts] = fitq_file.unpack_out_signs_pm1(sd_n, hidden)

    return (
        li, code, shared_is_w8, e0_gu, e0_dn, sg_n, su_n, sd_n,
        gu_bn_np, gu_seff_cpu, gu_so_np,
        dn_bn_np, dn_seff_cpu, dn_si_np, dn_so_np,
        min_off, max_end,
    )


def iter_repacked_layer_windows(
    fitq_file: Any,
    layer_order: Sequence[int],
    *,
    num_experts: int,
    hidden: int,
    moe_inter: int,
    n_workers: int,
) -> Iterator[List[Tuple[Any, ...]]]:
    """Yield RAM-bounded sliding repack batches and release consumed file pages after every window."""
    w = max(1, min(4, int(n_workers)))
    if w == 1:
        for li in layer_order:
            item = repack_layer_moe_cpu(
                fitq_file, li, num_experts=num_experts, hidden=hidden, moe_inter=moe_inter
            )
            if item[16] > item[15]:
                fitq_file.release_consumed_range(item[15], item[16] - item[15], drop_os_cache=True)
            batch = [item]
            del item
            yield batch
            batch.clear()
            del batch
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=w) as pool:
        for w_start in range(0, len(layer_order), w):
            win_layers = layer_order[w_start : w_start + w]
            batch = list(
                pool.map(
                    lambda li: repack_layer_moe_cpu(
                        fitq_file, li, num_experts=num_experts, hidden=hidden, moe_inter=moe_inter
                    ),
                    win_layers,
                )
            )
            win_min = min(item[15] for item in batch)
            win_max = max(item[16] for item in batch)
            if win_max > win_min:
                fitq_file.release_consumed_range(win_min, win_max - win_min, drop_os_cache=True)
            yield batch
            batch.clear()
            del batch
