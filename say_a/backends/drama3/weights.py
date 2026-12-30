"""FITQ 1.0 checkpoint inspection, placement validation, and static/MoE weight installation."""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .budget import (
    DEFAULT_CODEC_HOST_BYTES,
    GIB,
    ModelLayout,
    Placement,
    PlacementOverrides,
    choose_placement,
    placement_to_legacy_dict,
)
from .experts import iter_repacked_layer_windows, repack_bn128_np, sort_layers_by_file_offset
from .resources import probe_memory_snapshot

TOWER_PREFIXES = (
    ("audio_decoder_mtp_shared.layers.", "tower.shared_layers."),
    ("audio_decoder_mtp.layers.", "tower.residual_layers."),
    ("audio_decoder_mtp.heads.", "tower.heads."),
)
TOWER_RENAMES = (
    ("semantic_embedding.", "embedding."),
    ("codebook_embedding.", "embedding."),
    ("transformer_layer.", ""),
)


def validate_within_root(path: Path, allowed_root: Optional[Path], label: str) -> Path:
    resolved = path.expanduser().resolve()
    if allowed_root is not None:
        root = allowed_root.expanduser().resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"허용된 모델 디렉터리 밖의 경로는 열 수 없습니다 ({label}).")
    return resolved


def load_fitq_compressed_drama3(
    fitq_dir: Path,
    device: Any,
    *,
    vram_budget_gib: float = 0.0,
    w8a8_tower: bool = True,
    moe_gpu_layers: Optional[int] = None,
    moe_cache_slots: Optional[int] = None,
    cpu_embedding: Optional[bool] = None,
    offload_codec: Optional[bool] = None,
    codec_on_cpu: Optional[bool] = None,
    dac_window: Optional[int] = None,
    dac_context: Optional[int] = None,
    pin_experts: Optional[bool] = None,
    allowed_model_root: Optional[Path] = None,
    codec_host_bytes: Optional[int] = None,
) -> Tuple[Any, Dict[str, Any], Placement]:
    """Load Drama 3 from a FITQ 1.0 folder using the standalone runtime + unified Placement budgeter."""
    if not str(fitq_dir or "").strip():
        raise ValueError("FITQ model directory path must not be empty.")
    fitq_dir = validate_within_root(Path(fitq_dir), allowed_model_root, "FITQ directory")
    cfg_path = validate_within_root(fitq_dir / "config.json", allowed_model_root, "config.json")
    model_file = validate_within_root(fitq_dir / "model.fitq", allowed_model_root, "model.fitq")
    tok_path = validate_within_root(fitq_dir / "tokenizer.json", allowed_model_root, "tokenizer.json")
    for req_p in (cfg_path, model_file, tok_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required FITQ file not found: {req_p}")

    import torch
    import torch.nn as nn
    from tokenizers import Tokenizer
    from ..drama3_fast_decode import quantize_drama3_tower_w8a8
    from ..drama3_standalone import (
        AUDIO_HEAD_KEY,
        LINE_HEAD_IDS,
        StandaloneDrama3Config,
        StandaloneDrama3Handle,
        StandaloneDrama3Model,
    )
    from ..fitq_kernels import (
        FitqCombinedLinear,
        FitqCpuEmbedding,
        FitqCpuInt8Embedding,
        FitqFusedMoeBlock,
        FitqInt8Embedding,
        FitqLinear,
        FitqMoeOffloadRuntime,
        FitqW8Linear,
        detect_compute_dtype,
        select_fastest_fitq_mode,
    )
    from ..fitq_reader import StandaloneFitqFile

    t0 = time.perf_counter()
    compute_dtype = detect_compute_dtype(device)
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = StandaloneDrama3Config.from_raw(raw_cfg)
    cfg.fp8_experts = False
    num_layers = int(raw_cfg["text_config"]["num_hidden_layers"])
    num_experts = int(raw_cfg["text_config"]["num_experts"])
    top_k = int(raw_cfg["text_config"]["num_experts_per_tok"])
    hidden = int(raw_cfg["text_config"]["hidden_size"])
    moe_inter = int(raw_cfg["text_config"]["moe_intermediate_size"])

    with StandaloneFitqFile(model_file, verify_header=True, drop_cache_on_close=True) as f:
        layout_info = f.summarize_drama3_layout(num_layers)
        primary_code = str(layout_info["primary_code"])
        emb_is_int8 = bool(layout_info["emb_is_int8"])
        attn_is_w8 = int(layout_info["w8_linear_count"]) > 0
        non_moe_linear_gib = float(layout_info["non_moe_linear_gib"])
        shared_fused = bool(layout_info["shared_fused"])

        if getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_available():
            import gc as _gc

            _gc.collect()
            torch.cuda.empty_cache()
        snap = probe_memory_snapshot(device, include_host=True)
        eff_budget_b = (
            int(round(float(vram_budget_gib) * GIB))
            if (vram_budget_gib and vram_budget_gib > 0.0)
            else snap.total_bytes
        )
        sibling_codec = fitq_dir / "drama3_codec.safetensors"
        eff_codec_bytes = (
            int(codec_host_bytes)
            if (codec_host_bytes is not None and int(codec_host_bytes) > 0)
            else (
                int(sibling_codec.stat().st_size)
                if sibling_codec.is_file()
                else DEFAULT_CODEC_HOST_BYTES
            )
        )
        layout = ModelLayout(
            num_layers=num_layers,
            num_experts=num_experts,
            top_k=top_k,
            primary_code=primary_code,
            attn_is_w8=attn_is_w8,
            emb_is_int8=emb_is_int8,
            non_moe_linear_bytes=int(round(non_moe_linear_gib * GIB)),
            shared_fused=shared_fused,
            hidden=hidden,
            moe_inter=moe_inter,
            codec_host_bytes=eff_codec_bytes,
        )
        ov = PlacementOverrides(
            w8a8_tower=w8a8_tower,
            moe_gpu_layers=moe_gpu_layers,
            moe_cache_slots=moe_cache_slots,
            cpu_embedding=cpu_embedding,
            offload_codec=offload_codec,
            codec_on_cpu=codec_on_cpu,
            dac_window=dac_window,
            dac_context=dac_context,
            pin_experts=pin_experts,
        )
        placement = choose_placement(layout, snap, vram_budget_bytes=eff_budget_b, overrides=ov)
        off_plan = placement_to_legacy_dict(placement)
        if not placement.feasible:
            free_gib_disp = (snap.free_bytes / float(GIB)) if snap.free_bytes is not None else 0.0
            raise RuntimeError(
                f"모델 배치가 불가능합니다: {placement.rejection_reason} "
                f"(GPU 여유 {free_gib_disp:.2f} GiB · 예상 모델 {placement.est_model_vram_bytes / float(GIB):.2f} GiB)."
            )

        n_gpu_layers = placement.moe_gpu_layers
        cache_slots = placement.moe_cache_slots
        use_cpu_emb = placement.cpu_embedding
        use_pin_host = placement.pin_host_streams
        offload_rt = FitqMoeOffloadRuntime(device) if (n_gpu_layers < num_layers and cache_slots > 0) else None

        dot_mode = select_fastest_fitq_mode(device, primary_code)
        dev_name = torch.cuda.get_device_name(device) if (device.type == "cuda" and torch.cuda.is_available()) else str(device)
        free_str = f"{snap.free_bytes / GIB:.2f}G" if snap.free_bytes is not None else "n/a"
        print(
            f"[fitq-v4.0] Init on {dev_name} | dtype={compute_dtype} | kernel={dot_mode} (code={primary_code}, "
            f"w8_lin={layout_info['w8_linear_count']}, shared_fused={shared_fused}, w8a8_tower={w8a8_tower}) | "
            f"mode={placement.mode} (gpu_layers={n_gpu_layers}/{num_layers}, lru_slots={cache_slots}, "
            f"routed_slots={placement.moe_routed_slots}, cpu_emb={use_cpu_emb}, pin_host={use_pin_host}, "
            f"dac={placement.dac_policy}/{placement.dac_dtype}, repack_w={placement.repack_workers}, "
            f"budget={eff_budget_b / GIB:.1f}G, free={free_str})",
            flush=True,
        )

        with torch.device("meta"):
            model = StandaloneDrama3Model(cfg, dtype=compute_dtype)

        exact_sd: Dict[str, torch.Tensor] = {}
        sign_cache: Dict[str, torch.Tensor] = {}

        def get_sign_pm1(f_cur: StandaloneFitqFile, key: Optional[str]) -> Optional[torch.Tensor]:
            if key is None:
                return None
            v = sign_cache.get(key)
            if v is None:
                v = torch.from_numpy(f_cur.signs_pm1(key).copy())
                sign_cache[key] = v
            return v

        def make_fitq_linear(f_cur: StandaloneFitqFile, name: str) -> nn.Module:
            e = f_cur.entry(name)
            if e["kind"] == "plain8" and int(e.get("rot_in", 1)) == 1 and int(e.get("rot_out", 1)) == 1:
                u8_t = torch.from_numpy(np.array(f_cur.part_u8(name, "u8"), copy=True)).to(device)
                sr_t = torch.from_numpy(np.array(f_cur.part_f16(name, "s_row"), copy=True)).to(device)
                return FitqW8Linear.from_plain8(u8_t, sr_t)
            if e["kind"] == "exact":
                return FitqW8Linear(f_cur.exact_torch(name, device=device))
            N, K = int(e["shape"][0]), int(e["shape"][1])
            code = e["code"]
            W = 16 if code == "t2" else 28
            raw_s = f_cur.part_i32(name, "streams", (N // 16, K // 16, W))
            st_bn = torch.from_numpy(repack_bn128_np(raw_s)).to(device)
            s_row = torch.from_numpy(np.array(f_cur.part_f16(name, "s_row"), copy=True)).to(device)
            s_in = get_sign_pm1(f_cur, e["sign_in"])
            if s_in is not None:
                s_in = s_in.to(device)
            s_out = torch.from_numpy(f_cur.unpack_out_signs_pm1(name, N).copy()).to(device) if int(e["rot_out"]) > 1 else None
            return FitqLinear(
                st_bn, s_row, float(e["unit"]), code, K, N, int(e["rot_in"]), s_in, int(e["rot_out"]), s_out,
                already_repacked=True,
            )

        def make_stacked_fitq_linear(f_cur: StandaloneFitqFile, names: List[str]) -> nn.Module:
            entries = [f_cur.entry(n) for n in names]
            if all(e["kind"] == "plain8" and int(e.get("rot_in", 1)) == 1 and int(e.get("rot_out", 1)) == 1 for e in entries):
                u8_cat = torch.cat([torch.from_numpy(np.array(f_cur.part_u8(n, "u8"), copy=True)) for n in names], dim=0).to(device)
                sr_cat = torch.cat([torch.from_numpy(np.array(f_cur.part_f16(n, "s_row"), copy=True)) for n in names], dim=0).to(device)
                return FitqW8Linear.from_plain8(u8_cat, sr_cat)
            if all(e["kind"] == "exact" for e in entries):
                w_cat = torch.cat([f_cur.exact_torch(n) for n in names], dim=0).to(device)
                return FitqW8Linear(w_cat)
            code = entries[0]["code"]
            K = int(entries[0]["shape"][1])
            rot_in = int(entries[0]["rot_in"])
            rot_out = int(entries[0]["rot_out"])
            sign_in_key = entries[0]["sign_in"]
            W = 16 if code == "t2" else 28
            inv_out = 1.0 / math.sqrt(float(rot_out)) if rot_out > 1 else 1.0

            st_parts, seff_parts, sout_parts = [], [], []
            for n, e in zip(names, entries):
                assert e["code"] == code and int(e["shape"][1]) == K and e["sign_in"] == sign_in_key and int(e["rot_out"]) == rot_out, (
                    f"Cannot stack incompatible FITQ tensors: {names}"
                )
                Ni = int(e["shape"][0])
                st_parts.append(f_cur.part_i32(n, "streams", (Ni // 16, K // 16, W)))
                sr = f_cur.part_f16(n, "s_row").astype(np.float32)
                seff_parts.append(sr * (float(e["unit"]) / 256.0 * inv_out))
                if rot_out > 1:
                    sout_parts.append(torch.from_numpy(f_cur.unpack_out_signs_pm1(n, Ni).copy()))

            st_cat_bn = torch.from_numpy(repack_bn128_np(np.concatenate(st_parts, axis=0))).to(device)
            seff_cat = torch.from_numpy(np.concatenate(seff_parts, axis=0)).to(device)
            sout_cat = torch.cat(sout_parts, dim=0).to(device) if sout_parts else None
            s_in = get_sign_pm1(f_cur, sign_in_key)
            if s_in is not None:
                s_in = s_in.to(device)
            N_tot = int(seff_cat.shape[0])
            return FitqLinear(
                st_cat_bn, seff_cat, 1.0, code, K, N_tot, rot_in, s_in, rot_out, sout_cat,
                already_repacked=True, s_eff_override=seff_cat,
            )

        # 1) Slice lm_head.weight (plain8) to ONLY eos + semantic + line_head rows
        eos_id = int(raw_cfg["eos_token_id"])
        sem_start = int(raw_cfg["semantic_start_token_id"])
        sem_end = int(raw_cfg["semantic_end_token_id"])
        audio_ids = [eos_id] + list(range(sem_start, sem_end + 1))
        need_ids = audio_ids + list(LINE_HEAD_IDS)
        w_head_sub = torch.from_numpy(f.dequant_plain8_rows("lm_head.weight", need_ids)).to(device=device, dtype=compute_dtype)
        exact_sd[AUDIO_HEAD_KEY] = w_head_sub[: len(audio_ids)].contiguous()
        line_head = w_head_sub[len(audio_ids) :].contiguous()
        del w_head_sub

        # 2) Embedding table
        emb_e = f.entry("model.language_model.embed_tokens.weight")
        if use_cpu_emb:
            if emb_e["kind"] == "int8row":
                emb_u8_cpu = torch.from_numpy(np.array(f.part_u8("model.language_model.embed_tokens.weight", "u8"), copy=True))
                emb_sc_cpu = torch.from_numpy(np.array(f.part_f16("model.language_model.embed_tokens.weight", "scale"), copy=True))
                model.model.embed_tokens = FitqCpuInt8Embedding(emb_u8_cpu, emb_sc_cpu, default_dtype=compute_dtype)
                del emb_u8_cpu, emb_sc_cpu
            else:
                emb_w = f.exact_torch("model.language_model.embed_tokens.weight", device="cpu", dtype=compute_dtype)
                model.model.embed_tokens = FitqCpuEmbedding(emb_w, default_dtype=compute_dtype)
                del emb_w
        elif emb_e["kind"] == "int8row":
            emb_u8 = torch.from_numpy(np.array(f.part_u8("model.language_model.embed_tokens.weight", "u8"), copy=True)).to(device)
            emb_sc = torch.from_numpy(np.array(f.part_f16("model.language_model.embed_tokens.weight", "scale"), copy=True)).to(device)
            model.model.embed_tokens = FitqInt8Embedding(emb_u8, emb_sc, default_dtype=compute_dtype)
        else:
            exact_sd["model.embed_tokens.weight"] = f.exact_torch("model.language_model.embed_tokens.weight", device=device, dtype=compute_dtype)

        # 3) Audio codebook embeddings + early W8A8 Audio Tower quantization
        exact_sd["tower.codebook_embeddings.weight"] = f.exact_torch("audio_decoder.codebook_embeddings.weight", device=device, dtype=compute_dtype)
        exact_sd["model.norm.weight"] = f.exact_torch("model.language_model.norm.weight", device=device, dtype=compute_dtype)

        tower_sd: Dict[str, torch.Tensor] = {}
        for name, e in f.tensors.items():
            if e["kind"] == "signs":
                continue
            matched = next(((s, t) for s, t in TOWER_PREFIXES if name.startswith(s)), None)
            if matched is None:
                continue
            source, target = matched
            key = target + name[len(source) :]
            for old, new in TOWER_RENAMES:
                key = key.replace(old, new)
            if ".feed_forward.w3." in key:
                continue
            t = f.exact_torch(name, device=device, dtype=compute_dtype)
            if ".feed_forward.w1." in key:
                t3 = f.exact_torch(name.replace(".w1.", ".w3."), device=device, dtype=compute_dtype)
                t = torch.cat((t, t3), dim=0)
                key = key.replace(".w1.", ".w13.")
                del t3
            tower_sd[key] = t

        for full_key, tensor in tower_sd.items():
            parts = full_key.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            leaf = parts[-1]
            if leaf in mod._buffers:
                mod._buffers[leaf] = tensor
            else:
                mod.register_parameter(leaf, torch.nn.Parameter(tensor, requires_grad=False))
        del tower_sd
        w8a8_tower_meta: Dict[str, Any] = {}
        if w8a8_tower:
            w8a8_tower_meta = quantize_drama3_tower_w8a8(model.tower)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 4) 40 Backbone Layers via RAM-bounded sliding repack windows
        layer_order = sort_layers_by_file_offset(f, num_layers)
        loaded_cnt = 0
        for repacked_batch in iter_repacked_layer_windows(
            f,
            layer_order,
            num_experts=num_experts,
            hidden=hidden,
            moe_inter=moe_inter,
            n_workers=placement.repack_workers,
        ):
            while repacked_batch:
                (
                    li, code, shared_is_w8, e0_gu, e0_dn, sg_n, su_n, sd_n,
                    gu_bn_np, gu_seff_cpu, gu_so_np,
                    dn_bn_np, dn_seff_cpu, dn_si_np, dn_so_np,
                    _min_o, _max_e,
                ) = repacked_batch.pop(0)
                blk = model.model.layers[li]
                src_pfx = f"model.language_model.layers.{li}"
                dst_pfx = f"model.layers.{li}"

                for leaf in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                    exact_sd[f"{dst_pfx}.{leaf}"] = f.exact_torch(f"{src_pfx}.{leaf}", device=device, dtype=compute_dtype)

                if blk.layer_type == "linear_attention":
                    for leaf in (
                        "linear_attn.A_log",
                        "linear_attn.conv1d.weight",
                        "linear_attn.dt_bias",
                        "linear_attn.in_proj_a.weight",
                        "linear_attn.in_proj_b.weight",
                        "linear_attn.norm.weight",
                    ):
                        exact_sd[f"{dst_pfx}.{leaf}"] = f.exact_torch(f"{src_pfx}.{leaf}", device=device, dtype=compute_dtype)
                    blk.linear_attn.combined_qkvz = FitqCombinedLinear(make_stacked_fitq_linear(f, [
                        f"{src_pfx}.linear_attn.in_proj_qkv.weight",
                        f"{src_pfx}.linear_attn.in_proj_z.weight",
                    ]))
                    blk.linear_attn.in_proj_qkv = nn.Identity()
                    blk.linear_attn.in_proj_z = nn.Identity()
                    blk.linear_attn.out_proj = make_fitq_linear(f, f"{src_pfx}.linear_attn.out_proj.weight")
                else:
                    for leaf in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                        exact_sd[f"{dst_pfx}.{leaf}"] = f.exact_torch(f"{src_pfx}.{leaf}", device=device, dtype=compute_dtype)
                    blk.self_attn.combined_qkv = FitqCombinedLinear(make_stacked_fitq_linear(f, [
                        f"{src_pfx}.self_attn.q_proj.weight",
                        f"{src_pfx}.self_attn.k_proj.weight",
                        f"{src_pfx}.self_attn.v_proj.weight",
                    ]))
                    blk.self_attn.q_proj = nn.Identity()
                    blk.self_attn.k_proj = nn.Identity()
                    blk.self_attn.v_proj = nn.Identity()
                    blk.self_attn.o_proj = make_fitq_linear(f, f"{src_pfx}.self_attn.o_proj.weight")

                shared_w8_gu = make_stacked_fitq_linear(f, [sg_n, su_n]) if shared_is_w8 else None
                shared_w8_dn = make_fitq_linear(f, sd_n) if shared_is_w8 else None

                layer_offload = (li >= n_gpu_layers) and (cache_slots > 0)
                gu_st_repacked = torch.from_numpy(gu_bn_np)
                dn_st_repacked = torch.from_numpy(dn_bn_np)
                gu_so_cpu = torch.from_numpy(gu_so_np)
                dn_si_cpu = torch.from_numpy(dn_si_np)
                dn_so_cpu = torch.from_numpy(dn_so_np)
                if not layer_offload:
                    gu_st_repacked = gu_st_repacked.to(device)
                    dn_st_repacked = dn_st_repacked.to(device)

                gate_mod = nn.Linear(hidden, num_experts, bias=False, device=device, dtype=compute_dtype)
                gate_mod.weight.data.copy_(f.exact_torch(f"{src_pfx}.mlp.gate.weight", device=device, dtype=compute_dtype))
                gate_mod.weight.requires_grad_(False)

                sgate_mod = nn.Linear(hidden, 1, bias=False, device=device, dtype=compute_dtype)
                sgate_mod.weight.data.copy_(f.exact_torch(f"{src_pfx}.mlp.shared_expert_gate.weight", device=device, dtype=compute_dtype))
                sgate_mod.weight.requires_grad_(False)

                blk.mlp = FitqFusedMoeBlock(
                    code=code,
                    num_routed_experts=num_experts,
                    top_k=top_k,
                    hidden=hidden,
                    intermediate=moe_inter,
                    gate=gate_mod,
                    shared_expert_gate=sgate_mod,
                    gu_streams_bn128=gu_st_repacked,
                    gu_seff=torch.from_numpy(gu_seff_cpu).to(device),
                    gu_rot_in=int(e0_gu["rot_in"]),
                    gu_signs_in=get_sign_pm1(f, e0_gu["sign_in"]).to(device),
                    gu_rot_out=int(e0_gu["rot_out"]),
                    gu_signs_out=gu_so_cpu.to(device),
                    dn_streams_bn128=dn_st_repacked,
                    dn_seff=torch.from_numpy(dn_seff_cpu).to(device),
                    dn_rot_in=int(e0_dn["rot_in"]),
                    dn_signs_in=dn_si_cpu.to(device),
                    dn_rot_out=int(e0_dn["rot_out"]),
                    dn_signs_out=dn_so_cpu.to(device),
                    shared_w8_gu=shared_w8_gu,
                    shared_w8_dn=shared_w8_dn,
                    offload_cache_slots=cache_slots if layer_offload else 0,
                    offload_runtime=offload_rt if layer_offload else None,
                    pin_host_streams=use_pin_host,
                )
                del (
                    gu_st_repacked,
                    dn_st_repacked,
                    gu_bn_np,
                    gu_seff_cpu,
                    gu_so_np,
                    dn_bn_np,
                    dn_seff_cpu,
                    dn_si_np,
                    dn_so_np,
                    gu_so_cpu,
                    dn_si_cpu,
                    dn_so_cpu,
                )
                loaded_cnt += 1
                if loaded_cnt % 10 == 0 or loaded_cnt == num_layers:
                    alloc = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    print(f"[fitq-v4.0] Layer {loaded_cnt:02d}/{num_layers} ({time.perf_counter()-t0:.1f}s, VRAM={alloc:.2f} GiB)", flush=True)
            del repacked_batch

    for full_key, tensor in exact_sd.items():
        parts = full_key.split(".")
        mod = model
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._buffers:
            mod._buffers[leaf] = tensor
        else:
            mod.register_parameter(leaf, torch.nn.Parameter(tensor, requires_grad=False))
    del exact_sd, sign_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p is not None and p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain: {meta_left[:10]}")

    alloc_gib = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    pinned_layers = sum(1 for blk in model.model.layers if getattr(blk.mlp, "host_pinned", False))
    print(
        f"[fitq-v4.0] READY! Loaded in {time.perf_counter()-t0:.1f}s | Model VRAM={alloc_gib:.2f} GiB | "
        f"offload={placement.moe_offload_layers}/{num_layers}L (lru={cache_slots}, pinned={pinned_layers}L)",
        flush=True,
    )

    tokenizer = Tokenizer.from_file(str(tok_path))
    drama = StandaloneDrama3Handle(model, cfg, tokenizer, line_head, device)
    load_meta = {
        **off_plan,
        "runtime": "standalone_apache2",
        "model_compute_dtype": str(compute_dtype),
        "dot_mode": dot_mode,
        "primary_code": primary_code,
        "w8_linear_count": int(layout_info["w8_linear_count"]),
        "model_vram_gib": round(alloc_gib, 3),
        "pinned_offload_layers": pinned_layers,
        "w8a8_tower": w8a8_tower_meta,
    }
    return drama, load_meta, placement
