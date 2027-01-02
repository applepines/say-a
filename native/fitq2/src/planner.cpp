// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/planner.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace say_a::fitq2 {
namespace {

uint64_t linear_weight_only_bytes(const ManifestTensor& ent, size_t compute_elem_bytes) {
    if (ent.shape.size() < 2) return 0;
    uint64_t N = static_cast<uint64_t>(ent.shape[0]);
    uint64_t K = static_cast<uint64_t>(ent.shape[1]);
    if (ent.kind == "plain8" || ent.kind == "int8row_sym") {
        return N * K;
    }
    if (ent.kind == "packed") {
        int cid = fitq2_code_from_name(ent.code.c_str());
        int W = (cid >= 0) ? fitq2_code_words(cid) : 0;
        return (K / 16) * (N / 16) * static_cast<uint64_t>(W) * 4u;
    }
    if (ent.kind == "exact") {
        return N * K * compute_elem_bytes;
    }
    return 0;
}

uint64_t linear_vram_bytes(const ManifestTensor& ent, size_t compute_elem_bytes) {
    if (ent.shape.size() < 2) return 0;
    uint64_t N = static_cast<uint64_t>(ent.shape[0]);
    uint64_t K = static_cast<uint64_t>(ent.shape[1]);
    if (ent.kind == "plain8") {
        // u8 [N, K] + s_row [N] f32 + optional out_signs [N] i8
        return N * K + N * 4 + (ent.rot_out > 1 ? N : 0);
    }
    if (ent.kind == "packed") {
        int cid = fitq2_code_from_name(ent.code.c_str());
        int W = (cid >= 0) ? fitq2_code_words(cid) : 0;
        uint64_t words = (K / 16) * (N / 16) * static_cast<uint64_t>(W);
        // streams + s_row + s_row_unit + optional out_signs
        return words * 4 + N * 8 + (ent.rot_out > 1 ? N : 0);
    }
    if (ent.kind == "int8row_sym") {
        return N * K + N * 4;
    }
    if (ent.kind == "exact") {
        return N * K * compute_elem_bytes;
    }
    return 0;
}

uint64_t exact_tensor_bytes(const Fitq2Checkpoint& ckpt, const std::string& name, size_t elem_bytes) {
    const auto* e = ckpt.find_tensor(name);
    if (!e) return 0;
    uint64_t elems = 1;
    for (int64_t d : e->shape) elems *= static_cast<uint64_t>(d);
    return elems * elem_bytes;
}

} // namespace

bool can_fuse_manifest_linears(
    const Fitq2Checkpoint& ckpt,
    const std::vector<std::string>& names
) noexcept {
    if (names.size() < 2) return false;
    const ManifestTensor* first = ckpt.find_tensor(names[0]);
    if (!first) return false;
    if (first->kind != "plain8" && first->kind != "packed") return false;
    if (first->rot_in != 128 || first->rot_out != 128) return false;
    if (first->sign_in.empty()) return false;
    if (first->shape.size() != 2 || (first->shape[0] % 128) != 0) return false;

    const int64_t K = first->shape[1];
    const float first_unit = static_cast<float>(first->unit);

    for (size_t i = 1; i < names.size(); ++i) {
        const ManifestTensor* e = ckpt.find_tensor(names[i]);
        if (!e) return false;
        if (e->kind != first->kind) return false;
        if (e->rot_in != 128 || e->rot_out != 128) return false;
        if (e->sign_in != first->sign_in) return false;
        if (e->shape.size() != 2 || e->shape[1] != K || (e->shape[0] % 128) != 0) return false;
        if (first->kind == "packed") {
            if (e->code != first->code) return false;
            if (static_cast<float>(e->unit) != first_unit) return false;
        }
    }
    return true;
}

ExecutionPlan plan_execution(
    const Drama3Config& cfg,
    const Fitq2Checkpoint& ckpt,
    const PlanRequest& req
) {
    auto probe = probe_all_gpus(/*allow_cuda_ctx_init=*/req.device_index < 0);
    const int dev_idx = select_best_gpu(probe, req.device_index);

    ExecutionPlan plan;
    plan.device_index = dev_idx;
    plan.gpu = probe.gpus[dev_idx];
    if (!plan.gpu.cuda_mem_valid) {
        plan.gpu = probe_gpu_memory(dev_idx, /*allow_cuda_ctx_init=*/true);
    }
    plan.host_mem = query_host_memory();
    plan.pinned_staging_cap_bytes = plan.host_mem.recommended_pinned_cap_bytes();
    plan.pinned_offload_budget_bytes = plan.host_mem.recommended_pinned_offload_bytes();
    plan.num_experts = cfg.text.num_experts;

    if (!plan.gpu.is_supported()) {
        throw std::runtime_error(
            "GPU " + plan.gpu.name + " (" + plan.gpu.arch_name + ") is not supported by Say-A FITQ 2.0.");
    }

    if (req.requested_dtype == DTYPE_BF16 || req.requested_dtype == DTYPE_FP16) {
        plan.compute_dtype = req.requested_dtype;
    } else {
        // Hardware-capability driven: BF16 on Ampere+/RDNA3+/CDNA2+, FP16 on Turing/RDNA2
        plan.compute_dtype = plan.gpu.supports_bf16() ? DTYPE_BF16 : DTYPE_FP16;
    }

    plan.prefill_chunk = std::clamp(req.prefill_chunk, 16, 256);
    plan.allow_fusion = req.allow_fusion;
    plan.has_slim_heads = ckpt.has_slim_audio_heads();

    const size_t elem_b = 2; // BF16 or FP16
    const int H = cfg.text.hidden_size;
    const int num_layers = cfg.text.num_hidden_layers;
    const int num_experts = cfg.text.num_experts;

    // 1. Embeddings VRAM accounting (validate rank before consulting shape[0/1] -> P0-C!)
    const uint64_t n_audio_head = 1ull + static_cast<uint64_t>(cfg.tower.vocab_size);
    const uint64_t cand_count = n_audio_head + 2ull; // EOS + sem + 2 line
    const uint64_t cand_tbl_bytes = cand_count * static_cast<uint64_t>(H) * elem_b;
    const auto* emb_ent = ckpt.find_tensor("model.language_model.embed_tokens.weight");
    if (!emb_ent || emb_ent->shape.size() != 2 || emb_ent->shape[0] <= 0 || emb_ent->shape[1] != H) {
        throw std::runtime_error("planner: embed_tokens.weight missing or shape disagrees with config.json");
    }
    plan.embed_on_cpu = req.allow_cpu_embed && (emb_ent->kind == "int8row");
    if (plan.embed_on_cpu) {
        plan.embed_vram_bytes = cand_tbl_bytes;
    } else if (emb_ent->kind == "int8row") {
        plan.embed_vram_bytes = static_cast<uint64_t>(emb_ent->shape[0]) * static_cast<uint64_t>(emb_ent->shape[1]) +
                                static_cast<uint64_t>(emb_ent->shape[0]) * 2 + cand_tbl_bytes;
    } else {
        plan.embed_vram_bytes = static_cast<uint64_t>(emb_ent->shape[0]) * static_cast<uint64_t>(emb_ent->shape[1]) * elem_b +
                                cand_tbl_bytes;
    }

    // 2. Non-MoE weights: BOTH audio_head + audio_line_head + norms + Audio Tower + per-layer Core/Shared/Gates
    uint64_t non_moe = 0;
    non_moe += (n_audio_head + cand_count) * static_cast<uint64_t>(H) * elem_b; // audio_head_w + audio_line_head_w
    non_moe += static_cast<uint64_t>(H) * elem_b;                               // final norm
    non_moe += exact_tensor_bytes(ckpt, "audio_decoder.codebook_embeddings.weight", elem_b);

    // Audio Tower tensors (counted directly from manifest — works for plain8, packed, int8row_sym & exact!)
    for (const auto& t : ckpt.tensors()) {
        if (t.name.rfind("audio_decoder_mtp_shared.layers.", 0) == 0 ||
            t.name.rfind("audio_decoder_mtp.layers.", 0) == 0 ||
            t.name.rfind("audio_decoder_mtp.heads.", 0) == 0) {
            if (t.kind == "int8row_sym" || t.kind == "plain8" || t.kind == "packed") {
                non_moe += linear_vram_bytes(t, elem_b);
            } else if (t.kind == "exact") {
                uint64_t elems = 1;
                for (int64_t d : t.shape) elems *= static_cast<uint64_t>(d);
                non_moe += elems * elem_b;
            }
        }
    }

    // Track per-Tower-layer offloadable Fitq2LinearOp weight bytes (5 ops: eh_proj, wqkv, wo, w13, w2)
    const int n_tw_shared = cfg.tower.shared_enrichment_layers;
    const int n_tw_res = cfg.tower.num_codebooks - 1;
    const int n_tw_total = n_tw_shared + n_tw_res;
    plan.total_tower_layers = n_tw_total;
    plan.tower_layer_offloaded.assign(static_cast<size_t>(n_tw_total), false);
    std::vector<uint64_t> tw_offload_bytes(static_cast<size_t>(n_tw_total), 0);
    std::vector<uint64_t> tw_max_op_bytes(static_cast<size_t>(n_tw_total), 0);
    auto measure_tower_layer = [&](int idx, const std::string& pfx) {
        const auto weight_b = [&](const std::string& sub) -> uint64_t {
            const auto* e = ckpt.find_tensor(pfx + sub);
            return e ? linear_weight_only_bytes(*e, elem_b) : 0u;
        };
        const uint64_t b_eh = weight_b("eh_proj.weight");
        const uint64_t b_qkv = weight_b("transformer_layer.attention.wqkv.weight");
        const uint64_t b_wo = weight_b("transformer_layer.attention.wo.weight");
        const uint64_t b_w13 = weight_b("transformer_layer.feed_forward.w1.weight") +
                               weight_b("transformer_layer.feed_forward.w3.weight");
        const uint64_t b_w2 = weight_b("transformer_layer.feed_forward.w2.weight");
        tw_offload_bytes[static_cast<size_t>(idx)] = b_eh + b_qkv + b_wo + b_w13 + b_w2;
        tw_max_op_bytes[static_cast<size_t>(idx)] = std::max({b_eh, b_qkv, b_wo, b_w13, b_w2});
    };
    for (int i = 0; i < n_tw_shared; ++i) {
        measure_tower_layer(i, "audio_decoder_mtp_shared.layers." + std::to_string(i) + ".");
    }
    for (int i = 0; i < n_tw_res; ++i) {
        measure_tower_layer(n_tw_shared + i, "audio_decoder_mtp.layers." + std::to_string(i) + ".");
    }

    // 3. Per-layer accounting & automatic fusion discovery
    plan.layers.resize(num_layers);
    int n_lin_layers = 0;
    int n_attn_layers = 0;
    for (int li = 0; li < num_layers; ++li) {
        LayerPlan lp;
        lp.layer_idx = li;
        lp.is_linear_attn = (li < static_cast<int>(cfg.text.layer_types.size()) &&
                             cfg.text.layer_types[li] == "linear_attention");
        std::string p = "model.language_model.layers." + std::to_string(li);

        uint64_t core_b = 0;
        core_b += exact_tensor_bytes(ckpt, p + ".input_layernorm.weight", elem_b);
        core_b += exact_tensor_bytes(ckpt, p + ".post_attention_layernorm.weight", elem_b);
        core_b += exact_tensor_bytes(ckpt, p + ".mlp.gate.weight", elem_b);
        core_b += exact_tensor_bytes(ckpt, p + ".mlp.shared_expert_gate.weight", elem_b);

        uint64_t core_off_b = 0;
        uint64_t core_max_op = 0;
        if (lp.is_linear_attn) {
            ++n_lin_layers;
            std::string qkv = p + ".linear_attn.in_proj_qkv.weight";
            std::string z = p + ".linear_attn.in_proj_z.weight";
            std::string o = p + ".linear_attn.out_proj.weight";
            lp.fuse_qkv_or_qkvz = req.allow_fusion && can_fuse_manifest_linears(ckpt, {qkv, z});
            const uint64_t b_qkv = linear_weight_only_bytes(ckpt.entry(qkv), elem_b);
            const uint64_t b_z = linear_weight_only_bytes(ckpt.entry(z), elem_b);
            const uint64_t b_o = linear_weight_only_bytes(ckpt.entry(o), elem_b);
            core_off_b += b_qkv + b_z + b_o;
            core_max_op = std::max({core_max_op, lp.fuse_qkv_or_qkvz ? (b_qkv + b_z) : std::max(b_qkv, b_z), b_o});
            core_b += linear_vram_bytes(ckpt.entry(qkv), elem_b);
            core_b += linear_vram_bytes(ckpt.entry(z), elem_b);
            core_b += linear_vram_bytes(ckpt.entry(o), elem_b);
            core_b += exact_tensor_bytes(ckpt, p + ".linear_attn.in_proj_a.weight", elem_b);
            core_b += exact_tensor_bytes(ckpt, p + ".linear_attn.in_proj_b.weight", elem_b);
            core_b += exact_tensor_bytes(ckpt, p + ".linear_attn.conv1d.weight", elem_b);
            core_b += exact_tensor_bytes(ckpt, p + ".linear_attn.A_log", 4);
            core_b += exact_tensor_bytes(ckpt, p + ".linear_attn.dt_bias", 4);
            core_b += exact_tensor_bytes(ckpt, p + ".linear_attn.norm.weight", elem_b);
        } else {
            ++n_attn_layers;
            std::string q = p + ".self_attn.q_proj.weight";
            std::string k = p + ".self_attn.k_proj.weight";
            std::string v = p + ".self_attn.v_proj.weight";
            std::string o = p + ".self_attn.o_proj.weight";
            lp.fuse_qkv_or_qkvz = req.allow_fusion && can_fuse_manifest_linears(ckpt, {q, k, v});
            const uint64_t b_q = linear_weight_only_bytes(ckpt.entry(q), elem_b);
            const uint64_t b_k = linear_weight_only_bytes(ckpt.entry(k), elem_b);
            const uint64_t b_v = linear_weight_only_bytes(ckpt.entry(v), elem_b);
            const uint64_t b_o = linear_weight_only_bytes(ckpt.entry(o), elem_b);
            core_off_b += b_q + b_k + b_v + b_o;
            core_max_op = std::max({core_max_op, lp.fuse_qkv_or_qkvz ? (b_q + b_k + b_v) : std::max({b_q, b_k, b_v}), b_o});
            core_b += linear_vram_bytes(ckpt.entry(q), elem_b);
            core_b += linear_vram_bytes(ckpt.entry(k), elem_b);
            core_b += linear_vram_bytes(ckpt.entry(v), elem_b);
            core_b += linear_vram_bytes(ckpt.entry(o), elem_b);
            core_b += exact_tensor_bytes(ckpt, p + ".self_attn.q_norm.weight", elem_b);
            core_b += exact_tensor_bytes(ckpt, p + ".self_attn.k_norm.weight", elem_b);
        }

        std::string sh_g = p + ".mlp.shared_expert.gate_proj.weight";
        std::string sh_u = p + ".mlp.shared_expert.up_proj.weight";
        std::string sh_d = p + ".mlp.shared_expert.down_proj.weight";
        lp.fuse_shared_gu = req.allow_fusion && can_fuse_manifest_linears(ckpt, {sh_g, sh_u});
        {
            const uint64_t b_sg = linear_weight_only_bytes(ckpt.entry(sh_g), elem_b);
            const uint64_t b_su = linear_weight_only_bytes(ckpt.entry(sh_u), elem_b);
            const uint64_t b_sd = linear_weight_only_bytes(ckpt.entry(sh_d), elem_b);
            core_off_b += b_sg + b_su + b_sd;
            core_max_op = std::max({core_max_op, lp.fuse_shared_gu ? (b_sg + b_su) : std::max(b_sg, b_su), b_sd});
        }
        core_b += linear_vram_bytes(ckpt.entry(sh_g), elem_b);
        core_b += linear_vram_bytes(ckpt.entry(sh_u), elem_b);
        core_b += linear_vram_bytes(ckpt.entry(sh_d), elem_b);

        lp.core_offload_bytes = core_off_b;
        lp.core_max_op_bytes = core_max_op;

        // Routed MoE full layer footprint + check if all experts share one sign_in with sh_g/sh_u
        uint64_t moe_b = 0;
        const auto& e0_gu = ckpt.entry(p + ".mlp.experts.0.gate_up");
        std::string gu_sk = e0_gu.sign_in;
        bool gu_shared_sign = !gu_sk.empty();
        for (int e = 0; e < num_experts; ++e) {
            const auto& egu = ckpt.entry(p + ".mlp.experts." + std::to_string(e) + ".gate_up");
            const auto& edn = ckpt.entry(p + ".mlp.experts." + std::to_string(e) + ".down");
            if (egu.sign_in != gu_sk) gu_shared_sign = false;
            moe_b += linear_vram_bytes(egu, elem_b) + linear_vram_bytes(edn, elem_b);
        }
        // Account for sign_in buffers
        moe_b += gu_shared_sign ? static_cast<uint64_t>(H) : static_cast<uint64_t>(num_experts) * H;
        moe_b += static_cast<uint64_t>(num_experts) * cfg.text.moe_intermediate_size;

        lp.shared_reuses_moe_a8 = gu_shared_sign &&
                                  ckpt.entry(sh_g).sign_in == gu_sk &&
                                  ckpt.entry(sh_u).sign_in == gu_sk;
        lp.core_bytes = core_b;
        lp.moe_full_bytes = moe_b;
        non_moe += core_b;
        plan.layers[li] = lp;
    }

    plan.non_moe_vram_bytes = non_moe;

    // 4. DeltaNet states + per-token KV cost + Static scratch workspace
    uint64_t conv_dim = static_cast<uint64_t>(cfg.text.conv_dim());
    uint64_t dn_state_per_layer =
        conv_dim * static_cast<uint64_t>(cfg.text.linear_conv_kernel_dim - 1) * elem_b +
        static_cast<uint64_t>(cfg.text.linear_num_value_heads) *
            cfg.text.linear_key_head_dim * cfg.text.linear_value_head_dim * 4ull;
    const uint64_t dn_state_total = static_cast<uint64_t>(n_lin_layers) * dn_state_per_layer;
    const int tw_layers = cfg.tower.shared_enrichment_layers + (cfg.tower.num_codebooks - 1);
    const uint64_t kv_per_tok_bytes =
        static_cast<uint64_t>(n_attn_layers) * 2ull *
            static_cast<uint64_t>(cfg.text.num_key_value_heads) * cfg.text.head_dim * elem_b +
        static_cast<uint64_t>(tw_layers) * 2ull *
            static_cast<uint64_t>(cfg.tower.n_local_heads) * cfg.tower.head_dim * elem_b;

    // Single-source-of-truth workspace layout shared identically with Drama3Engine & LinearScratch (P1-A)
    // 5. Available VRAM budget: combine CUDA/NVML live free, WDDM DXGI headroom, co-tenancy cushion, and explicit cap
    auto sat_sub_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > b) ? (a - b) : 0u;
    };
    uint64_t cuda_free = plan.gpu.cuda_mem_valid ? static_cast<uint64_t>(plan.gpu.free_bytes) : 0u;
    uint64_t dxgi_free = plan.gpu.dxgi_valid
        ? sat_sub_u64(static_cast<uint64_t>(plan.gpu.dxgi_local_budget),
                      static_cast<uint64_t>(plan.gpu.dxgi_local_usage))
        : cuda_free;
    if (req.extra_reclaimable_vram_bytes > 0) {
        if (plan.gpu.cuda_mem_valid) {
            const uint64_t cap_tot = static_cast<uint64_t>(plan.gpu.total_bytes);
            cuda_free = (cap_tot > 0)
                            ? std::min(cap_tot, cuda_free + req.extra_reclaimable_vram_bytes)
                            : (cuda_free + req.extra_reclaimable_vram_bytes);
        }
        if (plan.gpu.dxgi_valid) {
            const uint64_t cap_dxgi = static_cast<uint64_t>(plan.gpu.dxgi_local_budget);
            dxgi_free = (cap_dxgi > 0)
                            ? std::min(cap_dxgi, dxgi_free + req.extra_reclaimable_vram_bytes)
                            : (dxgi_free + req.extra_reclaimable_vram_bytes);
        } else {
            dxgi_free = cuda_free;
        }
    }
    uint64_t phys_avail = std::min(cuda_free, dxgi_free);
    // Unified Memory (APU / Strix Halo / Jetson): if integrated GPU reports only a small BIOS
    // VRAM carveout (< 25% of unified RAM), expand budget safely to the GTT/UMA pool so we stay
    // resident instead of redundantly offloading within the same physical RAM.
    if (plan.gpu.integrated && plan.host_mem.valid &&
        phys_avail < (plan.host_mem.total_phys_bytes / 4u)) {
        const uint64_t uma_cap = std::min(
            (plan.host_mem.total_phys_bytes * 3u) / 4u,
            sat_sub_u64(plan.host_mem.avail_phys_bytes, 2ull << 30));
        if (uma_cap > phys_avail) {
            phys_avail = uma_cap;
        }
    }

    plan.gpu_other_used_bytes = sat_sub_u64(plan.gpu.used_vram_bytes(), req.extra_reclaimable_vram_bytes);
    plan.gpu_shared_detected = (req.vram_budget_override == 0) &&
                               plan.gpu.has_competing_workload(req.extra_reclaimable_vram_bytes);

    // When NVML reports free VRAM before our primary CUDA context (~380-430 MiB) is initialized on this
    // GPU, account for that incoming context overhead upfront so shared-GPU safety margins stay accurate!
    if (plan.gpu.nvml_mem_valid && !plan.gpu.integrated && plan.gpu.process_vram_bytes == 0 &&
        req.vram_budget_override == 0 && phys_avail > (1536ull << 20)) {
        phys_avail = sat_sub_u64(phys_avail, 400ull << 20);
    }

    uint64_t eff_reserve = req.vram_reserve_bytes;
    uint64_t raw_avail = phys_avail;
    if (req.vram_budget_override > 0) {
        raw_avail = std::min(phys_avail, req.vram_budget_override);
        eff_reserve = std::min<uint64_t>(eff_reserve, std::max<uint64_t>(160ull << 20, raw_avail / 12u));
    } else if (plan.gpu_shared_detected) {
        // Co-tenancy anti-contention cushion: leave breathing room for active competing jobs (e.g. ComfyUI)
        uint64_t co_res = (raw_avail >= (8ull << 30))
                              ? (1024ull << 20)
                              : (raw_avail >= (4ull << 30))
                                    ? (768ull << 20)
                                    : std::max<uint64_t>(384ull << 20, raw_avail / 6u);
        co_res = std::min<uint64_t>(co_res, raw_avail / 3u);
        eff_reserve = std::max(eff_reserve, co_res);
    } else if (plan.gpu.dxgi_valid) {
        const uint64_t wddm_res = (raw_avail <= (4600ull << 20))
                                      ? std::max<uint64_t>(224ull << 20, raw_avail / 10u)
                                      : std::max<uint64_t>(eff_reserve, static_cast<uint64_t>(plan.gpu.dxgi_local_budget) / 10u);
        eff_reserve = wddm_res;
    } else if (raw_avail <= (2600ull << 20)) {
        eff_reserve = std::min<uint64_t>(eff_reserve, 160ull << 20);
    } else if (raw_avail <= (6ull << 30)) {
        eff_reserve = std::min<uint64_t>(eff_reserve, 256ull << 20);
    }
    plan.available_vram_bytes = raw_avail;

    // Auto-scale prefill chunk on low-VRAM or shared GPUs to shrink activation scratch (~115 MiB)
    // and keep compute slices short so competing GPU workloads stay responsive.
    if (raw_avail < (4600ull << 20)) {
        plan.prefill_chunk = std::min(plan.prefill_chunk, 16);
    } else if (plan.gpu_shared_detected && raw_avail < (7ull << 30)) {
        plan.prefill_chunk = std::min(plan.prefill_chunk, 32);
    }
    // Check whether any quantized non-expert linear requires w_deq fallback at M <= 16 (unrotated plain8/packed or non-128 int8row_sym).
    bool has_unrotated_quant = false;
    for (const auto& t : ckpt.tensors()) {
        if (t.name == "lm_head.weight" || t.name.find(".mlp.experts.") != std::string::npos) continue;
        if ((t.kind == "plain8" || t.kind == "packed") && (t.rot_in != 128 || t.sign_in.empty())) {
            has_unrotated_quant = true;
            break;
        }
        if (t.kind == "int8row_sym" && (t.shape.size() < 2 || (t.shape[1] % 128) != 0)) {
            has_unrotated_quant = true;
            break;
        }
    }
    const bool need_w_deq = (plan.prefill_chunk > 16) || has_unrotated_quant;
    plan.workspace = compute_workspace_layout(cfg, plan.prefill_chunk, 0, need_w_deq);
    plan.workspace_vram_bytes = plan.workspace.total_bytes;

    // Pre-sum MoE footprint so auto max_seq_len can safely expand 2048 -> 4096 (+92 MiB KV)
    // ONLY when the model fits 100% resident with comfortable headroom (never costing an LRU slot).
    const int top_k = cfg.text.num_experts_per_tok;
    uint64_t sum_per_exp = 0;
    uint64_t max_per_exp = 0;
    uint64_t total_all_moe = 0;
    for (int li = 0; li < num_layers; ++li) {
        const uint64_t per_e = std::max<uint64_t>(1, (plan.layers[li].moe_full_bytes + num_experts - 1) / num_experts);
        sum_per_exp += per_e;
        max_per_exp = std::max(max_per_exp, per_e);
        total_all_moe += plan.layers[li].moe_full_bytes;
    }

    // Compute exact checkpoint-level VRAM bounds (minimum feasible offload floor & 100% resident requirement)
    // once from manifest data so UI sliders and server telemetry stay 100% data-driven (SSOT).
    {
        uint64_t total_tw_offload = 0;
        uint64_t max_all_stage_op = 0;
        for (int ti = 0; ti < n_tw_total; ++ti) {
            total_tw_offload += tw_offload_bytes[static_cast<size_t>(ti)];
            max_all_stage_op = std::max(max_all_stage_op, tw_max_op_bytes[static_cast<size_t>(ti)]);
        }
        uint64_t total_core_offload = 0;
        for (int li = 0; li < num_layers; ++li) {
            total_core_offload += plan.layers[li].core_offload_bytes;
            max_all_stage_op = std::max(max_all_stage_op, plan.layers[li].core_max_op_bytes);
        }
        const uint64_t min_non_moe = sat_sub_u64(plan.non_moe_vram_bytes, total_tw_offload + total_core_offload);
        const int min_seq = (req.max_seq_len > 0) ? std::max(128, req.max_seq_len) : 1024;
        const uint64_t min_kv = dn_state_total + static_cast<uint64_t>(min_seq) * kv_per_tok_bytes;
        const int min_pf = std::min(std::clamp(req.prefill_chunk, 16, 256), 16);
        const uint64_t min_ws = compute_workspace_layout(
            cfg, min_pf, static_cast<size_t>(max_all_stage_op), (min_pf > 16) || has_unrotated_quant).total_bytes;
        const uint64_t min_moe_shared = 2ull * static_cast<uint64_t>(top_k) * max_per_exp;
        const uint64_t min_base = plan.embed_vram_bytes + min_non_moe + min_kv + min_ws + min_moe_shared;
        const uint64_t min_res_floor = std::min<uint64_t>(req.vram_reserve_bytes, 160ull << 20);
        const uint64_t min_by_floor = min_base + min_res_floor;
        const uint64_t min_by_ratio = (min_base * 12ull + 10ull) / 11ull; // Solves B - B/12 >= min_base
        const uint64_t min_by_cap = min_base + req.vram_reserve_bytes;
        plan.min_vram_bytes = std::max<uint64_t>(
            1024ull << 20, std::max(min_by_floor, std::min(min_by_ratio, min_by_cap)));

        const int full_seq = (req.max_seq_len > 0) ? std::max(128, req.max_seq_len) : 2048;
        const uint64_t full_kv = dn_state_total + static_cast<uint64_t>(full_seq) * kv_per_tok_bytes;
        const int full_pf = std::clamp(req.prefill_chunk, 16, 256);
        const uint64_t full_ws = compute_workspace_layout(
            cfg, full_pf, 0, (full_pf > 16) || has_unrotated_quant).total_bytes;
        plan.full_resident_vram_bytes =
            plan.embed_vram_bytes + plan.non_moe_vram_bytes + total_all_moe +
            full_kv + full_ws + req.vram_reserve_bytes;
    }

    if (req.max_seq_len > 0) {
        plan.max_seq_len = std::max(128, req.max_seq_len);
    } else {
        const uint64_t fixed_4096 = plan.embed_vram_bytes + plan.non_moe_vram_bytes +
                                    dn_state_total + 4096ull * kv_per_tok_bytes +
                                    plan.workspace_vram_bytes + eff_reserve;
        constexpr uint64_t kAuto4096Headroom = 256ull << 20;
        const bool can_4096 =
            !plan.gpu_shared_detected &&
            (fixed_4096 <= raw_avail) &&
            (total_all_moe <= (raw_avail - fixed_4096)) &&
            (kAuto4096Headroom <= (raw_avail - fixed_4096 - total_all_moe));
        if (can_4096) {
            plan.max_seq_len = 4096;
        } else if (raw_avail < (2600ull << 20)) {
            plan.max_seq_len = 1024;
        } else {
            plan.max_seq_len = 2048;
        }
    }
    plan.kv_state_vram_bytes = dn_state_total + static_cast<uint64_t>(plan.max_seq_len) * kv_per_tok_bytes;

    // 6. Bandwidth-Optimal Progressive Low-VRAM Offloading (zero impact on >= 5 GiB GPUs!)
    //    Every 1 MiB of VRAM given to Audio Tower / Core saves 1.00 MiB/step of PCIe traffic,
    //    whereas a starved 8-slot per-layer MoE LRU (~305 MiB) saves only ~0.15 MiB/step per MiB!
    //    Therefore, when full resident Tower+Core+per-layer MoE doesn't fit:
    //      Tier 1.5: Switch MoE to 2-bank ping-pong shared pool (~17 MiB vs ~305 MiB -> saves 2+ Tower layers!)
    //      Tier 2:   Audio Tower progressive CPU-streaming offload (0..13 layers, ~156 MiB/layer)
    //      Tier 3:   Backbone Core progressive CPU-streaming offload (0..40 layers, ~34 MiB/layer)
    //      Tier 4:   ctx=1024 fallback if still tight
    uint64_t non_moe_gpu = plan.non_moe_vram_bytes;
    uint64_t w_stage_req = 0;

    auto recalc_fixed_and_min_moe = [&]() -> std::pair<uint64_t, uint64_t> {
        plan.workspace = compute_workspace_layout(cfg, plan.prefill_chunk, static_cast<size_t>(w_stage_req), need_w_deq);
        plan.workspace_vram_bytes = plan.workspace.total_bytes;
        const uint64_t fixed = plan.embed_vram_bytes + non_moe_gpu +
                               plan.kv_state_vram_bytes + plan.workspace_vram_bytes +
                               eff_reserve;
        const uint64_t min_moe = plan.moe_shared_pool
                                     ? (2ull * static_cast<uint64_t>(top_k) * max_per_exp)
                                     : (static_cast<uint64_t>(top_k) * sum_per_exp);
        return {fixed, min_moe};
    };

    auto [fixed_need, min_moe_need] = recalc_fixed_and_min_moe();

    // Tier 1.5: Switch MoE to 2-bank ping-pong shared streaming pool (~17 MiB) BEFORE spilling any Tower/Core!
    if (fixed_need > raw_avail || min_moe_need > (raw_avail - fixed_need)) {
        plan.moe_shared_pool = true;
        std::tie(fixed_need, min_moe_need) = recalc_fixed_and_min_moe();
    }

    // Tier 2: Progressively offload Audio Tower layers (back-to-front) until we fit
    for (int ti = n_tw_total - 1; ti >= 0 && (fixed_need > raw_avail || min_moe_need > (raw_avail - fixed_need)); --ti) {
        if (tw_offload_bytes[static_cast<size_t>(ti)] == 0) continue;
        plan.tower_layer_offloaded[static_cast<size_t>(ti)] = true;
        non_moe_gpu = sat_sub_u64(non_moe_gpu, tw_offload_bytes[static_cast<size_t>(ti)]);
        w_stage_req = std::max(w_stage_req, tw_max_op_bytes[static_cast<size_t>(ti)]);
        ++plan.offloaded_tower_layers;
        std::tie(fixed_need, min_moe_need) = recalc_fixed_and_min_moe();
    }

    // Tier 3: Progressively offload Backbone Core layers (back-to-front) until we fit
    for (int li = num_layers - 1; li >= 0 && (fixed_need > raw_avail || min_moe_need > (raw_avail - fixed_need)); --li) {
        if (plan.layers[li].core_offload_bytes == 0) continue;
        plan.layers[li].core_offloaded = true;
        non_moe_gpu = sat_sub_u64(non_moe_gpu, plan.layers[li].core_offload_bytes);
        w_stage_req = std::max(w_stage_req, plan.layers[li].core_max_op_bytes);
        ++plan.offloaded_core_layers;
        std::tie(fixed_need, min_moe_need) = recalc_fixed_and_min_moe();
    }

    // Tier 4: Optional ctx=1024 fallback for ultra-tight (<1.5 GiB) GPUs
    if ((fixed_need > raw_avail || min_moe_need > (raw_avail - fixed_need)) &&
        req.max_seq_len == 0 && plan.max_seq_len > 1024) {
        plan.max_seq_len = 1024;
        plan.kv_state_vram_bytes = dn_state_total + static_cast<uint64_t>(plan.max_seq_len) * kv_per_tok_bytes;
        std::tie(fixed_need, min_moe_need) = recalc_fixed_and_min_moe();
    }

    plan.non_moe_vram_bytes = non_moe_gpu;
    plan.max_offloaded_linear_bytes = w_stage_req;

    // Final strict minimum check
    if (fixed_need > raw_avail || min_moe_need > (raw_avail - fixed_need)) {
        const double need_gib = static_cast<double>(fixed_need + min_moe_need) / (1024.0 * 1024.0 * 1024.0);
        const double avail_gib = static_cast<double>(raw_avail) / (1024.0 * 1024.0 * 1024.0);
        std::ostringstream err;
        err << std::fixed << std::setprecision(2)
            << "Insufficient VRAM even at maximum CPU offload: need >= " << need_gib
            << " GiB (fixed+reserve=" << (static_cast<double>(fixed_need) / (1024.0 * 1024.0 * 1024.0))
            << " GiB, min_moe=" << (static_cast<double>(min_moe_need) / (1024.0 * 1024.0 * 1024.0))
            << " GiB), available=" << avail_gib << " GiB.";
        throw std::runtime_error(err.str());
    }

    const uint64_t moe_budget = raw_avail - fixed_need;
    uint64_t moe_used = 0;
    int res_count = 0;

    if (plan.moe_shared_pool) {
        for (int li = 0; li < num_layers; ++li) {
            plan.layers[li].moe_resident = false;
            plan.layers[li].moe_lru_slots = top_k;
        }
        moe_used = min_moe_need;
        res_count = 0;
    } else if (total_all_moe <= moe_budget && !plan.any_linear_offloaded()) {
        // 100% GPU-resident fast path (enables Single CUDA Graph!)
        for (int li = 0; li < num_layers; ++li) {
            plan.layers[li].moe_resident = true;
            plan.layers[li].moe_lru_slots = 0;
        }
        moe_used = total_all_moe;
        res_count = num_layers;
    } else {
        // P1-02 + Healthy Working-Set Policy:
        // First reserve a healthy LRU floor (target >= max(80, 4*top_k) slots when affordable) across
        // EVERY layer so offloaded layers achieve high hit rates (~82-88%+) & fast Expert-Wave prefill,
        // then promote layers to 100% resident using ONLY exact incremental promotion cost!
        const int target_healthy = std::min(num_experts, std::max(80, 4 * top_k));
        const int max_uniform_slots = static_cast<int>(moe_budget / std::max<uint64_t>(1, sum_per_exp));
        const int base_slots = std::clamp(max_uniform_slots, top_k, target_healthy);

        uint64_t reserved_base = 0;
        std::vector<uint64_t> layer_base_b(num_layers, 0);
        for (int li = 0; li < num_layers; ++li) {
            const uint64_t per_e = std::max<uint64_t>(1, (plan.layers[li].moe_full_bytes + num_experts - 1) / num_experts);
            layer_base_b[li] = std::min(plan.layers[li].moe_full_bytes, static_cast<uint64_t>(base_slots) * per_e);
            plan.layers[li].moe_resident = false;
            plan.layers[li].moe_lru_slots = base_slots;
            reserved_base += layer_base_b[li];
        }

        uint64_t rem = sat_sub_u64(moe_budget, reserved_base);
        for (int li = 0; li < num_layers; ++li) {
            const uint64_t promo_cost = sat_sub_u64(plan.layers[li].moe_full_bytes, layer_base_b[li]);
            if (promo_cost <= rem) {
                plan.layers[li].moe_resident = true;
                plan.layers[li].moe_lru_slots = 0;
                rem -= promo_cost;
                ++res_count;
            }
        }

        // Distribute remaining budget evenly as extra LRU slots across the offloaded layers
        uint64_t off_per_exp_sum = 0;
        for (int li = 0; li < num_layers; ++li) {
            if (!plan.layers[li].moe_resident) {
                off_per_exp_sum += std::max<uint64_t>(1, (plan.layers[li].moe_full_bytes + num_experts - 1) / num_experts);
            }
        }
        int extra_slots = (off_per_exp_sum > 0) ? static_cast<int>(rem / off_per_exp_sum) : 0;
        for (int li = 0; li < num_layers; ++li) {
            if (plan.layers[li].moe_resident) {
                moe_used += plan.layers[li].moe_full_bytes;
            } else {
                const int final_s = std::clamp(base_slots + extra_slots, top_k, num_experts);
                plan.layers[li].moe_lru_slots = final_s;
                const uint64_t per_e = std::max<uint64_t>(1, (plan.layers[li].moe_full_bytes + num_experts - 1) / num_experts);
                moe_used += std::min(plan.layers[li].moe_full_bytes, static_cast<uint64_t>(final_s) * per_e);
            }
        }
    }

    plan.resident_moe_layers = res_count;
    plan.offloaded_moe_layers = num_layers - res_count;

    plan.moe_vram_bytes = moe_used;
    plan.estimated_peak_vram_bytes = plan.embed_vram_bytes + plan.non_moe_vram_bytes +
                                     plan.moe_vram_bytes + plan.kv_state_vram_bytes +
                                     plan.workspace_vram_bytes;
    return plan;
}

WorkspaceLayout compute_workspace_layout(
    const Drama3Config& cfg,
    int prefill_chunk,
    size_t w_stage_bytes,
    bool need_w_deq
) noexcept {
    const auto& tc = cfg.text;
    const auto& ac = cfg.tower;
    WorkspaceLayout lo;
    lo.prefill_chunk = std::clamp(prefill_chunk, 16, 256);
    lo.w_stage_bytes = w_stage_bytes;

    const int H = tc.hidden_size;
    const int I = tc.moe_intermediate_size;
    const int bb_qkvz_N = tc.conv_dim() + tc.val_dim();
    const int bb_qkv_N = tc.q_dim() * (tc.attn_output_gate ? 2 : 1) + 2 * tc.kv_dim();
    const int tw_qkv_N = ac.q_dim() * (ac.attention_output_gate ? 2 : 1) + 2 * ac.kv_dim();
    const int tw_w13_N = 2 * ac.intermediate_size;
    const int cand_N = 1 + ac.vocab_size + 2;

    // P0-B & P1-A: Every projection's N and K included explicitly (including tower QKV & moe_intermediate_size!)
    lo.max_proj_N = std::max({bb_qkvz_N, bb_qkv_N, tw_qkv_N, tw_w13_N, 2 * I, cand_N, H});
    lo.max_proj_K = std::max({H, tc.val_dim(), tc.q_dim(), ac.q_dim(), ac.intermediate_size, 2 * ac.dim, I});

    const uint64_t C = static_cast<uint64_t>(lo.prefill_chunk);
    const uint64_t Hu = static_cast<uint64_t>(H);
    const uint64_t Iu = static_cast<uint64_t>(I);
    const uint64_t Eu = static_cast<uint64_t>(tc.num_experts);
    const uint64_t Ku = static_cast<uint64_t>(tc.num_experts_per_tok);
    const uint64_t Pu = C * Ku;
    const uint64_t conv_dim = static_cast<uint64_t>(tc.conv_dim());
    const uint64_t val_dim = static_cast<uint64_t>(tc.val_dim());
    const uint64_t q_dim = static_cast<uint64_t>(std::max(tc.q_dim(), ac.q_dim()));

    // Tight split-K scratch covering all reachable linear (M<=16) and MoE (M==1, P=top_k) dispatches
    const size_t sk_lin = fitq2_splitk_scratch_bytes(std::min(lo.prefill_chunk, 16), lo.max_proj_N, lo.max_proj_K, 8);
    const size_t sk_moe = fitq2_splitk_scratch_bytes(tc.num_experts_per_tok, std::max(2 * I, H), std::max(H, I), 4);
    lo.splitk_bytes = std::max(sk_lin, sk_moe);

    if (need_w_deq) {
        // Exact largest single linear op weight dequantization buffer (N * K * 2 bytes) -> guarantees zero cudaMalloc in forward()!
        const uint64_t max_wdeq_elems = std::max<uint64_t>({
            static_cast<uint64_t>(bb_qkvz_N) * Hu,
            static_cast<uint64_t>(bb_qkv_N) * Hu,
            static_cast<uint64_t>(tw_qkv_N) * static_cast<uint64_t>(ac.dim),
            static_cast<uint64_t>(tw_w13_N) * static_cast<uint64_t>(ac.dim),
            static_cast<uint64_t>(ac.dim) * static_cast<uint64_t>(ac.intermediate_size),
            static_cast<uint64_t>(ac.dim) * (2u * static_cast<uint64_t>(ac.dim)),
            Hu * val_dim,
            Hu * static_cast<uint64_t>(tc.q_dim()),
            static_cast<uint64_t>(ac.dim) * static_cast<uint64_t>(ac.q_dim()),
            2u * Iu * Hu,
        });
        lo.w_deq_bytes = static_cast<size_t>(std::max<uint64_t>(max_wdeq_elems * 2u, 48ull << 20));
        lo.y_tilde_bytes = static_cast<size_t>(C * static_cast<uint64_t>(lo.max_proj_N) * 2u);
    } else {
        lo.w_deq_bytes = 0;
        lo.y_tilde_bytes = 0;
    }

    uint64_t total = 0;
    total += C * static_cast<uint64_t>(lo.max_proj_K) + 2u * C * (static_cast<uint64_t>(lo.max_proj_K) / 128u) * 4u;
    total += lo.splitk_bytes;
    total += C * static_cast<uint64_t>(lo.max_proj_K) * 2u; // x_hat
    total += lo.w_deq_bytes;
    total += lo.w_stage_bytes;
    total += lo.y_tilde_bytes;

    // Engine static activation / decode / MoE / Tower scratch buffers
    total += 4u * C * Hu * 2u;                              // text_emb, x, h, block_out
    total += C * static_cast<uint64_t>(lo.max_proj_N) * 2u; // qkvz
    total += C * (val_dim + 2u * tc.kv_dim() + 2u * q_dim + conv_dim) * 2u;
    total += C * val_dim * 6u;                              // dn_y_f32 (4B) + dn_ynorm (2B)
    total += C * Eu * 2u + Pu * 10u;                        // router + topk
    total += C * (2u * std::max<uint64_t>(2 * Iu, ac.intermediate_size) + Hu) * 2u;
    total += Pu * (Hu + Iu) + Pu * ((Hu / 128u) + (Iu / 128u)) * 8u; // MoE A8 + scales/sums
    total += Pu * (2u * Iu + Hu) * 2u + Pu * 32u + (Eu + Pu) * 12u;  // MoE out + sort tiles
    total += 5u * C * static_cast<uint64_t>(ac.dim) * 2u;            // Tower scratch
    total += (16ull << 20);                                          // allocator alignment/decode-state cushion
    lo.total_bytes = total;
    return lo;
}

std::string ExecutionPlan::summary() const {
    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    int lru_s = 0;
    for (const auto& lp : layers) {
        if (!lp.moe_resident) { lru_s = lp.moe_lru_slots; break; }
    }
    oss << "GPU[" << device_index << "] " << gpu.name << " (" << gpu.arch_name
        << (gpu.integrated ? ", UMA" : "")
        << (gpu_shared_detected ? ", shared" : "") << ")"
        << " | dtype=" << (compute_dtype == DTYPE_BF16 ? "BF16" : "FP16")
        << " | embed=" << (embed_on_cpu ? ("cpu_int8+" + std::to_string(static_cast<int>(mib(embed_vram_bytes) + 0.5)) + "MiB_cand") : "gpu");
    if (moe_shared_pool) {
        oss << " | MoE=0/" << layers.size() << " (shared_pool 2x)";
    } else {
        oss << " | MoE=" << resident_moe_layers << "/" << layers.size() << " resident";
        if (offloaded_moe_layers > 0) {
            oss << " (" << offloaded_moe_layers << " offloaded, lru=" << lru_s << "/" << num_experts << ")";
        }
    }
    if (offloaded_tower_layers > 0) {
        oss << " | Tower=" << (total_tower_layers - offloaded_tower_layers) << "/" << total_tower_layers << " resident";
    }
    if (offloaded_core_layers > 0) {
        oss << " | Core=" << (static_cast<int>(layers.size()) - offloaded_core_layers) << "/" << layers.size() << " resident";
    }
    oss << " | ctx=" << max_seq_len
        << " | est_vram=" << gib(estimated_peak_vram_bytes) << " GiB"
        << " (avail=" << gib(available_vram_bytes) << " GiB, non_moe=" << gib(non_moe_vram_bytes)
        << "G, moe=" << gib(moe_vram_bytes) << "G, kv=" << gib(kv_state_vram_bytes) << "G)";
    return oss.str();
}

} // namespace say_a::fitq2
