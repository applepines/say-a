// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "engine_internal.h"

namespace say_a::fitq2 {
using namespace engine_detail;

Drama3Engine::Drama3Engine(std::shared_ptr<const Drama3Model> model)
    : model_(std::move(model)),
      stream_(model_ ? model_->plan.device_index : -1),
      aux_stream_(model_ ? model_->plan.device_index : -1),
      copy_stream_(model_ ? model_->plan.device_index : -1) {
    if (!model_) throw std::runtime_error("Drama3Engine: null model");
    dtype_ = model_->dtype;
    max_seq_len_ = model_->plan.max_seq_len;
    prefill_chunk_ = model_->plan.prefill_chunk;
    max_taken_steps_ = max_seq_len_;
    // Query live post-load Host RAM (after offloaded CPU experts are resident) to bound prefix cache safely.
    const HostMemoryInfo live_host = query_host_memory();
    if (live_host.valid) {
        constexpr uint64_t kMinRamForPrefixCache = 4ull << 30;
        if (live_host.avail_phys_bytes >= kMinRamForPrefixCache) {
            prefix_cache_max_bytes_ = static_cast<size_t>(std::min<uint64_t>(
                768ull << 20, live_host.avail_phys_bytes / 8u));
        } else {
            prefix_cache_max_bytes_ = 0;
        }
    } else {
        prefix_cache_max_bytes_ = 512ull << 20;
    }
    allocate_caches_and_workspace();
    reset_caches();
}

Drama3Engine::~Drama3Engine() {
    CudaDeviceGuard guard(model_->plan.device_index);
    destroy_graph();
    if (ev_fork_) { (void)cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { (void)cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (ev_topk_ready_) { (void)cudaEventDestroy(ev_topk_ready_); ev_topk_ready_ = nullptr; }
    if (ev_h2d_done_) { (void)cudaEventDestroy(ev_h2d_done_); ev_h2d_done_ = nullptr; }
}

void Drama3Engine::destroy_graph() noexcept {
    if (decode_graph_exec_) {
        (void)cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
        (void)cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
    for (auto& ex : split_graph_.pre_execs) {
        if (ex) (void)cudaGraphExecDestroy(ex);
    }
    for (auto& g : split_graph_.pre_graphs) {
        if (g) (void)cudaGraphDestroy(g);
    }
    for (auto& ex : split_graph_.shared_execs) {
        if (ex) (void)cudaGraphExecDestroy(ex);
    }
    for (auto& g : split_graph_.shared_graphs) {
        if (g) (void)cudaGraphDestroy(g);
    }
    if (split_graph_.tail_exec) {
        (void)cudaGraphExecDestroy(split_graph_.tail_exec);
        split_graph_.tail_exec = nullptr;
    }
    if (split_graph_.tail_graph) {
        (void)cudaGraphDestroy(split_graph_.tail_graph);
        split_graph_.tail_graph = nullptr;
    }
    split_graph_.eager_prefix = false;
    split_graph_.offloaded_layers.clear();
    split_graph_.pre_execs.clear();
    split_graph_.pre_graphs.clear();
    split_graph_.shared_execs.clear();
    split_graph_.shared_graphs.clear();
    graph_sig_.valid = false;
}

void Drama3Engine::allocate_caches_and_workspace() {
    CudaDeviceGuard guard(model_->plan.device_index);
    ENG_CHECK_CUDA(guard.status());

    const auto& tc = model_->cfg.text;
    const auto& ac = model_->cfg.tower;
    const int H = tc.hidden_size;
    const int E = tc.num_experts;
    const int top_k = tc.num_experts_per_tok;
    const int I = tc.moe_intermediate_size;
    const int C_chunk = prefill_chunk_;
    const int P_max = C_chunk * top_k;
    const int frame_cols = 1 + ac.num_codebooks;
    const int conv_dim = tc.conv_dim();

    // 1. Backbone caches
    layer_cache_slot_.resize(tc.num_hidden_layers);
    int dn_idx = 0, kv_idx = 0;
    for (int li = 0; li < tc.num_hidden_layers; ++li) {
        if (model_->layers[li].is_linear_attn) {
            layer_cache_slot_[li] = dn_idx++;
            DeviceBuffer cs, ss;
            ENG_CHECK_CUDA(cs.allocate(static_cast<size_t>(conv_dim) * (tc.linear_conv_kernel_dim - 1) * 2));
            ENG_CHECK_CUDA(ss.allocate(static_cast<size_t>(tc.linear_num_value_heads) *
                                       tc.linear_key_head_dim * tc.linear_value_head_dim * sizeof(float)));
            dn_conv_states_.push_back(std::move(cs));
            dn_ssm_states_.push_back(std::move(ss));
        } else {
            layer_cache_slot_[li] = kv_idx++;
            DeviceBuffer kc, vc;
            size_t kv_bytes = static_cast<size_t>(tc.num_key_value_heads) * max_seq_len_ * tc.head_dim * 2;
            ENG_CHECK_CUDA(kc.allocate(kv_bytes));
            ENG_CHECK_CUDA(vc.allocate(kv_bytes));
            bb_k_caches_.push_back(std::move(kc));
            bb_v_caches_.push_back(std::move(vc));
        }
    }
    ENG_CHECK_CUDA(d_bb_pos_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_bb_seqlen_.allocate(sizeof(int64_t)));

    // 2. Tower KV caches (4 shared + 9 residual = 13 layers)
    int n_tw = ac.shared_enrichment_layers + (ac.num_codebooks - 1);
    size_t tw_kv_bytes = static_cast<size_t>(ac.n_local_heads) * max_seq_len_ * ac.head_dim * 2;
    for (int i = 0; i < n_tw; ++i) {
        DeviceBuffer kc, vc;
        ENG_CHECK_CUDA(kc.allocate(tw_kv_bytes));
        ENG_CHECK_CUDA(vc.allocate(tw_kv_bytes));
        tw_k_caches_.push_back(std::move(kc));
        tw_v_caches_.push_back(std::move(vc));
    }
    ENG_CHECK_CUDA(d_tw_pos_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_tw_seqlen_.allocate(sizeof(int64_t)));

    // 3. Static decode state
    ENG_CHECK_CUDA(d_step_.allocate(sizeof(int32_t)));
    ENG_CHECK_CUDA(d_seed_.allocate(sizeof(int32_t)));
    ENG_CHECK_CUDA(d_hidden_.allocate(static_cast<size_t>(H) * 2));
    ENG_CHECK_CUDA(d_prev_frame_.allocate(static_cast<size_t>(frame_cols) * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_clean_frame_.allocate(static_cast<size_t>(frame_cols) * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_history_.allocate(static_cast<size_t>(kMaxRasWindow) * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_taken_.allocate(static_cast<size_t>(max_taken_steps_) * frame_cols * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_done_mask_.allocate(sizeof(uint8_t)));
    ENG_CHECK_CUDA(h_done_pinned_.allocate(sizeof(uint8_t)));

    ENG_CHECK_CUDA(d_logits_main_.allocate(model_->candidates_cpu.size() * 2));
    ENG_CHECK_CUDA(d_logits_cb_.allocate(static_cast<size_t>(ac.vocab_size) * 2));
    ENG_CHECK_CUDA(d_draw_cand_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_retry_cand_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_main_cand_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_main_tok_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_c0_.allocate(sizeof(int64_t)));
    ENG_CHECK_CUDA(d_cb_sampled_.allocate(sizeof(int64_t)));

    // 4. Shared prefill/decode activation & linear scratch (exact single-source-of-truth WorkspaceLayout -> P1-A!)
    const WorkspaceLayout& ws = model_->plan.workspace;
    const int max_proj_N = ws.max_proj_N;
    lin_scratch_.ensure_allocated(ws, model_->plan.pinned_staging_cap_bytes, model_->plan.device_index);

    // Lightweight CUDA events + tiny M=1 Shared Expert scratch (<128 KiB) for multi-stream DAG & offload overlap
    ENG_CHECK_CUDA(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    ENG_CHECK_CUDA(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
    ENG_CHECK_CUDA(cudaEventCreateWithFlags(&ev_topk_ready_, cudaEventDisableTiming));
    ENG_CHECK_CUDA(cudaEventCreateWithFlags(&ev_h2d_done_, cudaEventDisableTiming));
    {
        const int sh_max_k = std::max(H, I);
        const int sh_max_n = std::max(2 * I, H);
        ENG_CHECK_CUDA(sh_lin_scratch_.a_q.allocate(static_cast<size_t>(sh_max_k)));
        ENG_CHECK_CUDA(sh_lin_scratch_.a_scale.allocate(static_cast<size_t>(sh_max_k / 128) * sizeof(float)));
        ENG_CHECK_CUDA(sh_lin_scratch_.a_sum.allocate(static_cast<size_t>(sh_max_k / 128) * sizeof(int32_t)));
        const size_t sh_sk = fitq2_splitk_scratch_bytes(1, sh_max_n, sh_max_k, 8);
        if (sh_sk > 0) {
            ENG_CHECK_CUDA(sh_lin_scratch_.splitk.allocate(sh_sk));
        }
    }

    ENG_CHECK_CUDA(d_text_emb_.allocate(static_cast<size_t>(C_chunk) * H * 2));
    ENG_CHECK_CUDA(d_x_buf_.allocate(static_cast<size_t>(C_chunk) * H * 2));
    ENG_CHECK_CUDA(d_h_buf_.allocate(static_cast<size_t>(C_chunk) * H * 2));
    ENG_CHECK_CUDA(d_block_out_.allocate(static_cast<size_t>(C_chunk) * H * 2));
    ENG_CHECK_CUDA(d_carry_h_.allocate(static_cast<size_t>(H) * 2));

    ENG_CHECK_CUDA(d_qkvz_.allocate(static_cast<size_t>(C_chunk) * max_proj_N * 2));
    ENG_CHECK_CUDA(d_z_sep_.allocate(static_cast<size_t>(C_chunk) * tc.val_dim() * 2));
    ENG_CHECK_CUDA(d_k_sep_.allocate(static_cast<size_t>(C_chunk) * tc.kv_dim() * 2));
    ENG_CHECK_CUDA(d_v_sep_.allocate(static_cast<size_t>(C_chunk) * tc.kv_dim() * 2));
    ENG_CHECK_CUDA(d_q_prepped_.allocate(static_cast<size_t>(C_chunk) * std::max(tc.q_dim(), ac.q_dim()) * 2));
    ENG_CHECK_CUDA(d_attn_raw_.allocate(static_cast<size_t>(C_chunk) * std::max(tc.q_dim(), ac.q_dim()) * 2));
    ENG_CHECK_CUDA(d_a_proj_.allocate(static_cast<size_t>(C_chunk) * tc.linear_num_value_heads * 2));
    ENG_CHECK_CUDA(d_b_proj_.allocate(static_cast<size_t>(C_chunk) * tc.linear_num_value_heads * 2));
    ENG_CHECK_CUDA(d_dn_g_.allocate(static_cast<size_t>(C_chunk) * tc.linear_num_value_heads * sizeof(float)));
    ENG_CHECK_CUDA(d_dn_beta_.allocate(static_cast<size_t>(C_chunk) * tc.linear_num_value_heads * sizeof(float)));
    ENG_CHECK_CUDA(d_qkv_act_.allocate(static_cast<size_t>(C_chunk) * conv_dim * 2));
    ENG_CHECK_CUDA(d_dn_y_f32_.allocate(static_cast<size_t>(C_chunk) * tc.val_dim() * sizeof(float)));
    ENG_CHECK_CUDA(d_dn_ynorm_.allocate(static_cast<size_t>(C_chunk) * tc.val_dim() * 2));

    // MoE workspace
    ENG_CHECK_CUDA(d_router_logits_.allocate(static_cast<size_t>(C_chunk) * E * 2));
    ENG_CHECK_CUDA(d_topk_w_.allocate(static_cast<size_t>(P_max) * 2));
    ENG_CHECK_CUDA(d_topk_ids_.allocate(static_cast<size_t>(P_max) * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_sh_gu_.allocate(static_cast<size_t>(C_chunk) * std::max(2 * I, ac.intermediate_size) * 2));
    ENG_CHECK_CUDA(d_sh_mid_.allocate(static_cast<size_t>(C_chunk) * std::max(I, ac.intermediate_size) * 2));
    ENG_CHECK_CUDA(d_sh_out_.allocate(static_cast<size_t>(C_chunk) * H * 2));
    ENG_CHECK_CUDA(d_sh_gate_.allocate(static_cast<size_t>(C_chunk) * 2));

    ENG_CHECK_CUDA(d_moe_x_aq_.allocate(static_cast<size_t>(P_max) * H));
    ENG_CHECK_CUDA(d_moe_x_sc_.allocate(static_cast<size_t>(P_max) * (H / 128) * sizeof(float)));
    ENG_CHECK_CUDA(d_moe_x_sum_.allocate(static_cast<size_t>(P_max) * (H / 128) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_moe_gu_out_.allocate(static_cast<size_t>(P_max) * (2 * I) * 2));
    ENG_CHECK_CUDA(d_moe_mid_aq_.allocate(static_cast<size_t>(P_max) * I));
    ENG_CHECK_CUDA(d_moe_mid_sc_.allocate(static_cast<size_t>(P_max) * (I / 128) * sizeof(float)));
    ENG_CHECK_CUDA(d_moe_mid_sum_.allocate(static_cast<size_t>(P_max) * (I / 128) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_moe_dn_out_.allocate(static_cast<size_t>(P_max) * H * 2));
    ENG_CHECK_CUDA(d_sort_tok_.allocate(static_cast<size_t>(P_max) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_sort_pair_.allocate(static_cast<size_t>(P_max) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_sort_eid_.allocate(static_cast<size_t>(P_max) * sizeof(int64_t)));
    int max_tiles = E + P_max;
    ENG_CHECK_CUDA(d_tile_eid_.allocate(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_tile_start_.allocate(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_tile_len_.allocate(static_cast<size_t>(max_tiles) * sizeof(int32_t)));
    ENG_CHECK_CUDA(d_num_tiles_.allocate(sizeof(int32_t)));

    // Tower scratch
    ENG_CHECK_CUDA(d_tw_unseen_.allocate(static_cast<size_t>(C_chunk) * ac.dim * 2));
    ENG_CHECK_CUDA(d_tw_h_cur_.allocate(static_cast<size_t>(C_chunk) * ac.dim * 2));
    ENG_CHECK_CUDA(d_tw_h_nxt_.allocate(static_cast<size_t>(C_chunk) * ac.dim * 2));
    ENG_CHECK_CUDA(d_tw_eh_cat_.allocate(static_cast<size_t>(C_chunk) * (2 * ac.dim) * 2));
    ENG_CHECK_CUDA(d_tw_frames_tmp_.allocate(static_cast<size_t>(C_chunk) * frame_cols * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_tw_prev_tmp_.allocate(static_cast<size_t>(C_chunk) * frame_cols * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_tw_codes_all_.allocate(static_cast<size_t>(ac.num_codebooks) * C_chunk * sizeof(int64_t)));
    ENG_CHECK_CUDA(d_tw_mtok_tmp_.allocate(static_cast<size_t>(C_chunk) * sizeof(int64_t)));

    // M4 + Low-VRAM 2-Bank Ping-Pong Shared MoE Pool
    moe_lru_.resize(tc.num_hidden_layers);
    bool any_offloaded = false;
    if (model_->plan.moe_shared_pool) {
        size_t max_gu_words = 0, max_dn_words = 0;
        bool any_gu_so = false, any_dn_so = false, any_dn_si = false;
        for (int li = 0; li < tc.num_hidden_layers; ++li) {
            const auto& moe = model_->layers[li].moe;
            if (moe.resident) continue;
            any_offloaded = true;
            max_gu_words = std::max(max_gu_words, moe.gu_words_per_exp);
            max_dn_words = std::max(max_dn_words, moe.dn_words_per_exp);
            if (moe.gu_rot_out > 1) any_gu_so = true;
            if (moe.dn_rot_out > 1) any_dn_so = true;
            if (moe.dn_per_expert_in) any_dn_si = true;
        }
        if (any_offloaded) {
            // Allocate 2 ping-pong banks (bank = layer_idx & 1) so layer li fills bank[li&1]
            // concurrently on copy_stream_ while layer li-1 executes on bank[(li-1)&1] with ZERO sync stalls!
            const int n_banks = std::min(2, tc.num_hidden_layers);
            for (int bank = 0; bank < n_banks; ++bank) {
                auto& c = moe_lru_[static_cast<size_t>(bank)];
                c.active = true;
                c.num_experts = E;
                c.num_slots = std::clamp(top_k, 1, E);
                c.exp_to_slot.assign(c.num_experts, -1);
                c.slot_to_exp.assign(c.num_slots, -1);
                c.slot_tick.assign(c.num_slots, 0);
                c.pinned_slot.assign(c.num_slots, 0);
                ENG_CHECK_CUDA(c.gu_streams.allocate(static_cast<size_t>(c.num_slots) * max_gu_words * sizeof(uint32_t)));
                ENG_CHECK_CUDA(c.gu_sru.allocate(static_cast<size_t>(c.num_slots) * (2 * I) * sizeof(float)));
                if (any_gu_so) ENG_CHECK_CUDA(c.gu_so.allocate(static_cast<size_t>(c.num_slots) * (2 * I)));
                ENG_CHECK_CUDA(c.dn_streams.allocate(static_cast<size_t>(c.num_slots) * max_dn_words * sizeof(uint32_t)));
                ENG_CHECK_CUDA(c.dn_sru.allocate(static_cast<size_t>(c.num_slots) * H * sizeof(float)));
                if (any_dn_so) ENG_CHECK_CUDA(c.dn_so.allocate(static_cast<size_t>(c.num_slots) * H));
                if (any_dn_si) ENG_CHECK_CUDA(c.dn_si.allocate(static_cast<size_t>(c.num_slots) * I));
            }
        }
    } else {
        for (int li = 0; li < tc.num_hidden_layers; ++li) {
            const auto& moe = model_->layers[li].moe;
            if (moe.resident) continue;
            any_offloaded = true;
            auto& c = moe_lru_[li];
            c.active = true;
            c.num_experts = moe.num_experts;
            c.num_slots = std::clamp(moe.lru_slots, moe.top_k, moe.num_experts);
            c.exp_to_slot.assign(c.num_experts, -1);
            c.slot_to_exp.assign(c.num_slots, -1);
            c.slot_tick.assign(c.num_slots, 0);
            c.pinned_slot.assign(c.num_slots, 0);

            ENG_CHECK_CUDA(c.gu_streams.allocate(static_cast<size_t>(c.num_slots) * moe.gu_words_per_exp * sizeof(uint32_t)));
            ENG_CHECK_CUDA(c.gu_sru.allocate(static_cast<size_t>(c.num_slots) * (2 * I) * sizeof(float)));
            if (moe.gu_rot_out > 1) {
                ENG_CHECK_CUDA(c.gu_so.allocate(static_cast<size_t>(c.num_slots) * (2 * I)));
            }
            ENG_CHECK_CUDA(c.dn_streams.allocate(static_cast<size_t>(c.num_slots) * moe.dn_words_per_exp * sizeof(uint32_t)));
            ENG_CHECK_CUDA(c.dn_sru.allocate(static_cast<size_t>(c.num_slots) * H * sizeof(float)));
            if (moe.dn_rot_out > 1) {
                ENG_CHECK_CUDA(c.dn_so.allocate(static_cast<size_t>(c.num_slots) * H));
            }
            if (moe.dn_per_expert_in) {
                ENG_CHECK_CUDA(c.dn_si.allocate(static_cast<size_t>(c.num_slots) * I));
            }
        }
    }
    if (any_offloaded) {
        ENG_CHECK_CUDA(h_topk_pinned_.allocate(static_cast<size_t>(P_max) * sizeof(int64_t)));
        ENG_CHECK_CUDA(h_slot_ids_pinned_.allocate(static_cast<size_t>(P_max) * sizeof(int64_t)));
        ENG_CHECK_CUDA(d_slot_ids_.allocate(static_cast<size_t>(P_max) * sizeof(int64_t)));
        // Pre-allocate host scratch for zero-allocation LRU + Expert-Wave Prefill
        lru_seen_.assign(static_cast<size_t>(E), 0);
        lru_needed_.reserve(static_cast<size_t>(E));
        lru_miss_list_.reserve(static_cast<size_t>(E));
        wave_head_.assign(static_cast<size_t>(E), -1);
        wave_next_.assign(static_cast<size_t>(P_max), -1);
        wave_counts_.assign(static_cast<size_t>(E), 0);
        wave_hits_.reserve(static_cast<size_t>(E));
        wave_miss_list_.reserve(static_cast<size_t>(E));
        auto align16 = [](size_t v) noexcept -> size_t { return (v + 15u) & ~size_t{15u}; };
        const size_t meta_bytes =
            align16(static_cast<size_t>(P_max) * sizeof(int32_t)) * 2u +
            align16(static_cast<size_t>(P_max) * sizeof(int64_t)) +
            align16(static_cast<size_t>(max_tiles) * sizeof(int32_t)) * 3u + 16u;
        ENG_CHECK_CUDA(h_wave_meta_.allocate(meta_bytes));
        // Bounded pinned staging ceiling (respects recommended_pinned_cap_bytes, capped at 32 MiB)
        uint64_t pin_cap = model_->plan.pinned_staging_cap_bytes;
        size_t stage_bytes = static_cast<size_t>(std::min<uint64_t>(32ull << 20, pin_cap));
        if (stage_bytes >= (4ull << 20)) {
            if (h_moe_stage_.allocate(stage_bytes) != cudaSuccess) {
                h_moe_stage_fallback_.resize(16ull << 20);
            }
        } else {
            h_moe_stage_fallback_.resize(16ull << 20);
        }
    }
    budget_watcher_ = std::make_unique<VramBudgetWatcher>(model_->plan.device_index);
}

void Drama3Engine::reset_caches_async(cudaStream_t s) {
    for (auto& b : dn_conv_states_) ENG_CHECK_CUDA(cudaMemsetAsync(b.data(), 0, b.size(), s));
    for (auto& b : dn_ssm_states_) ENG_CHECK_CUDA(cudaMemsetAsync(b.data(), 0, b.size(), s));
    for (auto& b : bb_k_caches_) ENG_CHECK_CUDA(cudaMemsetAsync(b.data(), 0, b.size(), s));
    for (auto& b : bb_v_caches_) ENG_CHECK_CUDA(cudaMemsetAsync(b.data(), 0, b.size(), s));
    for (auto& b : tw_k_caches_) ENG_CHECK_CUDA(cudaMemsetAsync(b.data(), 0, b.size(), s));
    for (auto& b : tw_v_caches_) ENG_CHECK_CUDA(cudaMemsetAsync(b.data(), 0, b.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_bb_pos_.data(), 0, d_bb_pos_.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_bb_seqlen_.data(), 0, d_bb_seqlen_.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_tw_pos_.data(), 0, d_tw_pos_.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_tw_seqlen_.data(), 0, d_tw_seqlen_.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_step_.data(), 0, d_step_.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_history_.data(), 0, d_history_.size(), s));
    ENG_CHECK_CUDA(cudaMemsetAsync(d_done_mask_.data(), 0, d_done_mask_.size(), s));
}

void Drama3Engine::reset_caches() {
    CudaDeviceGuard guard(model_->plan.device_index);
    ENG_CHECK_CUDA(guard.status());
    reset_caches_async(stream_.get());
    ENG_CHECK_CUDA(stream_.synchronize());
}

void Drama3Engine::clear_prefix_cache() noexcept {
    prefix_cache_.clear();
    prefix_cache_bytes_ = 0;
    prefix_cache_bytes_atomic_.store(0, std::memory_order_relaxed);
    prefix_cache_entries_atomic_.store(0, std::memory_order_relaxed);
}


} // namespace say_a::fitq2
