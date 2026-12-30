// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "engine_internal.h"
#include "say_a/codec.h"

#include <new>

namespace say_a::fitq2 {
using namespace engine_detail;

// ===========================================================================
// Single CUDA-Graph & Split-CUDA-Graph T=1 Decode Step
// ===========================================================================

void Drama3Engine::enqueue_decode_prefix_before_backbone(const DecodeOptions& opts, int max_steps, cudaStream_t stream) {
    const auto& cfg = model_->cfg;
    const auto& tc = cfg.text;
    const auto& ac = cfg.tower;
    const int H = tc.hidden_size;
    const int frame_cols = 1 + ac.num_codebooks;
    const int V_main = opts.include_line_head ? static_cast<int>(model_->candidates_cpu.size()) : (1 + ac.vocab_size);
    const void* head_w = opts.include_line_head ? model_->audio_line_head_w.data() : model_->audio_head_w.data();
    const int64_t max_cap_idx = static_cast<int64_t>(max_seq_len_ - 2);

    // 1. Audio head logits + Dual GPU Top-K/Top-P sample + RAS selection + Tower KV advance
    ENG_CHECK_CUDA(ops_dense_linear(d_hidden_.data(), head_w, nullptr, d_logits_main_.data(), 1, V_main, H, dtype_, dtype_, stream));
    ENG_CHECK_CUDA(ops_sample_top_k_top_p(
        d_logits_main_.data(), d_draw_cand_.as<int64_t>(), d_step_.as<int32_t>(), d_seed_.as<int32_t>(),
        opts.seed, 101, 1, V_main, opts.temperature, opts.top_k, opts.top_p, dtype_, stream));
    ENG_CHECK_CUDA(ops_sample_top_k_top_p(
        d_logits_main_.data(), d_retry_cand_.as<int64_t>(), d_step_.as<int32_t>(), d_seed_.as<int32_t>(),
        opts.seed, 202, 1, V_main, opts.ras_temperature, opts.ras_top_k, opts.ras_top_p, dtype_, stream));

    ENG_CHECK_CUDA(ops_ras_select_and_init_step(
        d_draw_cand_.as<int64_t>(), d_retry_cand_.as<int64_t>(),
        model_->d_candidates.as<int64_t>(), d_history_.as<int64_t>(),
        d_main_cand_.as<int64_t>(), d_main_tok_.as<int64_t>(), d_c0_.as<int64_t>(),
        d_clean_frame_.as<int64_t>(), d_tw_pos_.as<int64_t>(), d_tw_seqlen_.as<int64_t>(),
        1, V_main, opts.ras_window, frame_cols, ac.vocab_size,
        cfg.semantic_start_token_id, cfg.semantic_end_token_id, max_cap_idx, stream));

    // 2. 13-Layer Audio Tower (unseen prev_frame codebooks -> 4 shared -> 9 residual + 9 heads)
    ENG_CHECK_CUDA(ops_tower_unseen_embed(
        d_prev_frame_.as<int64_t>(), model_->tower.codebook_embeddings.data(), d_tw_unseen_.data(),
        1, ac.dim, frame_cols, ac.num_codebooks, ac.vocab_size, ac.vq_backbone_codebooks,
        cfg.semantic_start_token_id, cfg.semantic_end_token_id, dtype_, stream));

    const void* cur_h = d_hidden_.data();
    void* buf_a = d_tw_h_cur_.data();
    void* buf_b = d_tw_h_nxt_.data();

    for (int ti = 0; ti < ac.shared_enrichment_layers; ++ti) {
        void* dst = (ti & 1) ? buf_b : buf_a;
        run_tower_layer(
            model_->tower.shared[ti], ti,
            d_c0_.as<int64_t>(), d_main_tok_.as<int64_t>(),
            (ti == 0) ? d_tw_unseen_.data() : nullptr,
            cur_h, dst, 1, 0, true, stream);
        cur_h = dst;
    }

    int cb_top_k = (opts.top_k > 0) ? std::min(opts.top_k, opts.ras_top_k) : opts.ras_top_k;
    const int64_t* prev_code = d_c0_.as<int64_t>();
    int n_res = ac.num_codebooks - 1;
    for (int ti = 0; ti < n_res; ++ti) {
        void* dst = (cur_h == buf_a) ? buf_b : buf_a;
        run_tower_layer(
            model_->tower.residual[ti], ac.shared_enrichment_layers + ti,
            prev_code, d_main_tok_.as<int64_t>(), nullptr,
            cur_h, dst, 1, 0, true, stream);
        cur_h = dst;

        ENG_CHECK_CUDA(ops_dense_linear(
            cur_h, model_->tower.heads[ti].data(), nullptr, d_logits_cb_.data(),
            1, ac.vocab_size, ac.dim, dtype_, dtype_, stream));
        int32_t salt = 300 + 17 * (ti + 1);
        ENG_CHECK_CUDA(ops_sample_top_k_top_p(
            d_logits_cb_.data(), d_cb_sampled_.as<int64_t>(), d_step_.as<int32_t>(), d_seed_.as<int32_t>(),
            opts.seed, salt, 1, ac.vocab_size, opts.temperature, cb_top_k, opts.top_p, dtype_, stream));
        ENG_CHECK_CUDA(ops_tower_commit_code(
            d_cb_sampled_.as<int64_t>(), d_main_tok_.as<int64_t>(), d_clean_frame_.as<int64_t>(),
            1, frame_cols, 2 + ti, cfg.semantic_start_token_id, cfg.semantic_end_token_id, stream));
        prev_code = d_cb_sampled_.as<int64_t>();
    }

    // 3. Commit clean_frame -> taken, done_mask, history, prev_frame, Backbone KV pos/seqlen advance
    ENG_CHECK_CUDA(ops_decode_commit_frame(
        d_clean_frame_.as<int64_t>(), d_step_.as<int32_t>(),
        d_taken_.as<int64_t>(), d_done_mask_.as<uint8_t>(),
        d_history_.as<int64_t>(), d_prev_frame_.as<int64_t>(),
        d_bb_pos_.as<int64_t>(), d_bb_seqlen_.as<int64_t>(),
        1, frame_cols, opts.ras_window, max_steps, cfg.eos_token_id, max_cap_idx, stream));

    // 4. Embed clean_frame via 16 MiB GPU decode candidate table + codebook c1 -> d_x_buf_
    ENG_CHECK_CUDA(ops_embed_lookup(
        d_main_cand_.as<int64_t>(), model_->d_cand_emb_tbl.data(), d_text_emb_.data(),
        1, static_cast<int>(model_->candidates_cpu.size()), H, dtype_, stream));
    ENG_CHECK_CUDA(ops_tower_embed_backbone(
        d_clean_frame_.as<int64_t>(), d_text_emb_.data(), model_->tower.codebook_embeddings.data(),
        d_x_buf_.data(), 1, H, frame_cols, ac.vocab_size, ac.vq_backbone_codebooks,
        cfg.semantic_start_token_id, cfg.semantic_end_token_id, dtype_, stream));
}

bool Drama3Engine::enqueue_backbone_layer_attn_and_postln(int li, cudaStream_t stream) {
    const auto& tc = model_->cfg.text;
    const int H = tc.hidden_size;
    const auto& layer = model_->layers[li];
    const int slot = layer_cache_slot_[li];
    const bool allow_fuse = model_->plan.allow_fusion;

    if (layer.is_linear_attn) {
        const bool fuse_dn =
            allow_fuse &&
            layer.lin.fused_qkvz &&
            layer.lin.combined_qkvz.rot_in == 128 &&
            layer.lin.combined_qkvz.signs_in != nullptr &&
            (H % 128) == 0;
        if (fuse_dn) {
            ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
                d_x_buf_.data(), layer.input_ln_w.data(), layer.lin.combined_qkvz.signs_in->as<int8_t>(),
                d_h_buf_.data(),
                lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
                1, H, tc.rms_norm_eps, 1, dtype_, stream));
        } else {
            ENG_CHECK_CUDA(ops_rmsnorm(d_x_buf_.data(), layer.input_ln_w.data(), d_h_buf_.data(), 1, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
        }
        run_deltanet_block(layer, slot, d_h_buf_.data(), d_block_out_.data(), 1, true, fuse_dn, stream);
    } else {
        const bool fuse_sa =
            allow_fuse &&
            layer.attn.fused_qkv &&
            layer.attn.combined_qkv.rot_in == 128 &&
            layer.attn.combined_qkv.signs_in != nullptr &&
            (H % 128) == 0;
        if (fuse_sa) {
            ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
                d_x_buf_.data(), layer.input_ln_w.data(), layer.attn.combined_qkv.signs_in->as<int8_t>(),
                nullptr,
                lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
                1, H, tc.rms_norm_eps, 1, dtype_, stream));
        } else {
            ENG_CHECK_CUDA(ops_rmsnorm(d_x_buf_.data(), layer.input_ln_w.data(), d_h_buf_.data(), 1, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
        }
        run_fullattn_block(layer, slot, d_h_buf_.data(), d_block_out_.data(), 1, 0, true, fuse_sa, stream);
    }
    ENG_CHECK_CUDA(ops_residual_add(d_x_buf_.data(), d_block_out_.data(), d_x_buf_.data(), static_cast<size_t>(H), dtype_, stream));

    const bool fuse_moe =
        allow_fuse &&
        !layer.moe.gu_per_expert_in &&
        layer.moe.gu_si != nullptr &&
        (H % 128) == 0;
    if (fuse_moe) {
        ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
            d_x_buf_.data(), layer.post_attn_ln_w.data(), layer.moe.gu_si->as<int8_t>(),
            d_h_buf_.data(),
            d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
            1, H, tc.rms_norm_eps, 1, dtype_, stream));
    } else {
        ENG_CHECK_CUDA(ops_rmsnorm(d_x_buf_.data(), layer.post_attn_ln_w.data(), d_h_buf_.data(), 1, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
    }
    return fuse_moe;
}

void Drama3Engine::enqueue_decode_step(const DecodeOptions& opts, int max_steps, cudaStream_t stream) {
    const auto& tc = model_->cfg.text;
    const int H = tc.hidden_size;

    enqueue_decode_prefix_before_backbone(opts, max_steps, stream);
    run_backbone_layers(d_x_buf_.data(), 1, 0, true, stream);
    ENG_CHECK_CUDA(ops_rmsnorm(d_x_buf_.data(), model_->final_norm_w.data(), d_hidden_.data(), 1, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
    ENG_CHECK_CUDA(ops_step_increment(d_step_.as<int32_t>(), stream));
}

bool Drama3Engine::capture_split_offload_graphs(const DecodeOptions& opts, int max_steps, cudaStream_t stream) {
    const auto& tc = model_->cfg.text;
    const int H = tc.hidden_size;
    const int num_layers = tc.num_hidden_layers;

    destroy_graph();
    for (int li = 0; li < num_layers; ++li) {
        if (!model_->layers[li].moe.resident) {
            split_graph_.offloaded_layers.push_back(li);
        }
    }
    const size_t K = split_graph_.offloaded_layers.size();
    if (K == 0) return false;
    const bool eager_prefix = (model_->plan.offloaded_tower_layers > 0);
    split_graph_.eager_prefix = eager_prefix;

    split_graph_.pre_graphs.assign(K, nullptr);
    split_graph_.pre_execs.assign(K, nullptr);
    split_graph_.shared_graphs.assign(K, nullptr);
    split_graph_.shared_execs.assign(K, nullptr);

    auto capture_one = [&](cudaGraph_t& g_out, cudaGraphExec_t& ex_out, auto&& body) -> bool {
        cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) return false;
        try {
            body();
            err = cudaStreamEndCapture(stream, &g_out);
            if (err == cudaSuccess) {
                err = cudaGraphInstantiate(&ex_out, g_out, nullptr, nullptr, 0);
            }
        } catch (...) {
            cudaGraph_t bad = nullptr;
            (void)cudaStreamEndCapture(stream, &bad);
            if (bad) (void)cudaGraphDestroy(bad);
            return false;
        }
        return (err == cudaSuccess && ex_out != nullptr);
    };

    auto run_resident_range = [&](int start_li, int end_li) {
        for (int li = start_li; li < end_li; ++li) {
            const bool have_moe_a8 = enqueue_backbone_layer_attn_and_postln(li, stream);
            run_moe_block(model_->layers[li], d_h_buf_.data(), d_block_out_.data(), 1, have_moe_a8, stream);
            ENG_CHECK_CUDA(ops_residual_add(d_x_buf_.data(), d_block_out_.data(), d_x_buf_.data(), static_cast<size_t>(H), dtype_, stream));
        }
    };

    for (size_t k = 0; k < K; ++k) {
        const int cur_li = split_graph_.offloaded_layers[k];
        bool ok_pre = capture_one(split_graph_.pre_graphs[k], split_graph_.pre_execs[k], [&]() {
            if (k == 0) {
                if (!eager_prefix) {
                    enqueue_decode_prefix_before_backbone(opts, max_steps, stream);
                }
                run_resident_range(0, cur_li);
            } else {
                const int prev_li = split_graph_.offloaded_layers[k - 1];
                enqueue_moe_post_offload_m1(model_->layers[prev_li], d_block_out_.data(), stream);
                ENG_CHECK_CUDA(ops_residual_add(d_x_buf_.data(), d_block_out_.data(), d_x_buf_.data(), static_cast<size_t>(H), dtype_, stream));
                run_resident_range(prev_li + 1, cur_li);
            }
            const bool have_moe_a8 = enqueue_backbone_layer_attn_and_postln(cur_li, stream);
            enqueue_moe_pre_offload_m1(model_->layers[cur_li], d_h_buf_.data(), have_moe_a8, stream);
        });
        if (!ok_pre) {
            (void)cudaGetLastError();
            destroy_graph();
            return false;
        }

        bool ok_sh = capture_one(split_graph_.shared_graphs[k], split_graph_.shared_execs[k], [&]() {
            run_moe_shared_expert(model_->layers[cur_li], d_h_buf_.data(), 1, true, lin_scratch_, stream);
        });
        if (!ok_sh) {
            (void)cudaGetLastError();
            destroy_graph();
            return false;
        }
    }

    const int last_li = split_graph_.offloaded_layers.back();
    bool ok_tail = capture_one(split_graph_.tail_graph, split_graph_.tail_exec, [&]() {
        enqueue_moe_post_offload_m1(model_->layers[last_li], d_block_out_.data(), stream);
        ENG_CHECK_CUDA(ops_residual_add(d_x_buf_.data(), d_block_out_.data(), d_x_buf_.data(), static_cast<size_t>(H), dtype_, stream));
        run_resident_range(last_li + 1, num_layers);
        ENG_CHECK_CUDA(ops_rmsnorm(d_x_buf_.data(), model_->final_norm_w.data(), d_hidden_.data(), 1, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
        ENG_CHECK_CUDA(ops_step_increment(d_step_.as<int32_t>(), stream));
    });
    if (!ok_tail) {
        (void)cudaGetLastError();
        destroy_graph();
        return false;
    }

    graph_sig_ = GraphSignature{
        true, opts.temperature, opts.top_k, opts.top_p,
        opts.ras_temperature, opts.ras_top_k, opts.ras_top_p,
        opts.ras_window, max_steps, opts.include_line_head
    };
    return true;
}

void Drama3Engine::run_decode_step_offloaded(const DecodeOptions& opts, int max_steps, bool use_split_graph, cudaStream_t stream) {
    if (!use_split_graph) {
        enqueue_decode_step(opts, max_steps, stream);
        return;
    }
    if (split_graph_.eager_prefix) {
        enqueue_decode_prefix_before_backbone(opts, max_steps, stream);
    }
    const size_t K = split_graph_.offloaded_layers.size();
    for (size_t k = 0; k < K; ++k) {
        const int li = split_graph_.offloaded_layers[k];
        ENG_CHECK_CUDA(cudaGraphLaunch(split_graph_.pre_execs[k], stream));
        ENG_CHECK_CUDA(cudaEventRecord(ev_topk_ready_, stream));
        ENG_CHECK_CUDA(cudaGraphLaunch(split_graph_.shared_execs[k], stream));
        ENG_CHECK_CUDA(cudaEventSynchronize(ev_topk_ready_));
        host_prepare_moe_offload_m1(model_->layers[li], stream);
    }
    ENG_CHECK_CUDA(cudaGraphLaunch(split_graph_.tail_exec, stream));
}

// ===========================================================================
// Bit-Exact Reference System-Prefix Snapshot Cache (Host RAM LRU, 0 GPU VRAM)
// ===========================================================================

namespace {

inline void hash_prefix_frames_128(
    const int64_t* frames,
    size_t count,
    uint64_t& out_h1,
    uint64_t& out_h2
) noexcept {
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < count; ++i) {
        uint64_t v = static_cast<uint64_t>(frames[i]);
        h1 ^= v;
        h1 *= 1099511628211ull;
        uint64_t z = v + 0x9e3779b97f4a7c15ull + (h2 << 6) + (h2 >> 2);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h2 ^= z ^ (z >> 31);
    }
    out_h1 = h1;
    out_h2 = h2;
}

} // namespace

Drama3Engine::PrefixSnapshot* Drama3Engine::find_prefix_snapshot(
    const int64_t* prompt_frames,
    int prefix_len,
    int frame_cols,
    uint64_t h1,
    uint64_t h2
) noexcept {
    const size_t n_elems = static_cast<size_t>(prefix_len) * static_cast<size_t>(frame_cols);
    for (auto& e : prefix_cache_) {
        if (e.hash1 == h1 && e.hash2 == h2 &&
            e.prefix_len == prefix_len && e.frame_cols == frame_cols &&
            e.prefix_frames.size() == n_elems &&
            std::memcmp(e.prefix_frames.data(), prompt_frames, n_elems * sizeof(int64_t)) == 0) {
            return &e;
        }
    }
    return nullptr;
}

void Drama3Engine::restore_prefix_snapshot(
    const PrefixSnapshot& snap,
    void* d_carry_h,
    cudaStream_t stream
) {
    const auto& tc = model_->cfg.text;
    const auto& ac = model_->cfg.tower;
    const int P = snap.prefix_len;

    // 1. DeltaNet conv & ssm states (exact full overwrite)
    size_t off = 0;
    for (auto& b : dn_conv_states_) {
        ENG_CHECK_CUDA(cudaMemcpyAsync(b.data(), snap.dn_conv_blob.data() + off, b.size(), cudaMemcpyHostToDevice, stream));
        off += b.size();
    }
    off = 0;
    for (auto& b : dn_ssm_states_) {
        ENG_CHECK_CUDA(cudaMemcpyAsync(b.data(), snap.dn_ssm_blob.data() + off, b.size(), cudaMemcpyHostToDevice, stream));
        off += b.size();
    }

    // 2. Backbone FullAttn KV caches: rows [0 .. P-1] per head via 2D pitch copy
    const size_t bb_dev_pitch = static_cast<size_t>(max_seq_len_) * static_cast<size_t>(tc.head_dim) * 2u;
    const size_t bb_row_width = static_cast<size_t>(P) * static_cast<size_t>(tc.head_dim) * 2u;
    const size_t bb_heads = static_cast<size_t>(tc.num_key_value_heads);
    const size_t bb_one_bytes = bb_heads * bb_row_width;
    off = 0;
    for (size_t i = 0; i < bb_k_caches_.size(); ++i) {
        ENG_CHECK_CUDA(cudaMemcpy2DAsync(
            bb_k_caches_[i].data(), bb_dev_pitch,
            snap.bb_kv_blob.data() + off, bb_row_width,
            bb_row_width, bb_heads, cudaMemcpyHostToDevice, stream));
        off += bb_one_bytes;
        ENG_CHECK_CUDA(cudaMemcpy2DAsync(
            bb_v_caches_[i].data(), bb_dev_pitch,
            snap.bb_kv_blob.data() + off, bb_row_width,
            bb_row_width, bb_heads, cudaMemcpyHostToDevice, stream));
        off += bb_one_bytes;
    }

    // 3. Audio Tower KV caches: rows [0 .. P-2] per head via 2D pitch copy
    if (P > 1) {
        const size_t tw_dev_pitch = static_cast<size_t>(max_seq_len_) * static_cast<size_t>(ac.head_dim) * 2u;
        const size_t tw_row_width = static_cast<size_t>(P - 1) * static_cast<size_t>(ac.head_dim) * 2u;
        const size_t tw_heads = static_cast<size_t>(ac.n_local_heads);
        const size_t tw_one_bytes = tw_heads * tw_row_width;
        off = 0;
        for (size_t i = 0; i < tw_k_caches_.size(); ++i) {
            ENG_CHECK_CUDA(cudaMemcpy2DAsync(
                tw_k_caches_[i].data(), tw_dev_pitch,
                snap.tw_kv_blob.data() + off, tw_row_width,
                tw_row_width, tw_heads, cudaMemcpyHostToDevice, stream));
            off += tw_one_bytes;
            ENG_CHECK_CUDA(cudaMemcpy2DAsync(
                tw_v_caches_[i].data(), tw_dev_pitch,
                snap.tw_kv_blob.data() + off, tw_row_width,
                tw_row_width, tw_heads, cudaMemcpyHostToDevice, stream));
            off += tw_one_bytes;
        }
    }

    // 4. Carry hidden state at position P - 1
    ENG_CHECK_CUDA(cudaMemcpyAsync(
        d_carry_h, snap.carry_h_blob.data(), snap.carry_h_blob.size(), cudaMemcpyHostToDevice, stream));
}

void Drama3Engine::save_prefix_snapshot(
    const int64_t* prompt_frames,
    int prefix_len,
    int frame_cols,
    uint64_t h1,
    uint64_t h2,
    const void* d_carry_h,
    cudaStream_t stream
) {
    if (prefix_cache_max_bytes_ == 0 || prefix_len <= 0) return;

    const auto& tc = model_->cfg.text;
    const auto& ac = model_->cfg.tower;
    const int H = tc.hidden_size;

    size_t dn_conv_tot = 0;
    for (const auto& b : dn_conv_states_) dn_conv_tot += b.size();
    size_t dn_ssm_tot = 0;
    for (const auto& b : dn_ssm_states_) dn_ssm_tot += b.size();

    const size_t bb_dev_pitch = static_cast<size_t>(max_seq_len_) * static_cast<size_t>(tc.head_dim) * 2u;
    const size_t bb_row_width = static_cast<size_t>(prefix_len) * static_cast<size_t>(tc.head_dim) * 2u;
    const size_t bb_heads = static_cast<size_t>(tc.num_key_value_heads);
    const size_t bb_one_bytes = bb_heads * bb_row_width;
    const size_t bb_kv_tot = bb_k_caches_.size() * 2u * bb_one_bytes;

    const size_t tw_dev_pitch = static_cast<size_t>(max_seq_len_) * static_cast<size_t>(ac.head_dim) * 2u;
    const size_t tw_row_width = (prefix_len > 1) ? (static_cast<size_t>(prefix_len - 1) * static_cast<size_t>(ac.head_dim) * 2u) : 0u;
    const size_t tw_heads = static_cast<size_t>(ac.n_local_heads);
    const size_t tw_one_bytes = tw_heads * tw_row_width;
    const size_t tw_kv_tot = tw_k_caches_.size() * 2u * tw_one_bytes;

    const size_t carry_bytes = static_cast<size_t>(H) * 2u;
    const size_t n_key_elems = static_cast<size_t>(prefix_len) * static_cast<size_t>(frame_cols);
    const size_t key_bytes = n_key_elems * sizeof(int64_t);
    const size_t total_b = dn_conv_tot + dn_ssm_tot + bb_kv_tot + tw_kv_tot + carry_bytes + key_bytes;

    if (total_b > prefix_cache_max_bytes_) return;

    // Live host RAM pressure guard + graceful bad_alloc handling: never abort synthesis on optional cache!
    const HostMemoryInfo live_host = query_host_memory();
    if (live_host.valid && live_host.avail_phys_bytes < (total_b + (2ull << 30))) {
        return;
    }

    PrefixSnapshot snap;
    try {
        snap.hash1 = h1;
        snap.hash2 = h2;
        snap.prefix_len = prefix_len;
        snap.frame_cols = frame_cols;
        snap.prefix_frames.assign(prompt_frames, prompt_frames + n_key_elems);
        snap.dn_conv_blob.resize(dn_conv_tot);
        snap.dn_ssm_blob.resize(dn_ssm_tot);
        snap.bb_kv_blob.resize(bb_kv_tot);
        snap.tw_kv_blob.resize(tw_kv_tot);
        snap.carry_h_blob.resize(carry_bytes);
        snap.total_bytes = total_b;
        snap.last_used_tick = ++prefix_cache_clock_;
    } catch (const std::bad_alloc&) {
        return;
    }

    // Evict LRU entries ONLY after host buffers succeeded in allocating
    while (!prefix_cache_.empty() &&
           (prefix_cache_.size() >= kPrefixCacheMaxEntries ||
            prefix_cache_bytes_ + total_b > prefix_cache_max_bytes_)) {
        size_t victim = 0;
        for (size_t i = 1; i < prefix_cache_.size(); ++i) {
            if (prefix_cache_[i].last_used_tick < prefix_cache_[victim].last_used_tick) {
                victim = i;
            }
        }
        prefix_cache_bytes_ -= prefix_cache_[victim].total_bytes;
        prefix_cache_.erase(prefix_cache_.begin() + static_cast<std::ptrdiff_t>(victim));
    }

    size_t off = 0;
    for (const auto& b : dn_conv_states_) {
        ENG_CHECK_CUDA(cudaMemcpyAsync(snap.dn_conv_blob.data() + off, b.data(), b.size(), cudaMemcpyDeviceToHost, stream));
        off += b.size();
    }
    off = 0;
    for (const auto& b : dn_ssm_states_) {
        ENG_CHECK_CUDA(cudaMemcpyAsync(snap.dn_ssm_blob.data() + off, b.data(), b.size(), cudaMemcpyDeviceToHost, stream));
        off += b.size();
    }
    off = 0;
    for (size_t i = 0; i < bb_k_caches_.size(); ++i) {
        ENG_CHECK_CUDA(cudaMemcpy2DAsync(
            snap.bb_kv_blob.data() + off, bb_row_width,
            bb_k_caches_[i].data(), bb_dev_pitch,
            bb_row_width, bb_heads, cudaMemcpyDeviceToHost, stream));
        off += bb_one_bytes;
        ENG_CHECK_CUDA(cudaMemcpy2DAsync(
            snap.bb_kv_blob.data() + off, bb_row_width,
            bb_v_caches_[i].data(), bb_dev_pitch,
            bb_row_width, bb_heads, cudaMemcpyDeviceToHost, stream));
        off += bb_one_bytes;
    }
    if (prefix_len > 1) {
        off = 0;
        for (size_t i = 0; i < tw_k_caches_.size(); ++i) {
            ENG_CHECK_CUDA(cudaMemcpy2DAsync(
                snap.tw_kv_blob.data() + off, tw_row_width,
                tw_k_caches_[i].data(), tw_dev_pitch,
                tw_row_width, tw_heads, cudaMemcpyDeviceToHost, stream));
            off += tw_one_bytes;
            ENG_CHECK_CUDA(cudaMemcpy2DAsync(
                snap.tw_kv_blob.data() + off, tw_row_width,
                tw_v_caches_[i].data(), tw_dev_pitch,
                tw_row_width, tw_heads, cudaMemcpyDeviceToHost, stream));
            off += tw_one_bytes;
        }
    }
    ENG_CHECK_CUDA(cudaMemcpyAsync(snap.carry_h_blob.data(), d_carry_h, carry_bytes, cudaMemcpyDeviceToHost, stream));
    // Synchronize BEFORE Phase 2 mutates GPU caches in place, and commit only on success!
    ENG_CHECK_CUDA(cudaStreamSynchronize(stream));

    prefix_cache_bytes_ += snap.total_bytes;
    prefix_cache_.push_back(std::move(snap));
    prefix_cache_bytes_atomic_.store(prefix_cache_bytes_, std::memory_order_relaxed);
    prefix_cache_entries_atomic_.store(prefix_cache_.size(), std::memory_order_relaxed);
}

void Drama3Engine::run_prefill_range(
    const int64_t* prompt_frames,
    int begin_pos,
    int end_pos,
    void* d_carry_h,
    bool& has_carry,
    std::vector<int64_t>& ids_chunk,
    std::vector<int64_t>& codes_all_host,
    std::vector<int64_t>& mtok_chunk,
    cudaStream_t s
) {
    const auto& cfg = model_->cfg;
    const auto& tc = cfg.text;
    const auto& ac = cfg.tower;
    const int H = tc.hidden_size;
    const int frame_cols = 1 + ac.num_codebooks;

    for (int p0 = begin_pos; p0 < end_pos; p0 += prefill_chunk_) {
        int len = std::min(prefill_chunk_, end_pos - p0);
        for (int i = 0; i < len; ++i) ids_chunk[i] = prompt_frames[(p0 + i) * frame_cols];

        ENG_CHECK_CUDA(model_->embed_tokens_to_gpu(ids_chunk.data(), len, d_text_emb_.data(), s));
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_tw_frames_tmp_.data(), prompt_frames + static_cast<size_t>(p0) * frame_cols,
            static_cast<size_t>(len) * frame_cols * sizeof(int64_t), cudaMemcpyHostToDevice, s));

        ENG_CHECK_CUDA(ops_tower_embed_backbone(
            d_tw_frames_tmp_.as<int64_t>(), d_text_emb_.data(), model_->tower.codebook_embeddings.data(),
            d_x_buf_.data(), len, H, frame_cols, ac.vocab_size, ac.vq_backbone_codebooks,
            cfg.semantic_start_token_id, cfg.semantic_end_token_id, dtype_, s));

        run_backbone_layers(d_x_buf_.data(), len, p0, false, s);
        ENG_CHECK_CUDA(ops_rmsnorm(d_x_buf_.data(), model_->final_norm_w.data(), d_x_buf_.data(), len, H, tc.rms_norm_eps, true, dtype_, dtype_, s));

        int tw_start = has_carry ? (p0 - 1) : 0;
        int tw_cnt = has_carry ? len : (len - 1);
        if (tw_cnt > 0) {
            if (has_carry) {
                ENG_CHECK_CUDA(cudaMemcpyAsync(d_tw_h_cur_.data(), d_carry_h, static_cast<size_t>(H) * 2, cudaMemcpyDeviceToDevice, s));
                if (len > 1) {
                    ENG_CHECK_CUDA(cudaMemcpyAsync(
                        static_cast<uint8_t*>(d_tw_h_cur_.data()) + static_cast<size_t>(H) * 2,
                        d_x_buf_.data(), static_cast<size_t>(len - 1) * H * 2, cudaMemcpyDeviceToDevice, s));
                }
            } else {
                ENG_CHECK_CUDA(cudaMemcpyAsync(
                    d_tw_h_cur_.data(), d_x_buf_.data(),
                    static_cast<size_t>(tw_cnt) * H * 2, cudaMemcpyDeviceToDevice, s));
            }

            ENG_CHECK_CUDA(cudaMemcpyAsync(
                d_tw_prev_tmp_.data(), prompt_frames + static_cast<size_t>(tw_start) * frame_cols,
                static_cast<size_t>(tw_cnt) * frame_cols * sizeof(int64_t), cudaMemcpyHostToDevice, s));
            ENG_CHECK_CUDA(ops_tower_unseen_embed(
                d_tw_prev_tmp_.as<int64_t>(), model_->tower.codebook_embeddings.data(), d_tw_unseen_.data(),
                tw_cnt, ac.dim, frame_cols, ac.num_codebooks, ac.vocab_size, ac.vq_backbone_codebooks,
                cfg.semantic_start_token_id, cfg.semantic_end_token_id, dtype_, s));

            int n_res = ac.num_codebooks - 1;
            for (int i = 0; i < tw_cnt; ++i) {
                mtok_chunk[i] = prompt_frames[(tw_start + 1 + i) * frame_cols + 0];
                for (int cb = 0; cb < n_res; ++cb) {
                    codes_all_host[static_cast<size_t>(cb) * tw_cnt + i] =
                        prompt_frames[(tw_start + 1 + i) * frame_cols + 1 + cb];
                }
            }
            ENG_CHECK_CUDA(cudaMemcpyAsync(
                d_tw_mtok_tmp_.data(), mtok_chunk.data(),
                static_cast<size_t>(tw_cnt) * sizeof(int64_t), cudaMemcpyHostToDevice, s));
            ENG_CHECK_CUDA(cudaMemcpyAsync(
                d_tw_codes_all_.data(), codes_all_host.data(),
                static_cast<size_t>(n_res) * tw_cnt * sizeof(int64_t), cudaMemcpyHostToDevice, s));

            void* cur_h = d_tw_h_cur_.data();
            void* nxt_h = d_tw_h_nxt_.data();
            const int64_t* d_c0_col = d_tw_codes_all_.as<int64_t>();
            for (int ti = 0; ti < ac.shared_enrichment_layers; ++ti) {
                run_tower_layer(
                    model_->tower.shared[ti], ti,
                    d_c0_col, d_tw_mtok_tmp_.as<int64_t>(),
                    (ti == 0) ? d_tw_unseen_.data() : nullptr,
                    cur_h, nxt_h, tw_cnt, tw_start, false, s);
                std::swap(cur_h, nxt_h);
            }
            for (int ti = 0; ti < n_res; ++ti) {
                const int64_t* d_cb_col = d_tw_codes_all_.as<int64_t>() + static_cast<size_t>(ti) * tw_cnt;
                run_tower_layer(
                    model_->tower.residual[ti], ac.shared_enrichment_layers + ti,
                    d_cb_col, d_tw_mtok_tmp_.as<int64_t>(), nullptr,
                    cur_h, nxt_h, tw_cnt, tw_start, false, s);
                std::swap(cur_h, nxt_h);
            }
        }

        // Save last hidden state of this chunk and sync chunk (TDR-safe + safe reuse of host buffers!)
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_carry_h,
            static_cast<const uint8_t*>(d_x_buf_.data()) + static_cast<size_t>(len - 1) * H * 2,
            static_cast<size_t>(H) * 2, cudaMemcpyDeviceToDevice, s));
        ENG_CHECK_CUDA(cudaStreamSynchronize(s));
        has_carry = true;
    }
}

// ===========================================================================
// Public Generate API (Chunked TDR-Safe Prefill + Prefix Cache + Single-Graph Decode)
// ===========================================================================

GenerateResult Drama3Engine::generate(
    const int64_t* prompt_frames,
    int prompt_len,
    const DecodeOptions& opts,
    FrameCallback on_frames,
    int sys_prefix_len
) {
    if (!prompt_frames || prompt_len <= 0) {
        throw std::runtime_error("Drama3Engine::generate: empty prompt");
    }
    const auto& cfg = model_->cfg;
    const auto& tc = cfg.text;
    const auto& ac = cfg.tower;
    const int H = tc.hidden_size;
    const int frame_cols = 1 + ac.num_codebooks;
    if (prompt_len >= max_seq_len_ - 2) {
        throw std::runtime_error("Prompt length exceeds KV cache capacity (" + std::to_string(max_seq_len_) + ")");
    }
    int max_steps = std::min(opts.max_new_frames, std::min(max_taken_steps_, max_seq_len_ - prompt_len - 1));
    if (max_steps <= 0) {
        throw std::runtime_error("No remaining KV budget for generation steps");
    }

    CudaDeviceGuard guard(model_->plan.device_index);
    ENG_CHECK_CUDA(guard.status());

    cudaStream_t s = stream_.get();
    auto t_pre0 = Clock::now();
    reset_caches_async(s);

    // ------------------------------------------------------------------
    // 1. Chunked TDR-safe Prefill (40L Backbone + 13L Audio Tower)
    //    When sys_prefix_len is provided (reference voice system turn), caches
    //    the exact post-prefix GPU states in Host RAM LRU for bit-exact reuse!
    // ------------------------------------------------------------------
    std::vector<int64_t> ids_chunk(prefill_chunk_);
    std::vector<int64_t> codes_all_host(static_cast<size_t>(ac.num_codebooks) * prefill_chunk_);
    std::vector<int64_t> mtok_chunk(prefill_chunk_);

    bool has_carry = false;
    bool prefix_cache_hit = false;
    // Snapshot ONLY at a complete multiple of `prefill_chunk_` so Uncached, Cache MISS, and
    // Cache HIT execute identical chunk sizes and kernels -> 100% bit-exact parity across all 3 paths!
    const int snap_len = (sys_prefix_len > 0)
        ? ((sys_prefix_len / prefill_chunk_) * prefill_chunk_)
        : 0;
    const bool use_prefix_cache =
        (snap_len >= prefill_chunk_ && snap_len < prompt_len && prefix_cache_max_bytes_ > 0);

    if (use_prefix_cache) {
        uint64_t h1 = 0, h2 = 0;
        hash_prefix_frames_128(
            prompt_frames, static_cast<size_t>(snap_len) * static_cast<size_t>(frame_cols), h1, h2);
        PrefixSnapshot* hit = find_prefix_snapshot(prompt_frames, snap_len, frame_cols, h1, h2);
        if (hit != nullptr) {
            restore_prefix_snapshot(*hit, d_carry_h_.data(), s);
            hit->last_used_tick = ++prefix_cache_clock_;
            has_carry = true;
            prefix_cache_hit = true;
            run_prefill_range(prompt_frames, snap_len, prompt_len, d_carry_h_.data(), has_carry,
                              ids_chunk, codes_all_host, mtok_chunk, s);
        } else {
            run_prefill_range(prompt_frames, 0, snap_len, d_carry_h_.data(), has_carry,
                              ids_chunk, codes_all_host, mtok_chunk, s);
            save_prefix_snapshot(prompt_frames, snap_len, frame_cols, h1, h2, d_carry_h_.data(), s);
            run_prefill_range(prompt_frames, snap_len, prompt_len, d_carry_h_.data(), has_carry,
                              ids_chunk, codes_all_host, mtok_chunk, s);
        }
    } else {
        run_prefill_range(prompt_frames, 0, prompt_len, d_carry_h_.data(), has_carry,
                          ids_chunk, codes_all_host, mtok_chunk, s);
    }

    // P0-08: Validate public RAS window against fixed device history capacity
    if (opts.ras_window < 0 || opts.ras_window > kMaxRasWindow) {
        throw std::invalid_argument(
            "DecodeOptions::ras_window must be in [0, " + std::to_string(kMaxRasWindow) + "]");
    }

    // Initialize decode step-0 state from end of prefill (keep h_hist alive through stream_.synchronize()!)
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_hidden_.data(), d_carry_h_.data(), static_cast<size_t>(H) * 2, cudaMemcpyDeviceToDevice, s));
    ENG_CHECK_CUDA(cudaMemcpyAsync(
        d_prev_frame_.data(), prompt_frames + static_cast<size_t>(prompt_len - 1) * frame_cols,
        static_cast<size_t>(frame_cols) * sizeof(int64_t), cudaMemcpyHostToDevice, s));

    std::vector<int64_t> h_hist;
    if (opts.ras_window > 0) {
        h_hist.assign(static_cast<size_t>(opts.ras_window), 0);
        int w_len = std::min(opts.ras_window, prompt_len);
        for (int i = 0; i < w_len; ++i) {
            h_hist[static_cast<size_t>(opts.ras_window - w_len + i)] = prompt_frames[(prompt_len - w_len + i) * frame_cols];
        }
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_history_.data(), h_hist.data(), static_cast<size_t>(opts.ras_window) * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    }

    int64_t bb_seq = prompt_len;
    int64_t tw_seq = prompt_len - 1;
    int32_t step0 = 0;
    int32_t seed_val = opts.seed;
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_bb_seqlen_.data(), &bb_seq, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_bb_pos_.data(), &bb_seq, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_tw_seqlen_.data(), &tw_seq, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_tw_pos_.data(), &tw_seq, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_step_.data(), &step0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    ENG_CHECK_CUDA(cudaMemcpyAsync(d_seed_.data(), &seed_val, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    ENG_CHECK_CUDA(stream_.synchronize());

    GenerateResult res;
    res.frame_cols = frame_cols;
    res.prefix_cache_hit = prefix_cache_hit;
    res.prefill_ms = elapsed_ms(t_pre0);

    // Reset LRU counters for this generation
    lru_hits_ = 0;
    lru_misses_ = 0;
    lru_bytes_h2d_ = 0;

    // ------------------------------------------------------------------
    // 2. Single-CUDA-Graph (resident) or Split-CUDA-Graph (offloaded MoE) Decode Loop
    //    Cleanly rolls back to eager execution on any capture/instantiation error (P1-11 / P1-E!)
    // ------------------------------------------------------------------
    const bool is_offloaded = (model_->plan.offloaded_moe_layers > 0);
    // Single CUDA Graph requires 100% resident model; Split CUDA Graph works for all offloaded-MoE
    // plans (including 2-bank shared_pool and offloaded Audio Tower) as long as Backbone Core is resident.
    bool use_graph = opts.use_cuda_graph &&
                     (is_offloaded
                          ? (model_->plan.offloaded_core_layers == 0)
                          : !model_->plan.any_linear_offloaded());
    if (use_graph && !graph_sig_.matches(opts, max_steps)) {
        auto t_cap0 = Clock::now();
        if (!is_offloaded) {
            destroy_graph();
            cudaError_t cap_err = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                try {
                    enqueue_decode_step(opts, max_steps, s);
                    cap_err = cudaStreamEndCapture(s, &decode_graph_);
                    if (cap_err == cudaSuccess) {
                        cap_err = cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0);
                    }
                } catch (...) {
                    cudaGraph_t bad = nullptr;
                    (void)cudaStreamEndCapture(s, &bad);
                    if (bad) (void)cudaGraphDestroy(bad);
                    destroy_graph();
                    cap_err = cudaErrorInvalidValue;
                }
            }
            if (cap_err == cudaSuccess && decode_graph_exec_ != nullptr) {
                graph_sig_ = GraphSignature{
                    true, opts.temperature, opts.top_k, opts.top_p,
                    opts.ras_temperature, opts.ras_top_k, opts.ras_top_p,
                    opts.ras_window, max_steps, opts.include_line_head
                };
                res.graph_capture_ms = elapsed_ms(t_cap0);
            } else {
                // P1-E: Clear per-thread sticky CUDA error before cleanly falling back to eager execution!
                (void)cudaGetLastError();
                destroy_graph();
                use_graph = false;
            }
        } else {
            if (capture_split_offload_graphs(opts, max_steps, s)) {
                res.graph_capture_ms = elapsed_ms(t_cap0);
            } else {
                use_graph = false;
            }
        }
    }
    res.used_cuda_graph = use_graph;

    auto t_dec0 = Clock::now();
    constexpr int kPollStride = 8;
    int steps_launched = 0;
    int emitted_steps = 0;
    bool hit_eos = false;
    std::vector<int64_t> stream_chunk_rows;
    if (on_frames) {
        stream_chunk_rows.resize(static_cast<size_t>(kPollStride) * frame_cols);
    }

    for (int step = 0; step < max_steps; ++step) {
        if (!is_offloaded) {
            if (use_graph) {
                ENG_CHECK_CUDA(cudaGraphLaunch(decode_graph_exec_, s));
            } else {
                enqueue_decode_step(opts, max_steps, s);
            }
        } else {
            run_decode_step_offloaded(opts, max_steps, use_graph, s);
        }
        ++steps_launched;

        if ((steps_launched % kPollStride) == 0 || steps_launched == max_steps) {
            ENG_CHECK_CUDA(cudaMemcpyAsync(h_done_pinned_.data(), d_done_mask_.data(), 1, cudaMemcpyDeviceToHost, s));
            ENG_CHECK_CUDA(stream_.synchronize());
            // P1-B: Query actual DXGI local usage vs budget when WDDM notifies a budget drop;
            // abort cleanly on sustained severe oversubscription (> 256 MiB over OS budget) instead of thrashing!
            if (budget_watcher_ && budget_watcher_->poll_budget_changed()) {
                const GpuInfo live = budget_watcher_->query_now();
                if (live.dxgi_valid && live.dxgi_local_usage > live.dxgi_local_budget) {
                    ++res.vram_budget_events;
                    const uint64_t over_b = live.dxgi_local_usage - live.dxgi_local_budget;
                    std::cerr << "[WDDM] VRAM budget pressure detected (over by "
                              << (over_b / (1024ull * 1024ull)) << " MiB)\n";
                    if (over_b > (256ull << 20)) {
                        throw std::runtime_error(
                            "WDDM VRAM budget exceeded by > 256 MiB due to competing GPU workload; aborting cleanly.");
                    }
                }
            }
            const bool done_flag = (*h_done_pinned_.as<uint8_t>() != 0);
            if (on_frames && steps_launched > emitted_steps) {
                const int n_new = steps_launched - emitted_steps;
                if (static_cast<int>(stream_chunk_rows.size()) < n_new * frame_cols) {
                    stream_chunk_rows.resize(static_cast<size_t>(n_new) * frame_cols);
                }
                ENG_CHECK_CUDA(cudaMemcpy(
                    stream_chunk_rows.data(),
                    d_taken_.as<int64_t>() + static_cast<size_t>(emitted_steps) * frame_cols,
                    static_cast<size_t>(n_new) * frame_cols * sizeof(int64_t),
                    cudaMemcpyDeviceToHost));
                int valid_n = n_new;
                for (int i = 0; i < n_new; ++i) {
                    if (stream_chunk_rows[static_cast<size_t>(i) * frame_cols] == cfg.eos_token_id) {
                        valid_n = i;
                        hit_eos = true;
                        break;
                    }
                }
                emitted_steps = steps_launched;
                bool keep_going = true;
                if (valid_n > 0) {
                    keep_going = on_frames(stream_chunk_rows.data(), valid_n, frame_cols, elapsed_ms(t_dec0));
                }
                if (done_flag) {
                    hit_eos = true;
                }
                if (hit_eos || !keep_going) {
                    break;
                }
            } else if (done_flag) {
                hit_eos = true;
                break;
            }
        }
    }
    ENG_CHECK_CUDA(stream_.synchronize());
    res.decode_ms = elapsed_ms(t_dec0);

    // Download taken frames and trim at first EOS (when hit_eos occurred mid-poll-stride)
    std::vector<int64_t> all_taken(static_cast<size_t>(steps_launched) * frame_cols);
    ENG_CHECK_CUDA(cudaMemcpy(
        all_taken.data(), d_taken_.data(),
        all_taken.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));

    int final_n = steps_launched;
    for (int i = 0; i < steps_launched; ++i) {
        if (all_taken[static_cast<size_t>(i) * frame_cols] == cfg.eos_token_id) {
            final_n = i;
            hit_eos = true;
            break;
        }
    }

    res.num_frames = final_n;
    res.hit_eos = hit_eos;
    res.lru_hits = lru_hits_;
    res.lru_misses = lru_misses_;
    res.lru_bytes_h2d = lru_bytes_h2d_;
    res.frames.assign(all_taken.begin(), all_taken.begin() + static_cast<size_t>(final_n) * frame_cols);
    if (steps_launched > 0) {
        res.ms_per_frame = res.decode_ms / static_cast<double>(steps_launched);
        // Drama 3 DAC frame duration = kCodecHopLength / kCodecSampleRate * 1000 ms
        res.realtime_x = kCodecFrameMs / std::max(res.ms_per_frame, 1e-6);
    }
    return res;
}

// ===========================================================================
// Teacher-Forced Quality Eval API (Official FP8 Teacher KL Verification!)
// ===========================================================================

TeacherEvalResult Drama3Engine::eval_teacher_forced(
    const int64_t* full_frames,
    int total_len,
    int prompt_len
) {
    if (!full_frames || prompt_len <= 0 || total_len <= prompt_len) {
        throw std::runtime_error("eval_teacher_forced: invalid sequence lengths");
    }
    const auto& cfg = model_->cfg;
    const auto& tc = cfg.text;
    const auto& ac = cfg.tower;
    const int H = tc.hidden_size;
    const int frame_cols = 1 + ac.num_codebooks;
    const int n_gen = total_len - prompt_len;
    const int V_audio = 1 + ac.vocab_size; // 4097
    const int n_res = ac.num_codebooks - 1; // 9

    if (total_len > max_seq_len_) {
        throw std::runtime_error("eval_teacher_forced: total_len exceeds max_seq_len");
    }

    CudaDeviceGuard guard(model_->plan.device_index);
    ENG_CHECK_CUDA(guard.status());
    reset_caches();

    cudaStream_t s = stream_.get();
    TeacherEvalResult out;
    out.num_gen = n_gen;
    out.c0_logits.reserve(static_cast<size_t>(n_gen) * V_audio);
    out.tw_logits.reserve(static_cast<size_t>(n_gen) * n_res * ac.vocab_size);
    out.hidden_gen.reserve(static_cast<size_t>(n_gen) * H);

    // 1. Run Backbone over `full_frames[0 .. total_len - 2]` in chunks of `prefill_chunk_`,
    //    storing ALL normalized hidden states `all_h [total_len - 1, H]` on GPU!
    const int run_len = total_len - 1;
    DeviceBuffer d_all_h;
    ENG_CHECK_CUDA(d_all_h.allocate(static_cast<size_t>(run_len) * H * 2));
    std::vector<int64_t> ids_chunk(prefill_chunk_);

    for (int p0 = 0; p0 < run_len; p0 += prefill_chunk_) {
        int len = std::min(prefill_chunk_, run_len - p0);
        for (int i = 0; i < len; ++i) ids_chunk[i] = full_frames[(p0 + i) * frame_cols];
        ENG_CHECK_CUDA(model_->embed_tokens_to_gpu(ids_chunk.data(), len, d_text_emb_.data(), s));
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_tw_frames_tmp_.data(), full_frames + static_cast<size_t>(p0) * frame_cols,
            static_cast<size_t>(len) * frame_cols * sizeof(int64_t), cudaMemcpyHostToDevice, s));
        ENG_CHECK_CUDA(ops_tower_embed_backbone(
            d_tw_frames_tmp_.as<int64_t>(), d_text_emb_.data(), model_->tower.codebook_embeddings.data(),
            d_x_buf_.data(), len, H, frame_cols, ac.vocab_size, ac.vq_backbone_codebooks,
            cfg.semantic_start_token_id, cfg.semantic_end_token_id, dtype_, s));

        run_backbone_layers(d_x_buf_.data(), len, p0, false, s);
        ENG_CHECK_CUDA(ops_rmsnorm(
            d_x_buf_.data(), model_->final_norm_w.data(),
            static_cast<uint8_t*>(d_all_h.data()) + static_cast<size_t>(p0) * H * 2,
            len, H, tc.rms_norm_eps, true, dtype_, dtype_, s));
        ENG_CHECK_CUDA(stream_.synchronize());
    }

    // 2. Extract hidden_gen & c0_logits at positions `[prompt_len - 1 .. total_len - 2]` (n_gen rows)
    const int gen_pos0 = prompt_len - 1;
    const uint8_t* d_gen_h = static_cast<const uint8_t*>(d_all_h.data()) + static_cast<size_t>(gen_pos0) * H * 2;
    dev_to_f32_append(d_gen_h, static_cast<size_t>(n_gen) * H, dtype_, out.hidden_gen);

    DeviceBuffer d_c0_chunk;
    ENG_CHECK_CUDA(d_c0_chunk.allocate(static_cast<size_t>(prefill_chunk_) * V_audio * 2));
    for (int g0 = 0; g0 < n_gen; g0 += prefill_chunk_) {
        int len = std::min(prefill_chunk_, n_gen - g0);
        ENG_CHECK_CUDA(ops_dense_linear(
            d_gen_h + static_cast<size_t>(g0) * H * 2, model_->audio_head_w.data(), nullptr,
            d_c0_chunk.data(), len, V_audio, H, dtype_, dtype_, s));
        ENG_CHECK_CUDA(stream_.synchronize());
        dev_to_f32_append(d_c0_chunk.data(), static_cast<size_t>(len) * V_audio, dtype_, out.c0_logits);
    }

    // 3. Run 13L Audio Tower over `0 .. run_len - 1` in chunks, capturing all 9 head logits on `gen_pos0 .. run_len - 1`!
    out.tw_logits.resize(static_cast<size_t>(n_gen) * n_res * ac.vocab_size);
    DeviceBuffer d_cb_chunk;
    ENG_CHECK_CUDA(d_cb_chunk.allocate(static_cast<size_t>(prefill_chunk_) * ac.vocab_size * 2));
    std::vector<int64_t> codes_all_host(static_cast<size_t>(ac.num_codebooks) * prefill_chunk_);
    std::vector<int64_t> mtok_chunk(prefill_chunk_);
    std::vector<float> tmp_head;

    for (int p0 = 0; p0 < run_len; p0 += prefill_chunk_) {
        int len = std::min(prefill_chunk_, run_len - p0);
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_tw_prev_tmp_.data(), full_frames + static_cast<size_t>(p0) * frame_cols,
            static_cast<size_t>(len) * frame_cols * sizeof(int64_t), cudaMemcpyHostToDevice, s));
        ENG_CHECK_CUDA(ops_tower_unseen_embed(
            d_tw_prev_tmp_.as<int64_t>(), model_->tower.codebook_embeddings.data(), d_tw_unseen_.data(),
            len, ac.dim, frame_cols, ac.num_codebooks, ac.vocab_size, ac.vq_backbone_codebooks,
            cfg.semantic_start_token_id, cfg.semantic_end_token_id, dtype_, s));

        for (int i = 0; i < len; ++i) {
            mtok_chunk[i] = full_frames[(p0 + 1 + i) * frame_cols + 0];
            for (int cb = 0; cb < n_res; ++cb) {
                codes_all_host[static_cast<size_t>(cb) * len + i] =
                    full_frames[(p0 + 1 + i) * frame_cols + 1 + cb];
            }
        }
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_tw_mtok_tmp_.data(), mtok_chunk.data(),
            static_cast<size_t>(len) * sizeof(int64_t), cudaMemcpyHostToDevice, s));
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_tw_codes_all_.data(), codes_all_host.data(),
            static_cast<size_t>(n_res) * len * sizeof(int64_t), cudaMemcpyHostToDevice, s));

        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_tw_h_cur_.data(),
            static_cast<const uint8_t*>(d_all_h.data()) + static_cast<size_t>(p0) * H * 2,
            static_cast<size_t>(len) * H * 2, cudaMemcpyDeviceToDevice, s));

        void* cur_h = d_tw_h_cur_.data();
        void* nxt_h = d_tw_h_nxt_.data();
        const int64_t* d_c0_col = d_tw_codes_all_.as<int64_t>();
        for (int ti = 0; ti < ac.shared_enrichment_layers; ++ti) {
            run_tower_layer(
                model_->tower.shared[ti], ti,
                d_c0_col, d_tw_mtok_tmp_.as<int64_t>(),
                (ti == 0) ? d_tw_unseen_.data() : nullptr,
                cur_h, nxt_h, len, p0, false, s);
            std::swap(cur_h, nxt_h);
        }

        int ov_start = std::max(p0, gen_pos0);
        int ov_end = std::min(p0 + len, run_len);
        int ov_cnt = std::max(0, ov_end - ov_start);

        for (int ti = 0; ti < n_res; ++ti) {
            const int64_t* d_cb_col = d_tw_codes_all_.as<int64_t>() + static_cast<size_t>(ti) * len;
            run_tower_layer(
                model_->tower.residual[ti], ac.shared_enrichment_layers + ti,
                d_cb_col, d_tw_mtok_tmp_.as<int64_t>(), nullptr,
                cur_h, nxt_h, len, p0, false, s);
            std::swap(cur_h, nxt_h);

            if (ov_cnt > 0) {
                int local_off = ov_start - p0;
                ENG_CHECK_CUDA(ops_dense_linear(
                    static_cast<const uint8_t*>(cur_h) + static_cast<size_t>(local_off) * ac.dim * 2,
                    model_->tower.heads[ti].data(), nullptr,
                    d_cb_chunk.data(), ov_cnt, ac.vocab_size, ac.dim, dtype_, dtype_, s));
                ENG_CHECK_CUDA(stream_.synchronize());
                tmp_head.clear();
                dev_to_f32_append(d_cb_chunk.data(), static_cast<size_t>(ov_cnt) * ac.vocab_size, dtype_, tmp_head);
                for (int r = 0; r < ov_cnt; ++r) {
                    int g_idx = (ov_start + r) - gen_pos0;
                    std::memcpy(
                        out.tw_logits.data() + (static_cast<size_t>(g_idx) * n_res + ti) * ac.vocab_size,
                        tmp_head.data() + static_cast<size_t>(r) * ac.vocab_size,
                        static_cast<size_t>(ac.vocab_size) * sizeof(float));
                }
            }
        }
        ENG_CHECK_CUDA(stream_.synchronize());
    }

    return out;
}


} // namespace say_a::fitq2
