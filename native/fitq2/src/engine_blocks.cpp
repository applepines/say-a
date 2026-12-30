// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "engine_internal.h"

namespace say_a::fitq2 {
using namespace engine_detail;

// ===========================================================================
// Backbone Layer Execution (DeltaNet + FullAttn + MoE)
// ===========================================================================

void Drama3Engine::run_deltanet_block(
    const BackboneLayerWeights& layer,
    int cache_slot,
    const void* d_h,
    void* d_out,
    int M,
    bool is_decode,
    bool have_qkvz_a8,
    cudaStream_t stream
) {
    const auto& tc = model_->cfg.text;
    const auto& la = layer.lin;
    const int H = tc.hidden_size;
    const int conv_dim = tc.conv_dim();
    const int val_dim = tc.val_dim();
    const int H_k = tc.linear_num_key_heads;
    const int H_v = tc.linear_num_value_heads;
    const int D_k = tc.linear_key_head_dim;
    const int D_v = tc.linear_value_head_dim;

    const void* qkv_src = nullptr;
    int qkv_stride = conv_dim;
    const void* z_src = nullptr;
    int z_tok_stride = 0;

    // Overlap small DeltaNet a/b gate projections + gate math on aux_stream_ with QKVZ + conv1d on decode (CUDA-Graph safe!).
    // On AMD HIP Graphs, cross-stream event fork/join nodes trigger queue barriers that cost ~8 ms/step;
    // executing sequentially on a single stream keeps the hardware command processor fully pipelined.
#if defined(SAY_A_USE_HIP)
    const bool overlap_gates = false;
    (void)is_decode;
#else
    const bool overlap_gates = (is_decode && M == 1);
#endif
    cudaStream_t gate_stream = stream;
    if (overlap_gates) {
        gate_stream = aux_stream_.get();
        ENG_CHECK_CUDA(cudaEventRecord(ev_fork_, stream));
        ENG_CHECK_CUDA(cudaStreamWaitEvent(gate_stream, ev_fork_, 0));
    }

    ENG_CHECK_CUDA(ops_dense_linear(d_h, la.in_proj_a.data(), nullptr, d_a_proj_.data(), M, H_v, H, dtype_, dtype_, gate_stream));
    ENG_CHECK_CUDA(ops_dense_linear(d_h, la.in_proj_b.data(), nullptr, d_b_proj_.data(), M, H_v, H, dtype_, dtype_, gate_stream));
    ENG_CHECK_CUDA(ops_deltanet_gates(
        d_a_proj_.data(), d_b_proj_.data(), la.A_log.as<float>(), la.dt_bias.as<float>(),
        d_dn_g_.as<float>(), d_dn_beta_.as<float>(), M, H_v, dtype_, gate_stream));

    if (la.fused_qkvz) {
        if (have_qkvz_a8) {
            ENG_CHECK_CUDA(la.combined_qkvz.forward_from_a8(
                lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
                d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
        } else {
            ENG_CHECK_CUDA(la.combined_qkvz.forward(d_h, d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
        }
        qkv_src = d_qkvz_.data();
        qkv_stride = conv_dim + val_dim;
        z_src = static_cast<const uint8_t*>(d_qkvz_.data()) + static_cast<size_t>(conv_dim) * 2;
        z_tok_stride = conv_dim + val_dim;
    } else {
        ENG_CHECK_CUDA(la.in_proj_qkv.forward(d_h, d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
        ENG_CHECK_CUDA(la.in_proj_z.forward(d_h, d_z_sep_.data(), M, dtype_, lin_scratch_, stream));
        qkv_src = d_qkvz_.data();
        qkv_stride = conv_dim;
        z_src = d_z_sep_.data();
        z_tok_stride = 0;
    }

    if (is_decode) {
        ENG_CHECK_CUDA(ops_causal_conv1d_step_silu(
            qkv_src, qkv_stride, la.conv1d_w.data(),
            dn_conv_states_[cache_slot].data(), d_qkv_act_.data(),
            1, conv_dim, dtype_, stream));
    } else {
        ENG_CHECK_CUDA(ops_causal_conv1d_prefill_silu(
            qkv_src, qkv_stride, la.conv1d_w.data(),
            dn_conv_states_[cache_slot].data(), d_qkv_act_.data(),
            1, M, conv_dim, dtype_, stream));
    }

    if (overlap_gates) {
        ENG_CHECK_CUDA(cudaEventRecord(ev_join_, gate_stream));
        ENG_CHECK_CUDA(cudaStreamWaitEvent(stream, ev_join_, 0));
    }

    ENG_CHECK_CUDA(ops_deltanet_recurrent(
        d_qkv_act_.data(), d_dn_g_.as<float>(), d_dn_beta_.as<float>(),
        dn_ssm_states_[cache_slot].as<float>(), d_dn_y_f32_.as<float>(),
        1, M, H_k, H_v, D_k, D_v, dtype_, stream));

    ENG_CHECK_CUDA(ops_gated_rmsnorm(
        d_dn_y_f32_.as<float>(), z_src, la.norm_w.data(), d_dn_ynorm_.data(),
        M, H_v, D_v, z_tok_stride, tc.rms_norm_eps, dtype_, stream));

    ENG_CHECK_CUDA(la.out_proj.forward(d_dn_ynorm_.data(), d_out, M, dtype_, lin_scratch_, stream));
}

void Drama3Engine::run_fullattn_block(
    const BackboneLayerWeights& layer,
    int cache_slot,
    const void* d_h,
    void* d_out,
    int M,
    int start_pos,
    bool is_decode,
    bool have_qkv_a8,
    cudaStream_t stream
) {
    const auto& tc = model_->cfg.text;
    const auto& sa = layer.attn;
    const int H_q = tc.num_attention_heads;
    const int H_kv = tc.num_key_value_heads;
    const int D = tc.head_dim;
    const int q_raw_w = tc.q_dim() * (tc.attn_output_gate ? 2 : 1);
    const int kv_dim = tc.kv_dim();

    const void* q_src = nullptr;
    const void* k_src = nullptr;
    const void* v_src = nullptr;
    int q_stride = q_raw_w;
    int k_stride = kv_dim;
    int v_stride = kv_dim;

    if (sa.fused_qkv) {
        if (have_qkv_a8) {
            ENG_CHECK_CUDA(sa.combined_qkv.forward_from_a8(
                lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
                d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
        } else {
            ENG_CHECK_CUDA(sa.combined_qkv.forward(d_h, d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
        }
        int tot_stride = q_raw_w + 2 * kv_dim;
        q_src = d_qkvz_.data();
        k_src = static_cast<const uint8_t*>(d_qkvz_.data()) + static_cast<size_t>(q_raw_w) * 2;
        v_src = static_cast<const uint8_t*>(d_qkvz_.data()) + static_cast<size_t>(q_raw_w + kv_dim) * 2;
        q_stride = k_stride = v_stride = tot_stride;
    } else {
        ENG_CHECK_CUDA(sa.q_proj.forward(d_h, d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
        ENG_CHECK_CUDA(sa.k_proj.forward(d_h, d_k_sep_.data(), M, dtype_, lin_scratch_, stream));
        ENG_CHECK_CUDA(sa.v_proj.forward(d_h, d_v_sep_.data(), M, dtype_, lin_scratch_, stream));
        q_src = d_qkvz_.data();
        k_src = d_k_sep_.data();
        v_src = d_v_sep_.data();
    }

    const int64_t* pos_p = is_decode ? d_bb_pos_.as<int64_t>() : nullptr;
    ENG_CHECK_CUDA(ops_qkv_prep_rope_scatter(
        q_src, q_stride, k_src, k_stride, v_src, v_stride,
        tc.use_qk_norm ? sa.q_norm_w.data() : nullptr,
        tc.use_qk_norm ? sa.k_norm_w.data() : nullptr,
        d_q_prepped_.data(), bb_k_caches_[cache_slot].data(), bb_v_caches_[cache_slot].data(),
        pos_p, start_pos, 1, M, H_q, H_kv, max_seq_len_, D,
        tc.rot_dim(), tc.rope_theta, tc.rms_norm_eps,
        tc.attn_output_gate, tc.rotary_interleaved, dtype_, stream));

    if (is_decode) {
        ENG_CHECK_CUDA(ops_gqa_decode_attn(
            d_q_prepped_.data(), bb_k_caches_[cache_slot].data(), bb_v_caches_[cache_slot].data(),
            pos_p, d_attn_raw_.data(), 1, H_q, H_kv, max_seq_len_, D, dtype_, stream));
    } else {
        ENG_CHECK_CUDA(ops_gqa_prefill_attn(
            d_q_prepped_.data(), nullptr, nullptr,
            bb_k_caches_[cache_slot].data(), bb_v_caches_[cache_slot].data(),
            d_attn_raw_.data(), 1, M, start_pos, H_q, H_kv, max_seq_len_, D, dtype_, stream));
    }

    if (tc.attn_output_gate) {
        ENG_CHECK_CUDA(ops_attn_output_gate(
            d_attn_raw_.data(), q_src, d_attn_raw_.data(),
            M, H_q, D, q_stride, true, dtype_, stream));
    }
    ENG_CHECK_CUDA(sa.o_proj.forward(d_attn_raw_.data(), d_out, M, dtype_, lin_scratch_, stream));
}


void Drama3Engine::run_backbone_layers(void* d_x, int M, int start_pos, bool is_decode, cudaStream_t stream) {
    const auto& tc = model_->cfg.text;
    const int H = tc.hidden_size;
    const size_t total_elems = static_cast<size_t>(M) * H;

    for (int li = 0; li < tc.num_hidden_layers; ++li) {
        const auto& layer = model_->layers[li];
        int slot = layer_cache_slot_[li];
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
                    d_x, layer.input_ln_w.data(), layer.lin.combined_qkvz.signs_in->as<int8_t>(),
                    d_h_buf_.data(),
                    lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
                    M, H, tc.rms_norm_eps, 1, dtype_, stream));
            } else {
                ENG_CHECK_CUDA(ops_rmsnorm(d_x, layer.input_ln_w.data(), d_h_buf_.data(), M, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
            }
            run_deltanet_block(layer, slot, d_h_buf_.data(), d_block_out_.data(), M, is_decode, fuse_dn, stream);
        } else {
            const bool fuse_sa =
                allow_fuse &&
                layer.attn.fused_qkv &&
                layer.attn.combined_qkv.rot_in == 128 &&
                layer.attn.combined_qkv.signs_in != nullptr &&
                (H % 128) == 0;
            if (fuse_sa) {
                // FullAttn consumes ONLY the rotated A8 input -> y_opt=nullptr skips HBM write of d_h_buf_!
                ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
                    d_x, layer.input_ln_w.data(), layer.attn.combined_qkv.signs_in->as<int8_t>(),
                    nullptr,
                    lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
                    M, H, tc.rms_norm_eps, 1, dtype_, stream));
            } else {
                ENG_CHECK_CUDA(ops_rmsnorm(d_x, layer.input_ln_w.data(), d_h_buf_.data(), M, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
            }
            run_fullattn_block(layer, slot, d_h_buf_.data(), d_block_out_.data(), M, start_pos, is_decode, fuse_sa, stream);
        }
        ENG_CHECK_CUDA(ops_residual_add(d_x, d_block_out_.data(), d_x, total_elems, dtype_, stream));

        const bool fuse_moe =
            allow_fuse &&
            !layer.moe.gu_per_expert_in &&
            layer.moe.gu_si != nullptr &&
            (H % 128) == 0;
        if (fuse_moe) {
            ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
                d_x, layer.post_attn_ln_w.data(), layer.moe.gu_si->as<int8_t>(),
                d_h_buf_.data(),
                d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
                M, H, tc.rms_norm_eps, 1, dtype_, stream));
        } else {
            ENG_CHECK_CUDA(ops_rmsnorm(d_x, layer.post_attn_ln_w.data(), d_h_buf_.data(), M, H, tc.rms_norm_eps, true, dtype_, dtype_, stream));
        }
        run_moe_block(layer, d_h_buf_.data(), d_block_out_.data(), M, fuse_moe, stream);
        ENG_CHECK_CUDA(ops_residual_add(d_x, d_block_out_.data(), d_x, total_elems, dtype_, stream));
    }
}

// ===========================================================================
// Audio Tower Layer Execution (4 Shared + 9 Residual)
// ===========================================================================

void Drama3Engine::run_tower_layer(
    const TowerLayerWeights& layer,
    int cache_slot,
    const int64_t* d_codes,
    const int64_t* d_main_tok,
    const void* d_extra_emb,
    const void* d_hidden,
    void* d_out,
    int M,
    int start_pos,
    bool is_decode,
    cudaStream_t stream
) {
    const auto& ac = model_->cfg.tower;
    const auto& cfg = model_->cfg;
    const int D_mod = ac.dim;
    const int H_q = ac.n_head;
    const int H_kv = ac.n_local_heads;
    const int D_h = ac.head_dim;
    const int q_dim = ac.q_dim();
    const int kv_dim = ac.kv_dim();
    const int qkv_stride = (ac.attention_output_gate ? 2 * q_dim : q_dim) + 2 * kv_dim;
    const size_t total_elems = static_cast<size_t>(M) * D_mod;

    // 1. Fused embedding + where(is_sem) + extra_emb + enorm/hnorm + cat -> eh_proj
    ENG_CHECK_CUDA(ops_tower_prep_eh(
        d_codes, d_main_tok, layer.embedding.data(), d_extra_emb, d_hidden,
        layer.enorm_w.data(), layer.hnorm_w.data(), d_tw_eh_cat_.data(),
        M, ac.vocab_size, D_mod, cfg.semantic_start_token_id, cfg.semantic_end_token_id,
        ac.norm_eps, dtype_, stream));
    ENG_CHECK_CUDA(layer.eh_proj.forward(d_tw_eh_cat_.data(), d_out, M, dtype_, lin_scratch_, stream));

    // 2. Attention (auto-fuses RMSNorm + Rot128 + A8 when Tower uses standard FITQ2 plain8/packed!)
    const bool allow_fuse = model_->plan.allow_fusion;
    const bool fuse_tw_attn =
        allow_fuse &&
        layer.wqkv.rot_in == 128 &&
        layer.wqkv.signs_in != nullptr &&
        (D_mod % 128) == 0;
    if (fuse_tw_attn) {
        ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
            d_out, layer.attn_norm_w.data(), layer.wqkv.signs_in->as<int8_t>(),
            nullptr,
            lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
            M, D_mod, ac.norm_eps, 1, dtype_, stream));
        ENG_CHECK_CUDA(layer.wqkv.forward_from_a8(
            lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
            d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
    } else {
        ENG_CHECK_CUDA(ops_rmsnorm(d_out, layer.attn_norm_w.data(), d_h_buf_.data(), M, D_mod, ac.norm_eps, true, dtype_, dtype_, stream));
        ENG_CHECK_CUDA(layer.wqkv.forward(d_h_buf_.data(), d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
    }

    const uint8_t* qkv_bytes = static_cast<const uint8_t*>(d_qkvz_.data());
    const void* q_src = qkv_bytes;
    const void* gate_src = qkv_bytes + static_cast<size_t>(q_dim) * 2;
    const size_t k_off = static_cast<size_t>(ac.attention_output_gate ? 2 * q_dim : q_dim);
    const void* k_src = qkv_bytes + k_off * 2;
    const void* v_src = qkv_bytes + (k_off + kv_dim) * 2;

    const int64_t* pos_p = is_decode ? d_tw_pos_.as<int64_t>() : nullptr;
    ENG_CHECK_CUDA(ops_qkv_prep_rope_scatter(
        q_src, qkv_stride, k_src, qkv_stride, v_src, qkv_stride,
        layer.q_norm_w.data(), layer.k_norm_w.data(),
        d_q_prepped_.data(), tw_k_caches_[cache_slot].data(), tw_v_caches_[cache_slot].data(),
        pos_p, start_pos, 1, M, H_q, H_kv, max_seq_len_, D_h,
        ac.rot_dim(), ac.rope_base, ac.norm_eps,
        false, ac.rotary_interleaved, dtype_, stream));

    if (is_decode) {
        ENG_CHECK_CUDA(ops_gqa_decode_attn(
            d_q_prepped_.data(), tw_k_caches_[cache_slot].data(), tw_v_caches_[cache_slot].data(),
            pos_p, d_attn_raw_.data(), 1, H_q, H_kv, max_seq_len_, D_h, dtype_, stream));
    } else {
        ENG_CHECK_CUDA(ops_gqa_prefill_attn(
            d_q_prepped_.data(), nullptr, nullptr,
            tw_k_caches_[cache_slot].data(), tw_v_caches_[cache_slot].data(),
            d_attn_raw_.data(), 1, M, start_pos, H_q, H_kv, max_seq_len_, D_h, dtype_, stream));
    }

    if (ac.attention_output_gate) {
        ENG_CHECK_CUDA(ops_attn_output_gate(
            d_attn_raw_.data(), gate_src, d_attn_raw_.data(),
            M, H_q, D_h, qkv_stride, false, dtype_, stream));
    }
    ENG_CHECK_CUDA(layer.wo.forward(d_attn_raw_.data(), d_block_out_.data(), M, dtype_, lin_scratch_, stream));
    ENG_CHECK_CUDA(ops_residual_add(d_out, d_block_out_.data(), d_out, total_elems, dtype_, stream));

    // 3. SwiGLU FFN + final_layernorm (auto-fuses RMSNorm+Rot128+A8 & SiLU*Mul+Rot128+A8 for FITQ2 Tower!)
    const bool fuse_tw_ffn =
        allow_fuse &&
        layer.w13.rot_in == 128 &&
        layer.w13.signs_in != nullptr &&
        (D_mod % 128) == 0;
    if (fuse_tw_ffn) {
        ENG_CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
            d_out, layer.ffn_norm_w.data(), layer.w13.signs_in->as<int8_t>(),
            nullptr,
            lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
            M, D_mod, ac.norm_eps, 1, dtype_, stream));
        ENG_CHECK_CUDA(layer.w13.forward_from_a8(
            lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
            d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
    } else {
        ENG_CHECK_CUDA(ops_rmsnorm(d_out, layer.ffn_norm_w.data(), d_h_buf_.data(), M, D_mod, ac.norm_eps, true, dtype_, dtype_, stream));
        ENG_CHECK_CUDA(layer.w13.forward(d_h_buf_.data(), d_qkvz_.data(), M, dtype_, lin_scratch_, stream));
    }
    const bool fuse_tw_w2 =
        allow_fuse &&
        layer.w2.rot_in == 128 &&
        layer.w2.signs_in != nullptr &&
        (ac.intermediate_size % 128) == 0;
    if (fuse_tw_w2) {
        ENG_CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
            d_qkvz_.data(), layer.w2.signs_in->as<int8_t>(), nullptr,
            lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
            M, ac.intermediate_size, dtype_, 0, stream));
        ENG_CHECK_CUDA(layer.w2.forward_from_a8(
            lin_scratch_.a_q.as<int8_t>(), lin_scratch_.a_scale.as<float>(), lin_scratch_.a_sum.as<int32_t>(),
            d_block_out_.data(), M, dtype_, lin_scratch_, stream));
    } else {
        ENG_CHECK_CUDA(ops_silu_mul_split(d_qkvz_.data(), d_sh_mid_.data(), M, ac.intermediate_size, dtype_, stream));
        ENG_CHECK_CUDA(layer.w2.forward(d_sh_mid_.data(), d_block_out_.data(), M, dtype_, lin_scratch_, stream));
    }
    ENG_CHECK_CUDA(ops_residual_add(d_out, d_block_out_.data(), d_out, total_elems, dtype_, stream));
    ENG_CHECK_CUDA(ops_rmsnorm(d_out, layer.final_ln_w.data(), d_out, M, D_mod, ac.norm_eps, true, dtype_, dtype_, stream));
}


} // namespace say_a::fitq2
