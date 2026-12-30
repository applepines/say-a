// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "engine_internal.h"

namespace say_a::fitq2 {
using namespace engine_detail;

void Drama3Engine::run_moe_shared_expert(
    const BackboneLayerWeights& layer,
    const void* d_h,
    int M,
    bool have_shared_a8,
    LinearScratch& scratch,
    cudaStream_t stream
) {
    const auto& moe = layer.moe;
    const int H = moe.hidden;
    const int I = moe.inter;

    if (moe.fused_sh_gu) {
        if (moe.sh_reuses_moe_a8 && have_shared_a8) {
            ENG_CHECK_CUDA(moe.sh_gu.forward_from_a8(
                d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
                d_sh_gu_.data(), M, dtype_, scratch, stream));
        } else {
            ENG_CHECK_CUDA(moe.sh_gu.forward(d_h, d_sh_gu_.data(), M, dtype_, scratch, stream));
        }
        ENG_CHECK_CUDA(ops_silu_mul_split(d_sh_gu_.data(), d_sh_mid_.data(), M, I, dtype_, stream));
    } else {
        void* sh_g_dst = d_sh_gu_.data();
        void* sh_u_dst = static_cast<uint8_t*>(d_sh_gu_.data()) + static_cast<size_t>(M) * I * 2;
        if (moe.sh_reuses_moe_a8 && have_shared_a8) {
            ENG_CHECK_CUDA(moe.sh_g.forward_from_a8(
                d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
                sh_g_dst, M, dtype_, scratch, stream));
            ENG_CHECK_CUDA(moe.sh_u.forward_from_a8(
                d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
                sh_u_dst, M, dtype_, scratch, stream));
        } else {
            ENG_CHECK_CUDA(moe.sh_g.forward(d_h, sh_g_dst, M, dtype_, scratch, stream));
            ENG_CHECK_CUDA(moe.sh_u.forward(d_h, sh_u_dst, M, dtype_, scratch, stream));
        }
        ENG_CHECK_CUDA(ops_silu_mul_pair(sh_g_dst, sh_u_dst, d_sh_mid_.data(), M, I, dtype_, stream));
    }

    ENG_CHECK_CUDA(moe.sh_dn.forward(d_sh_mid_.data(), d_sh_out_.data(), M, dtype_, scratch, stream));
    ENG_CHECK_CUDA(ops_dense_linear(d_h, moe.sgate_w.data(), nullptr, d_sh_gate_.data(), M, 1, H, dtype_, dtype_, stream));
    ENG_CHECK_CUDA(ops_mul_sigmoid_scalar_gate(d_sh_out_.data(), d_sh_gate_.data(), d_sh_out_.data(), M, H, dtype_, stream));
}

void Drama3Engine::enqueue_moe_pre_offload_m1(
    const BackboneLayerWeights& layer,
    const void* d_h,
    bool have_moe_x_a8,
    cudaStream_t stream
) {
    const auto& moe = layer.moe;
    const int H = moe.hidden;
    const int E = moe.num_experts;
    const int top_k = moe.top_k;

    if (moe.gu_per_expert_in) {
        throw std::runtime_error("Per-expert gate_up signs_in is not yet supported in run_moe_block");
    }
    ENG_CHECK_CUDA(ops_dense_linear(d_h, moe.gate_w.data(), nullptr, d_router_logits_.data(), 1, E, H, dtype_, dtype_, stream));
    ENG_CHECK_CUDA(ops_moe_router_topk(d_router_logits_.data(), d_topk_w_.data(), d_topk_ids_.as<int64_t>(), 1, E, top_k, dtype_, stream));
    ENG_CHECK_CUDA(cudaMemcpyAsync(
        h_topk_pinned_.data(), d_topk_ids_.data(),
        static_cast<size_t>(top_k) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    if (!have_moe_x_a8) {
        ENG_CHECK_CUDA(fitq2_rot_a8_block128(
            d_h, moe.gu_si->as<int8_t>(), nullptr,
            d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
            1, H, dtype_, 0, stream));
    }
}

void Drama3Engine::host_prepare_moe_offload_m1(
    const BackboneLayerWeights& layer,
    cudaStream_t compute_stream
) {
    const auto& moe = layer.moe;
    const bool shared_pool = model_->plan.moe_shared_pool;
    const int bank = shared_pool ? (layer.layer_idx & 1) : 0;
    auto& cache = shared_pool ? moe_lru_[static_cast<size_t>(bank)] : moe_lru_[layer.layer_idx];
    const int H = moe.hidden;
    const int I = moe.inter;
    const int top_k = moe.top_k;
    cudaStream_t cpy_s = copy_stream_.get();

    const int64_t* h_topk = h_topk_pinned_.as<int64_t>();
    int64_t* h_slots = h_slot_ids_pinned_.as<int64_t>();

    uint8_t* stage_base = h_moe_stage_.data() ? h_moe_stage_.as<uint8_t>() : h_moe_stage_fallback_.data();
    const size_t stage_cap = h_moe_stage_.data() ? h_moe_stage_.size() : h_moe_stage_fallback_.size();

    const size_t gu_st_b = moe.gu_words_per_exp * sizeof(uint32_t);
    const size_t gu_sru_b = static_cast<size_t>(2 * I) * sizeof(float);
    const size_t gu_so_b = (moe.gu_rot_out > 1) ? static_cast<size_t>(2 * I) : 0u;
    const size_t dn_st_b = moe.dn_words_per_exp * sizeof(uint32_t);
    const size_t dn_sru_b = static_cast<size_t>(H) * sizeof(float);
    const size_t dn_so_b = (moe.dn_rot_out > 1) ? static_cast<size_t>(H) : 0u;
    const size_t dn_si_b = moe.dn_per_expert_in ? static_cast<size_t>(I) : 0u;
    const size_t exp_total_b = gu_st_b + gu_sru_b + gu_so_b + dn_st_b + dn_sru_b + dn_so_b + dn_si_b;

    lru_needed_.clear();
    lru_miss_list_.clear();
    for (int k = 0; k < top_k; ++k) {
        int e = static_cast<int>(h_topk[k]);
        if (!lru_seen_[static_cast<size_t>(e)]) {
            lru_seen_[static_cast<size_t>(e)] = 1;
            lru_needed_.push_back(e);
        }
    }
    for (int e : lru_needed_) lru_seen_[static_cast<size_t>(e)] = 0;

    // Fast path for 2-bank ping-pong shared pool:
    // Bank (layer_idx & 1) was last consumed by layer (layer_idx - 2), which already completed before
    // layer (layer_idx - 1)'s ev_topk_ready_ — so ZERO cudaStreamSynchronize(compute_stream) is needed!
    // Pack all n_u <= top_k experts contiguously into this bank's dedicated half of h_moe_stage_
    // and issue just 7 batched H2D DMA transfers instead of 56 per layer!
    if (shared_pool) {
        const size_t n_u = lru_needed_.size();
        const size_t total_batch_b = n_u * exp_total_b;
        const size_t half_cap = stage_cap / 2u;

        // Map topk_ids -> sequential slots [0 .. n_u-1]
        for (int k = 0; k < top_k; ++k) {
            const int e = static_cast<int>(h_topk[k]);
            int slot = 0;
            for (size_t i = 0; i < n_u; ++i) {
                if (lru_needed_[i] == e) {
                    slot = static_cast<int>(i);
                    break;
                }
            }
            h_slots[k] = static_cast<int64_t>(slot);
        }
        lru_misses_ += n_u;

        if (total_batch_b <= half_cap && n_u > 0) {
            uint8_t* bank_stage = stage_base + static_cast<size_t>(bank) * half_cap;
            size_t off = 0;
            auto batch_copy = [&](auto src_fn, void* dst_gpu, size_t per_exp_b) {
                if (per_exp_b == 0) return;
                uint8_t* dst_stage = bank_stage + off;
                for (size_t i = 0; i < n_u; ++i) {
                    const size_t e_u = static_cast<size_t>(lru_needed_[i]);
                    std::memcpy(dst_stage + i * per_exp_b, src_fn(e_u), per_exp_b);
                }
                const size_t tot_b = n_u * per_exp_b;
                ENG_CHECK_CUDA(cudaMemcpyAsync(dst_gpu, dst_stage, tot_b, cudaMemcpyHostToDevice, cpy_s));
                off += tot_b;
                lru_bytes_h2d_ += tot_b;
            };
            batch_copy([&](size_t e_u) { return moe.cpu_gu_streams.data() + e_u * moe.gu_words_per_exp; },
                       cache.gu_streams.data(), gu_st_b);
            batch_copy([&](size_t e_u) { return moe.cpu_gu_sru.data() + e_u * (2 * I); },
                       cache.gu_sru.data(), gu_sru_b);
            if (gu_so_b > 0) {
                batch_copy([&](size_t e_u) { return moe.cpu_gu_so.data() + e_u * (2 * I); },
                           cache.gu_so.data(), gu_so_b);
            }
            batch_copy([&](size_t e_u) { return moe.cpu_dn_streams.data() + e_u * moe.dn_words_per_exp; },
                       cache.dn_streams.data(), dn_st_b);
            batch_copy([&](size_t e_u) { return moe.cpu_dn_sru.data() + e_u * H; },
                       cache.dn_sru.data(), dn_sru_b);
            if (dn_so_b > 0) {
                batch_copy([&](size_t e_u) { return moe.cpu_dn_so.data() + e_u * H; },
                           cache.dn_so.data(), dn_so_b);
            }
            if (dn_si_b > 0) {
                batch_copy([&](size_t e_u) { return moe.cpu_dn_si.data() + e_u * I; },
                           cache.dn_si.data(), dn_si_b);
            }
        } else {
            // Low-RAM staging fallback when half_cap < 8 experts
            ENG_CHECK_CUDA(cudaStreamSynchronize(cpy_s));
            size_t stage_off = 0;
            auto stage_and_copy_fb = [&](const void* src_cpu, void* dst_gpu, size_t nbytes) {
                if (nbytes == 0) return;
                const uint8_t* sp = static_cast<const uint8_t*>(src_cpu);
                uint8_t* dp = static_cast<uint8_t*>(dst_gpu);
                size_t left = nbytes;
                while (left > 0) {
                    if (stage_off >= stage_cap) {
                        ENG_CHECK_CUDA(cudaStreamSynchronize(cpy_s));
                        stage_off = 0;
                    }
                    const size_t chunk = std::min(left, stage_cap - stage_off);
                    std::memcpy(stage_base + stage_off, sp, chunk);
                    ENG_CHECK_CUDA(cudaMemcpyAsync(dp, stage_base + stage_off, chunk, cudaMemcpyHostToDevice, cpy_s));
                    stage_off += chunk;
                    sp += chunk;
                    dp += chunk;
                    left -= chunk;
                    lru_bytes_h2d_ += chunk;
                }
            };
            for (size_t i = 0; i < n_u; ++i) {
                const size_t e_u = static_cast<size_t>(lru_needed_[i]);
                stage_and_copy_fb(moe.cpu_gu_streams.data() + e_u * moe.gu_words_per_exp,
                                  cache.gu_streams.as<uint32_t>() + i * moe.gu_words_per_exp, gu_st_b);
                stage_and_copy_fb(moe.cpu_gu_sru.data() + e_u * (2 * I),
                                  cache.gu_sru.as<float>() + i * (2 * I), gu_sru_b);
                if (gu_so_b > 0) {
                    stage_and_copy_fb(moe.cpu_gu_so.data() + e_u * (2 * I),
                                      cache.gu_so.as<int8_t>() + i * (2 * I), gu_so_b);
                }
                stage_and_copy_fb(moe.cpu_dn_streams.data() + e_u * moe.dn_words_per_exp,
                                  cache.dn_streams.as<uint32_t>() + i * moe.dn_words_per_exp, dn_st_b);
                stage_and_copy_fb(moe.cpu_dn_sru.data() + e_u * H,
                                  cache.dn_sru.as<float>() + i * H, dn_sru_b);
                if (dn_so_b > 0) {
                    stage_and_copy_fb(moe.cpu_dn_so.data() + e_u * H,
                                      cache.dn_so.as<int8_t>() + i * H, dn_so_b);
                }
                if (dn_si_b > 0) {
                    stage_and_copy_fb(moe.cpu_dn_si.data() + e_u * I,
                                      cache.dn_si.as<int8_t>() + i * I, dn_si_b);
                }
            }
        }
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            d_slot_ids_.data(), h_slots,
            static_cast<size_t>(top_k) * sizeof(int64_t), cudaMemcpyHostToDevice, cpy_s));
        ENG_CHECK_CUDA(cudaEventRecord(ev_h2d_done_, cpy_s));
        ENG_CHECK_CUDA(cudaStreamWaitEvent(compute_stream, ev_h2d_done_, 0));
        return;
    }

    // Pass 1: Pin hits so misses never evict an expert needed in this step
    for (int e : lru_needed_) {
        int slot = cache.exp_to_slot[static_cast<size_t>(e)];
        if (slot >= 0) {
            cache.pinned_slot[static_cast<size_t>(slot)] = 1;
            cache.slot_tick[static_cast<size_t>(slot)] = ++cache.clock;
            ++lru_hits_;
        } else {
            lru_miss_list_.push_back(e);
        }
    }

    // Pass 2: Evict LRU unpinned victims & stage H2D on dedicated copy_stream_ (overlapping Shared Expert!)
    size_t stage_off = 0;
    auto stage_and_copy = [&](const void* src_cpu, void* dst_gpu, size_t nbytes) {
        if (nbytes == 0) return;
        const uint8_t* sp = static_cast<const uint8_t*>(src_cpu);
        uint8_t* dp = static_cast<uint8_t*>(dst_gpu);
        size_t left = nbytes;
        while (left > 0) {
            if (stage_off >= stage_cap) {
                ENG_CHECK_CUDA(cudaStreamSynchronize(cpy_s));
                stage_off = 0;
            }
            const size_t chunk = std::min(left, stage_cap - stage_off);
            std::memcpy(stage_base + stage_off, sp, chunk);
            ENG_CHECK_CUDA(cudaMemcpyAsync(dp, stage_base + stage_off, chunk, cudaMemcpyHostToDevice, cpy_s));
            stage_off += chunk;
            sp += chunk;
            dp += chunk;
            left -= chunk;
            lru_bytes_h2d_ += chunk;
        }
    };

    for (int e : lru_miss_list_) {
        int victim = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int s = 0; s < cache.num_slots; ++s) {
            if (cache.pinned_slot[static_cast<size_t>(s)]) continue;
            if (cache.slot_to_exp[static_cast<size_t>(s)] < 0) {
                victim = s;
                break;
            }
            if (cache.slot_tick[static_cast<size_t>(s)] < best_tick) {
                best_tick = cache.slot_tick[static_cast<size_t>(s)];
                victim = s;
            }
        }
        if (victim < 0) {
            throw std::runtime_error("MoE LRU invariant violated: no unpinned victim slot");
        }
        int old_e = cache.slot_to_exp[static_cast<size_t>(victim)];
        if (old_e >= 0) cache.exp_to_slot[static_cast<size_t>(old_e)] = -1;
        cache.slot_to_exp[static_cast<size_t>(victim)] = e;
        cache.exp_to_slot[static_cast<size_t>(e)] = victim;
        cache.pinned_slot[static_cast<size_t>(victim)] = 1;
        cache.slot_tick[static_cast<size_t>(victim)] = ++cache.clock;
        ++lru_misses_;

        if (exp_total_b <= stage_cap && stage_off > stage_cap - exp_total_b && stage_off > 0) {
            ENG_CHECK_CUDA(cudaStreamSynchronize(cpy_s));
            stage_off = 0;
        }

        const size_t e_u = static_cast<size_t>(e);
        const size_t v_u = static_cast<size_t>(victim);
        stage_and_copy(moe.cpu_gu_streams.data() + e_u * moe.gu_words_per_exp,
                       cache.gu_streams.as<uint32_t>() + v_u * moe.gu_words_per_exp, gu_st_b);
        stage_and_copy(moe.cpu_gu_sru.data() + e_u * (2 * I),
                       cache.gu_sru.as<float>() + v_u * (2 * I), gu_sru_b);
        if (gu_so_b > 0) {
            stage_and_copy(moe.cpu_gu_so.data() + e_u * (2 * I),
                           cache.gu_so.as<int8_t>() + v_u * (2 * I), gu_so_b);
        }
        stage_and_copy(moe.cpu_dn_streams.data() + e_u * moe.dn_words_per_exp,
                       cache.dn_streams.as<uint32_t>() + v_u * moe.dn_words_per_exp, dn_st_b);
        stage_and_copy(moe.cpu_dn_sru.data() + e_u * H,
                       cache.dn_sru.as<float>() + v_u * H, dn_sru_b);
        if (dn_so_b > 0) {
            stage_and_copy(moe.cpu_dn_so.data() + e_u * H,
                           cache.dn_so.as<int8_t>() + v_u * H, dn_so_b);
        }
        if (dn_si_b > 0) {
            stage_and_copy(moe.cpu_dn_si.data() + e_u * I,
                           cache.dn_si.as<int8_t>() + v_u * I, dn_si_b);
        }
    }

    for (int e : lru_needed_) {
        cache.pinned_slot[static_cast<size_t>(cache.exp_to_slot[static_cast<size_t>(e)])] = 0;
    }

    for (int k = 0; k < top_k; ++k) {
        int e = static_cast<int>(h_topk[k]);
        h_slots[k] = static_cast<int64_t>(cache.exp_to_slot[static_cast<size_t>(e)]);
    }
    ENG_CHECK_CUDA(cudaMemcpyAsync(
        d_slot_ids_.data(), h_slots,
        static_cast<size_t>(top_k) * sizeof(int64_t), cudaMemcpyHostToDevice, cpy_s));
    ENG_CHECK_CUDA(cudaEventRecord(ev_h2d_done_, cpy_s));
    ENG_CHECK_CUDA(cudaStreamWaitEvent(compute_stream, ev_h2d_done_, 0));
}

void Drama3Engine::enqueue_moe_post_offload_m1(
    const BackboneLayerWeights& layer,
    void* d_out,
    cudaStream_t stream
) {
    const auto& moe = layer.moe;
    const auto& cache = model_->plan.moe_shared_pool
                            ? moe_lru_[static_cast<size_t>(layer.layer_idx & 1)]
                            : moe_lru_[layer.layer_idx];
    const int H = moe.hidden;
    const int I = moe.inter;
    const int top_k = moe.top_k;
    const int P = top_k;
    const int8_t* dn_si_ptr = moe.dn_per_expert_in ? cache.dn_si.as<int8_t>() : moe.dn_si.as<int8_t>();

    int sk_gu = choose_split_k_moe(P, 2 * I, H);
    size_t need_gu = fitq2_splitk_scratch_bytes(P, 2 * I, H, sk_gu);
    ENG_CHECK_CUDA(fitq2_moe_gemv(
        moe.gu_code_id,
        d_moe_x_aq_.as<uint32_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
        d_slot_ids_.as<int64_t>(),
        cache.gu_streams.as<uint32_t>(), cache.gu_sru.as<float>(),
        moe.gu_rot_out > 1 ? cache.gu_so.as<int8_t>() : nullptr,
        d_moe_gu_out_.data(), P, 2 * I, H, top_k, sk_gu, moe.gu_rot_out, dtype_,
        need_gu ? lin_scratch_.splitk.as<float>() : nullptr, need_gu, stream));

    ENG_CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
        d_moe_gu_out_.data(), dn_si_ptr,
        moe.dn_per_expert_in ? d_slot_ids_.as<int64_t>() : nullptr,
        d_moe_mid_aq_.as<int8_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
        P, I, dtype_, moe.dn_per_expert_in ? 1 : 0, stream));

    int sk_dn = choose_split_k_moe(P, H, I);
    size_t need_dn = fitq2_splitk_scratch_bytes(P, H, I, sk_dn);
    ENG_CHECK_CUDA(fitq2_moe_gemv(
        moe.dn_code_id,
        d_moe_mid_aq_.as<uint32_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
        d_slot_ids_.as<int64_t>(),
        cache.dn_streams.as<uint32_t>(), cache.dn_sru.as<float>(),
        moe.dn_rot_out > 1 ? cache.dn_so.as<int8_t>() : nullptr,
        d_moe_dn_out_.data(), P, H, I, 1, sk_dn, moe.dn_rot_out, dtype_,
        need_dn ? lin_scratch_.splitk.as<float>() : nullptr, need_dn, stream));

    ENG_CHECK_CUDA(fitq2_moe_weighted_sum_add(
        d_moe_dn_out_.data(), d_topk_w_.data(), d_sh_out_.data(),
        d_out, 1, top_k, H, dtype_, dtype_, dtype_, stream));
}

void Drama3Engine::run_moe_block(
    const BackboneLayerWeights& layer,
    const void* d_h,
    void* d_out,
    int M,
    bool have_moe_x_a8,
    cudaStream_t stream
) {
    const auto& moe = layer.moe;
    const int H = moe.hidden;
    const int E = moe.num_experts;
    const int I = moe.inter;
    const int top_k = moe.top_k;
    const int P = M * top_k;

    if (moe.gu_per_expert_in) {
        throw std::runtime_error("Per-expert gate_up signs_in is not yet supported in run_moe_block");
    }

    // Offloaded M=1 path: overlap Shared Expert on `stream` with CPU LRU + async H2D on `copy_stream_`!
    if (!moe.resident && M == 1) {
        enqueue_moe_pre_offload_m1(layer, d_h, have_moe_x_a8, stream);
        ENG_CHECK_CUDA(cudaEventRecord(ev_topk_ready_, stream));
        run_moe_shared_expert(layer, d_h, 1, true, lin_scratch_, stream);
        ENG_CHECK_CUDA(cudaEventSynchronize(ev_topk_ready_));
        host_prepare_moe_offload_m1(layer, stream);
        enqueue_moe_post_offload_m1(layer, d_out, stream);
        return;
    }

    // 1. Router
    ENG_CHECK_CUDA(ops_dense_linear(d_h, moe.gate_w.data(), nullptr, d_router_logits_.data(), M, E, H, dtype_, dtype_, stream));
    ENG_CHECK_CUDA(ops_moe_router_topk(d_router_logits_.data(), d_topk_w_.data(), d_topk_ids_.as<int64_t>(), M, E, top_k, dtype_, stream));

    // For offloaded prefill (M > 1), start topk_ids D2H immediately before Shared Expert!
    if (!moe.resident) {
        ENG_CHECK_CUDA(cudaMemcpyAsync(
            h_topk_pinned_.data(), d_topk_ids_.data(),
            static_cast<size_t>(P) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    }

    // 2. Shared A8 input quantization for gate_up (reused by shared_expert when sh_reuses_moe_a8!)
    bool have_shared_a8 = true;
    if (!have_moe_x_a8) {
        ENG_CHECK_CUDA(fitq2_rot_a8_block128(
            d_h, moe.gu_si->as<int8_t>(), nullptr,
            d_moe_x_aq_.as<int8_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
            M, H, dtype_, 0, stream));
    }

    if (!moe.resident) {
        ENG_CHECK_CUDA(cudaEventRecord(ev_topk_ready_, stream));
        run_moe_shared_expert(layer, d_h, M, have_shared_a8, lin_scratch_, stream);
        run_moe_offloaded(layer, d_out, M, stream);
        return;
    }

    // 3-4. Resident MoE: overlap Shared Expert on `aux_stream_` with Routed MoE on `stream` for M==1 (CUDA-Graph safe!)
    // On AMD HIP Graphs, single-stream execution avoids 70 cross-stream event sync barriers (+42–47% decode speedup).
#if defined(SAY_A_USE_HIP)
    const bool parallel_sh = false;
#else
    const bool parallel_sh =
        (M == 1) &&
        (sh_lin_scratch_.a_q.data() != nullptr) &&
        !moe.sh_dn.offloaded && !moe.sh_gu.offloaded && !moe.sh_g.offloaded && !moe.sh_u.offloaded &&
        (moe.sh_dn.kind != LinearKind::None) &&
        (moe.sh_dn.rot_in == 128 || moe.sh_dn.kind == LinearKind::Exact || moe.sh_dn.kind == LinearKind::Int8RowSym) &&
        (moe.fused_sh_gu
            ? (moe.sh_gu.rot_in == 128 || moe.sh_gu.kind == LinearKind::Exact || moe.sh_gu.kind == LinearKind::Int8RowSym)
            : ((moe.sh_g.rot_in == 128 || moe.sh_g.kind == LinearKind::Exact || moe.sh_g.kind == LinearKind::Int8RowSym) &&
               (moe.sh_u.rot_in == 128 || moe.sh_u.kind == LinearKind::Exact || moe.sh_u.kind == LinearKind::Int8RowSym)));
#endif

    if (parallel_sh) {
        ENG_CHECK_CUDA(cudaEventRecord(ev_fork_, stream));
        ENG_CHECK_CUDA(cudaStreamWaitEvent(aux_stream_.get(), ev_fork_, 0));
        run_moe_shared_expert(layer, d_h, 1, have_shared_a8, sh_lin_scratch_, aux_stream_.get());
    } else {
        run_moe_shared_expert(layer, d_h, M, have_shared_a8, lin_scratch_, stream);
    }

    if (M == 1) {
        int sk_gu = choose_split_k_moe(P, 2 * I, H);
        size_t need_gu = fitq2_splitk_scratch_bytes(P, 2 * I, H, sk_gu);
        ENG_CHECK_CUDA(fitq2_moe_gemv(
            moe.gu_code_id,
            d_moe_x_aq_.as<uint32_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
            d_topk_ids_.as<int64_t>(),
            moe.gu_streams.as<uint32_t>(), moe.gu_sru.as<float>(),
            moe.gu_rot_out > 1 ? moe.gu_so.as<int8_t>() : nullptr,
            d_moe_gu_out_.data(), P, 2 * I, H, top_k, sk_gu, moe.gu_rot_out, dtype_,
            need_gu ? lin_scratch_.splitk.as<float>() : nullptr, need_gu, stream));

        ENG_CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
            d_moe_gu_out_.data(), moe.dn_si.as<int8_t>(),
            moe.dn_per_expert_in ? d_topk_ids_.as<int64_t>() : nullptr,
            d_moe_mid_aq_.as<int8_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
            P, I, dtype_, moe.dn_per_expert_in ? 1 : 0, stream));

        int sk_dn = choose_split_k_moe(P, H, I);
        size_t need_dn = fitq2_splitk_scratch_bytes(P, H, I, sk_dn);
        ENG_CHECK_CUDA(fitq2_moe_gemv(
            moe.dn_code_id,
            d_moe_mid_aq_.as<uint32_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
            d_topk_ids_.as<int64_t>(),
            moe.dn_streams.as<uint32_t>(), moe.dn_sru.as<float>(),
            moe.dn_rot_out > 1 ? moe.dn_so.as<int8_t>() : nullptr,
            d_moe_dn_out_.data(), P, H, I, 1, sk_dn, moe.dn_rot_out, dtype_,
            need_dn ? lin_scratch_.splitk.as<float>() : nullptr, need_dn, stream));
    } else {
        ENG_CHECK_CUDA(fitq2_moe_sort_tiles(
            d_topk_ids_.as<int64_t>(),
            d_sort_tok_.as<int32_t>(), d_sort_pair_.as<int32_t>(), d_sort_eid_.as<int64_t>(),
            d_tile_eid_.as<int32_t>(), d_tile_start_.as<int32_t>(), d_tile_len_.as<int32_t>(),
            d_num_tiles_.as<int32_t>(), P, E, top_k, stream));
        int grid_y = std::min(256, E + P);
        ENG_CHECK_CUDA(fitq2_moe_grouped_gemv(
            moe.gu_code_id,
            d_moe_x_aq_.as<uint32_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
            d_sort_tok_.as<int32_t>(), d_tile_eid_.as<int32_t>(), d_tile_start_.as<int32_t>(),
            d_tile_len_.as<int32_t>(), d_num_tiles_.as<int32_t>(),
            moe.gu_streams.as<uint32_t>(), moe.gu_sru.as<float>(),
            moe.gu_rot_out > 1 ? moe.gu_so.as<int8_t>() : nullptr,
            d_moe_gu_out_.data(), 2 * I, H, moe.gu_rot_out, dtype_, 1, grid_y, stream));

        ENG_CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
            d_moe_gu_out_.data(), moe.dn_si.as<int8_t>(),
            moe.dn_per_expert_in ? d_sort_eid_.as<int64_t>() : nullptr,
            d_moe_mid_aq_.as<int8_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
            P, I, dtype_, moe.dn_per_expert_in ? 1 : 0, stream));

        ENG_CHECK_CUDA(fitq2_moe_grouped_gemv(
            moe.dn_code_id,
            d_moe_mid_aq_.as<uint32_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
            d_sort_pair_.as<int32_t>(), d_tile_eid_.as<int32_t>(), d_tile_start_.as<int32_t>(),
            d_tile_len_.as<int32_t>(), d_num_tiles_.as<int32_t>(),
            moe.dn_streams.as<uint32_t>(), moe.dn_sru.as<float>(),
            moe.dn_rot_out > 1 ? moe.dn_so.as<int8_t>() : nullptr,
            d_moe_dn_out_.data(), H, I, moe.dn_rot_out, dtype_, 0, grid_y, stream));
    }

    if (parallel_sh) {
        ENG_CHECK_CUDA(cudaEventRecord(ev_join_, aux_stream_.get()));
        ENG_CHECK_CUDA(cudaStreamWaitEvent(stream, ev_join_, 0));
    }

    ENG_CHECK_CUDA(fitq2_moe_weighted_sum_add(
        d_moe_dn_out_.data(), d_topk_w_.data(), d_sh_out_.data(),
        d_out, M, top_k, H, dtype_, dtype_, dtype_, stream));
}

void Drama3Engine::run_moe_offloaded(
    const BackboneLayerWeights& layer,
    void* d_out,
    int M,
    cudaStream_t stream
) {
    // Expert-Wave Prefill (M > 1): groups all P = M * top_k pairs by expert so every unique
    // missing expert in the chunk is uploaded AT MOST ONCE over PCIe (zero intra-chunk thrashing!),
    // while already-cached experts run in Wave 0 with 0 H2D misses and hottest misses stay warm last.
    const auto& moe = layer.moe;
    const bool shared_pool = model_->plan.moe_shared_pool;
    auto& cache = shared_pool ? moe_lru_[static_cast<size_t>(layer.layer_idx & 1)] : moe_lru_[layer.layer_idx];
    const int H = moe.hidden;
    const int I = moe.inter;
    const int E = moe.num_experts;
    const int top_k = moe.top_k;
    const int P = M * top_k;
    cudaStream_t cpy_s = copy_stream_.get();

    // Wait ONLY for topk_ids D2H (Shared Expert runs concurrently on `stream`!)
    ENG_CHECK_CUDA(cudaEventSynchronize(ev_topk_ready_));
    if (shared_pool) {
        ENG_CHECK_CUDA(cudaStreamSynchronize(stream));
        std::fill(cache.exp_to_slot.begin(), cache.exp_to_slot.end(), -1);
        std::fill(cache.slot_to_exp.begin(), cache.slot_to_exp.end(), -1);
        std::fill(cache.pinned_slot.begin(), cache.pinned_slot.end(), 0);
    }

    const int64_t* h_topk = h_topk_pinned_.as<int64_t>();
    uint8_t* stage_base = h_moe_stage_.data() ? h_moe_stage_.as<uint8_t>() : h_moe_stage_fallback_.data();
    const size_t stage_cap = h_moe_stage_.data() ? h_moe_stage_.size() : h_moe_stage_fallback_.size();

    const size_t gu_st_b = moe.gu_words_per_exp * sizeof(uint32_t);
    const size_t gu_sru_b = static_cast<size_t>(2 * I) * sizeof(float);
    const size_t gu_so_b = (moe.gu_rot_out > 1) ? static_cast<size_t>(2 * I) : 0u;
    const size_t dn_st_b = moe.dn_words_per_exp * sizeof(uint32_t);
    const size_t dn_sru_b = static_cast<size_t>(H) * sizeof(float);
    const size_t dn_so_b = (moe.dn_rot_out > 1) ? static_cast<size_t>(H) : 0u;
    const size_t dn_si_b = moe.dn_per_expert_in ? static_cast<size_t>(I) : 0u;
    const size_t exp_total_b = gu_st_b + gu_sru_b + gu_so_b + dn_st_b + dn_sru_b + dn_so_b + dn_si_b;

    // Build per-expert pair linked lists in O(P) with zero heap allocations
    wave_hits_.clear();
    wave_miss_list_.clear();
    for (int p = P - 1; p >= 0; --p) {
        int e = static_cast<int>(h_topk[p]);
        wave_next_[static_cast<size_t>(p)] = wave_head_[static_cast<size_t>(e)];
        wave_head_[static_cast<size_t>(e)] = p;
        ++wave_counts_[static_cast<size_t>(e)];
    }
    for (int e = 0; e < E; ++e) {
        if (wave_counts_[static_cast<size_t>(e)] == 0) continue;
        if (cache.exp_to_slot[static_cast<size_t>(e)] >= 0) {
            wave_hits_.push_back(e);
        } else {
            wave_miss_list_.push_back(e);
        }
    }
    // Sort misses by ascending frequency so the hottest experts land in the final wave and stay warm in LRU!
    if (wave_miss_list_.size() > 1) {
        std::sort(wave_miss_list_.begin(), wave_miss_list_.end(), [&](int a, int b) {
            return wave_counts_[static_cast<size_t>(a)] < wave_counts_[static_cast<size_t>(b)];
        });
    }

    // Slice pre-allocated pinned wave metadata buffer
    auto align16 = [](size_t v) noexcept -> size_t { return (v + 15u) & ~size_t{15u}; };
    const int P_max = prefill_chunk_ * top_k;
    const int max_tiles = E + P_max;
    uint8_t* mb = h_wave_meta_.as<uint8_t>();
    size_t off_m = 0;
    auto* h_sort_tok = reinterpret_cast<int32_t*>(mb + off_m);   off_m += align16(static_cast<size_t>(P_max) * sizeof(int32_t));
    auto* h_sort_pair = reinterpret_cast<int32_t*>(mb + off_m);  off_m += align16(static_cast<size_t>(P_max) * sizeof(int32_t));
    auto* h_sort_eid = reinterpret_cast<int64_t*>(mb + off_m);   off_m += align16(static_cast<size_t>(P_max) * sizeof(int64_t));
    auto* h_tile_eid = reinterpret_cast<int32_t*>(mb + off_m);   off_m += align16(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    auto* h_tile_start = reinterpret_cast<int32_t*>(mb + off_m); off_m += align16(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    auto* h_tile_len = reinterpret_cast<int32_t*>(mb + off_m);   off_m += align16(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    auto* h_num_tiles = reinterpret_cast<int32_t*>(mb + off_m);

    const int8_t* dn_si_ptr = moe.dn_per_expert_in ? cache.dn_si.as<int8_t>() : moe.dn_si.as<int8_t>();

    auto dispatch_wave = [&](const int* exps, int n_exps) {
        int pos = 0;
        int nt = 0;
        for (int i = 0; i < n_exps; ++i) {
            const int e = exps[i];
            const int slot = cache.exp_to_slot[static_cast<size_t>(e)];
            const int start_p = pos;
            for (int p = wave_head_[static_cast<size_t>(e)]; p >= 0; p = wave_next_[static_cast<size_t>(p)]) {
                h_sort_tok[pos] = p / top_k;
                h_sort_pair[pos] = p;
                h_sort_eid[pos] = static_cast<int64_t>(slot);
                ++pos;
            }
            const int cnt = pos - start_p;
            for (int k = 0; k < cnt; k += 4) {
                h_tile_eid[nt] = slot;
                h_tile_start[nt] = start_p + k;
                h_tile_len[nt] = std::min(4, cnt - k);
                ++nt;
            }
        }
        const int P_wave = pos;
        *h_num_tiles = nt;
        if (P_wave == 0 || nt == 0) return;

        ENG_CHECK_CUDA(cudaMemcpyAsync(d_sort_tok_.data(), h_sort_tok, static_cast<size_t>(P_wave) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_sort_pair_.data(), h_sort_pair, static_cast<size_t>(P_wave) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_sort_eid_.data(), h_sort_eid, static_cast<size_t>(P_wave) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_tile_eid_.data(), h_tile_eid, static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_tile_start_.data(), h_tile_start, static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_tile_len_.data(), h_tile_len, static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CHECK_CUDA(cudaMemcpyAsync(d_num_tiles_.data(), h_num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        const int grid_y = std::min(256, nt);
        ENG_CHECK_CUDA(fitq2_moe_grouped_gemv(
            moe.gu_code_id,
            d_moe_x_aq_.as<uint32_t>(), d_moe_x_sc_.as<float>(), d_moe_x_sum_.as<int32_t>(),
            d_sort_tok_.as<int32_t>(), d_tile_eid_.as<int32_t>(), d_tile_start_.as<int32_t>(),
            d_tile_len_.as<int32_t>(), d_num_tiles_.as<int32_t>(),
            cache.gu_streams.as<uint32_t>(), cache.gu_sru.as<float>(),
            moe.gu_rot_out > 1 ? cache.gu_so.as<int8_t>() : nullptr,
            d_moe_gu_out_.data(), 2 * I, H, moe.gu_rot_out, dtype_, 1, grid_y, stream));

        ENG_CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
            d_moe_gu_out_.data(), dn_si_ptr,
            moe.dn_per_expert_in ? d_sort_eid_.as<int64_t>() : nullptr,
            d_moe_mid_aq_.as<int8_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
            P_wave, I, dtype_, moe.dn_per_expert_in ? 1 : 0, stream));

        ENG_CHECK_CUDA(fitq2_moe_grouped_gemv(
            moe.dn_code_id,
            d_moe_mid_aq_.as<uint32_t>(), d_moe_mid_sc_.as<float>(), d_moe_mid_sum_.as<int32_t>(),
            d_sort_pair_.as<int32_t>(), d_tile_eid_.as<int32_t>(), d_tile_start_.as<int32_t>(),
            d_tile_len_.as<int32_t>(), d_num_tiles_.as<int32_t>(),
            cache.dn_streams.as<uint32_t>(), cache.dn_sru.as<float>(),
            moe.dn_rot_out > 1 ? cache.dn_so.as<int8_t>() : nullptr,
            d_moe_dn_out_.data(), H, I, moe.dn_rot_out, dtype_, 0, grid_y, stream));
    };

    bool any_wave_dispatched = false;

    // Wave 0: Already-resident cached experts (0 H2D misses, runs directly behind Shared Expert!)
    if (!wave_hits_.empty()) {
        for (int e : wave_hits_) {
            int slot = cache.exp_to_slot[static_cast<size_t>(e)];
            cache.slot_tick[static_cast<size_t>(slot)] = ++cache.clock;
            ++lru_hits_;
        }
        dispatch_wave(wave_hits_.data(), static_cast<int>(wave_hits_.size()));
        any_wave_dispatched = true;
    }

    // Waves 1..W: Missing experts in chunks of up to `cache.num_slots`, each uploaded AT MOST ONCE!
    size_t stage_off = 0;
    auto stage_and_copy = [&](const void* src_cpu, void* dst_gpu, size_t nbytes) {
        if (nbytes == 0) return;
        const uint8_t* sp = static_cast<const uint8_t*>(src_cpu);
        uint8_t* dp = static_cast<uint8_t*>(dst_gpu);
        size_t left = nbytes;
        while (left > 0) {
            if (stage_off >= stage_cap) {
                ENG_CHECK_CUDA(cudaStreamSynchronize(cpy_s));
                stage_off = 0;
            }
            const size_t chunk = std::min(left, stage_cap - stage_off);
            std::memcpy(stage_base + stage_off, sp, chunk);
            ENG_CHECK_CUDA(cudaMemcpyAsync(dp, stage_base + stage_off, chunk, cudaMemcpyHostToDevice, cpy_s));
            stage_off += chunk;
            sp += chunk;
            dp += chunk;
            left -= chunk;
            lru_bytes_h2d_ += chunk;
        }
    };

    const int n_miss = static_cast<int>(wave_miss_list_.size());
    for (int w0 = 0; w0 < n_miss; w0 += cache.num_slots) {
        const int w_cnt = std::min(cache.num_slots, n_miss - w0);
        if (any_wave_dispatched) {
            // Ensure previous wave finished reading GPU LRU slots & h_wave_meta_ before reusing them!
            ENG_CHECK_CUDA(cudaStreamSynchronize(stream));
            stage_off = 0;
        }
        for (int i = 0; i < w_cnt; ++i) {
            const int e = wave_miss_list_[static_cast<size_t>(w0 + i)];
            int victim = -1;
            uint64_t best_tick = UINT64_MAX;
            for (int s = 0; s < cache.num_slots; ++s) {
                if (cache.pinned_slot[static_cast<size_t>(s)]) continue;
                if (cache.slot_to_exp[static_cast<size_t>(s)] < 0) {
                    victim = s;
                    break;
                }
                if (cache.slot_tick[static_cast<size_t>(s)] < best_tick) {
                    best_tick = cache.slot_tick[static_cast<size_t>(s)];
                    victim = s;
                }
            }
            if (victim < 0) {
                throw std::runtime_error("MoE LRU invariant violated during Expert-Wave Prefill");
            }
            int old_e = cache.slot_to_exp[static_cast<size_t>(victim)];
            if (old_e >= 0) cache.exp_to_slot[static_cast<size_t>(old_e)] = -1;
            cache.slot_to_exp[static_cast<size_t>(victim)] = e;
            cache.exp_to_slot[static_cast<size_t>(e)] = victim;
            cache.pinned_slot[static_cast<size_t>(victim)] = 1;
            cache.slot_tick[static_cast<size_t>(victim)] = ++cache.clock;
            ++lru_misses_;

            if (exp_total_b <= stage_cap && stage_off > stage_cap - exp_total_b && stage_off > 0) {
                ENG_CHECK_CUDA(cudaStreamSynchronize(cpy_s));
                stage_off = 0;
            }
            const size_t e_u = static_cast<size_t>(e);
            const size_t v_u = static_cast<size_t>(victim);
            stage_and_copy(moe.cpu_gu_streams.data() + e_u * moe.gu_words_per_exp,
                           cache.gu_streams.as<uint32_t>() + v_u * moe.gu_words_per_exp, gu_st_b);
            stage_and_copy(moe.cpu_gu_sru.data() + e_u * (2 * I),
                           cache.gu_sru.as<float>() + v_u * (2 * I), gu_sru_b);
            if (gu_so_b > 0) {
                stage_and_copy(moe.cpu_gu_so.data() + e_u * (2 * I),
                               cache.gu_so.as<int8_t>() + v_u * (2 * I), gu_so_b);
            }
            stage_and_copy(moe.cpu_dn_streams.data() + e_u * moe.dn_words_per_exp,
                           cache.dn_streams.as<uint32_t>() + v_u * moe.dn_words_per_exp, dn_st_b);
            stage_and_copy(moe.cpu_dn_sru.data() + e_u * H,
                           cache.dn_sru.as<float>() + v_u * H, dn_sru_b);
            if (dn_so_b > 0) {
                stage_and_copy(moe.cpu_dn_so.data() + e_u * H,
                               cache.dn_so.as<int8_t>() + v_u * H, dn_so_b);
            }
            if (dn_si_b > 0) {
                stage_and_copy(moe.cpu_dn_si.data() + e_u * I,
                               cache.dn_si.as<int8_t>() + v_u * I, dn_si_b);
            }
        }
        for (int i = 0; i < w_cnt; ++i) {
            const int e = wave_miss_list_[static_cast<size_t>(w0 + i)];
            cache.pinned_slot[static_cast<size_t>(cache.exp_to_slot[static_cast<size_t>(e)])] = 0;
        }
        ENG_CHECK_CUDA(cudaEventRecord(ev_h2d_done_, cpy_s));
        ENG_CHECK_CUDA(cudaStreamWaitEvent(stream, ev_h2d_done_, 0));

        dispatch_wave(wave_miss_list_.data() + w0, w_cnt);
        any_wave_dispatched = true;
    }

    // Reset per-expert linked list heads & counts cleanly in O(touched experts)
    for (int e : wave_hits_) {
        wave_head_[static_cast<size_t>(e)] = -1;
        wave_counts_[static_cast<size_t>(e)] = 0;
    }
    for (int e : wave_miss_list_) {
        wave_head_[static_cast<size_t>(e)] = -1;
        wave_counts_[static_cast<size_t>(e)] = 0;
    }

    // Final reduction across all P pairs scattered into d_moe_dn_out_ + Shared Expert output
    ENG_CHECK_CUDA(fitq2_moe_weighted_sum_add(
        d_moe_dn_out_.data(), d_topk_w_.data(), d_sh_out_.data(),
        d_out, M, top_k, H, dtype_, dtype_, dtype_, stream));
    // Ensure h_wave_meta_ and h_moe_stage_ finish DMA before next layer reuses them
    ENG_CHECK_CUDA(cudaStreamSynchronize(stream));
}


} // namespace say_a::fitq2
