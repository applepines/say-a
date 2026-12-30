// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "ops_layer_common.cuh"

namespace say_a::fitq2 {
using namespace ops_detail;
namespace {

// ===========================================================================
// 8. MoE Router Softmax + Top-K Renormalized
// ===========================================================================
template <typename T>
__global__ void moe_router_topk_kernel(
    const T* __restrict__ logits,
    T* __restrict__ topk_w,
    int64_t* __restrict__ topk_ids,
    int M, int E, int top_k
) {
    constexpr int NWARPS = 8;
    __shared__ float s_probs[1024];
    __shared__ float s_red[NWARPS];
    __shared__ int s_idx[NWARPS];
    __shared__ float s_top_val[64];
    __shared__ int s_top_id[64];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const T* row = logits + static_cast<size_t>(m) * E;

    float local_max = -3.402823466e+38f;
    for (int e = tid; e < E; e += blockDim.x) {
        float v = load_f32(&row[e]);
        s_probs[e] = v;
        local_max = fmaxf(local_max, v);
    }
    float max_v = block_max<NWARPS>(local_max, s_red);

    float local_sum = 0.0f;
    for (int e = tid; e < E; e += blockDim.x) {
        float ex = expf(s_probs[e] - max_v);
        s_probs[e] = ex;
        local_sum += ex;
    }
    float inv_sum = 1.0f / fmaxf(block_sum<NWARPS>(local_sum, s_red), 1.0e-30f);
    for (int e = tid; e < E; e += blockDim.x) {
        s_probs[e] *= inv_sum;
    }
    __syncthreads();

    // Exact top_k extraction (tie-break: smallest expert index)
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1.0f;
        int best_i = E;
        for (int e = tid; e < E; e += blockDim.x) {
            float v = s_probs[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Warp-level argmax
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = gpu_shfl_xor_32(best_v, off);
            int oi = gpu_shfl_xor_32(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float g_v = -1.0f;
            int g_i = 0;
            for (int w = 0; w < NWARPS; ++w) {
                if (s_red[w] > g_v || (s_red[w] == g_v && s_idx[w] < g_i)) {
                    g_v = s_red[w];
                    g_i = s_idx[w];
                }
            }
            s_top_val[k] = g_v;
            s_top_id[k] = g_i;
            s_probs[g_i] = -2.0f; // mask out
        }
        __syncthreads();
    }

    if (tid < top_k) {
        float sum_top = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_top += s_top_val[k];
        float w_norm = s_top_val[tid] / fmaxf(sum_top, 1.0e-30f);
        store_f32(&topk_w[static_cast<size_t>(m) * top_k + tid], w_norm);
        topk_ids[static_cast<size_t>(m) * top_k + tid] = static_cast<int64_t>(s_top_id[tid]);
    }
}

// ===========================================================================
// 9. Embeddings & Audio Tower Helpers
// ===========================================================================
template <typename OutT>
__global__ void embed_int8row_lookup_kernel(
    const int64_t* __restrict__ ids,
    const uint8_t* __restrict__ u8_tbl,
    const uint16_t* __restrict__ sc_f16,
    OutT* __restrict__ out,
    int M, int V, int D
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * D;
    if (idx >= total) return;
    int m = static_cast<int>(idx / D);
    int d = static_cast<int>(idx - static_cast<size_t>(m) * D);
    int64_t row = ids[m];
    if (row < 0) row = 0;
    if (row >= V) row = V - 1;
    __half sc_h;
    *reinterpret_cast<uint16_t*>(&sc_h) = sc_f16[row];
    float sc = __half2float(sc_h);
    float val = (static_cast<float>(u8_tbl[static_cast<size_t>(row) * D + d]) - 128.0f) * sc;
    store_f32(&out[idx], val);
}

template <typename T>
__global__ void embed_lookup_kernel(
    const int64_t* __restrict__ ids,
    const T* __restrict__ tbl,
    T* __restrict__ out,
    int M, int V, int D
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * D;
    if (idx >= total) return;
    int m = static_cast<int>(idx / D);
    int d = static_cast<int>(idx - static_cast<size_t>(m) * D);
    int64_t row = ids[m];
    if (row < 0) row = 0;
    if (row >= V) row = V - 1;
    out[idx] = tbl[static_cast<size_t>(row) * D + d];
}

template <typename T>
__global__ void tower_embed_backbone_kernel(
    const int64_t* __restrict__ frames,
    const T* text_emb,
    const T* __restrict__ cb_tbl,
    T* out,
    int M, int D, int frame_cols, int cb_vocab, int k_bb,
    int64_t sem_start, int64_t sem_end
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * D;
    if (idx >= total) return;
    int m = static_cast<int>(idx / D);
    int d = static_cast<int>(idx - static_cast<size_t>(m) * D);

    const int64_t* fr = frames + static_cast<size_t>(m) * frame_cols;
    int64_t tok = fr[0];
    T te = text_emb[idx];
    if (k_bb <= 0 || tok < sem_start || tok > sem_end) {
        out[idx] = te;
        return;
    }

    float sum = 0.0f;
    for (int cb = 1; cb < 1 + k_bb; ++cb) {
        int64_t code = fr[1 + cb];
        if (code < 0) code = 0;
        if (code >= cb_vocab) code = cb_vocab - 1;
        size_t row = static_cast<size_t>(cb) * cb_vocab + static_cast<size_t>(code);
        sum += load_f32(&cb_tbl[row * D + d]);
    }
    float cb_rounded = round_to_dtype_f32<T>(sum);
    float scale = rsqrtf(static_cast<float>(1 + k_bb));
    store_f32(&out[idx], (load_f32(&te) + cb_rounded) * scale);
}

template <typename T>
__global__ void tower_unseen_embed_kernel(
    const int64_t* __restrict__ prev_frames,
    const T* __restrict__ cb_tbl,
    T* __restrict__ out,
    int M, int D, int frame_cols, int num_codebooks, int cb_vocab, int k_bb,
    int64_t sem_start, int64_t sem_end
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * D;
    if (idx >= total) return;
    int m = static_cast<int>(idx / D);
    int d = static_cast<int>(idx - static_cast<size_t>(m) * D);

    const int64_t* fr = prev_frames + static_cast<size_t>(m) * frame_cols;
    int64_t tok = fr[0];
    if (tok < sem_start || tok > sem_end) {
        store_f32(&out[idx], 0.0f);
        return;
    }
    float sum = 0.0f;
    for (int cb = 1 + k_bb; cb < num_codebooks; ++cb) {
        int64_t code = fr[1 + cb];
        if (code < 0) code = 0;
        if (code >= cb_vocab) code = cb_vocab - 1;
        size_t row = static_cast<size_t>(cb) * cb_vocab + static_cast<size_t>(code);
        sum += load_f32(&cb_tbl[row * D + d]);
    }
    store_f32(&out[idx], sum);
}

template <typename T>
__global__ void tower_prep_eh_kernel(
    const int64_t* __restrict__ codes,
    const int64_t* __restrict__ main_tok,
    const T* __restrict__ emb_tbl,
    const T* __restrict__ extra_emb,
    const T* __restrict__ hidden,
    const T* __restrict__ enorm_w,
    const T* __restrict__ hnorm_w,
    T* __restrict__ out_eh,
    int M, int V, int D, int64_t sem_start, int64_t sem_end, float eps
) {
    constexpr int NWARPS = 8;
    __shared__ float s_red_e[NWARPS];
    __shared__ float s_red_h[NWARPS];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    int64_t tok = main_tok[m];
    bool is_sem = (tok >= sem_start && tok <= sem_end);
    int64_t code = codes[m];
    if (code < 0) code = 0;
    if (code >= V) code = V - 1;

    const T* emb_row = emb_tbl + static_cast<size_t>(code) * D;
    const T* ext_row = extra_emb ? (extra_emb + static_cast<size_t>(m) * D) : nullptr;
    const T* hid_row = hidden + static_cast<size_t>(m) * D;
    T* out_e = out_eh + static_cast<size_t>(m) * (2 * D);
    T* out_h = out_e + D;

    float sumsq_e = 0.0f;
    float sumsq_h = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ev = is_sem ? load_f32(&emb_row[d]) : 0.0f;
        if (ext_row) ev = round_to_dtype_f32<T>(ev + load_f32(&ext_row[d]));
        float hv = load_f32(&hid_row[d]);
        sumsq_e = fmaf(ev, ev, sumsq_e);
        sumsq_h = fmaf(hv, hv, sumsq_h);
    }

    float inv_e = rsqrtf(block_sum<NWARPS>(sumsq_e, s_red_e) / static_cast<float>(D) + eps);
    float inv_h = rsqrtf(block_sum<NWARPS>(sumsq_h, s_red_h) / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ev = is_sem ? load_f32(&emb_row[d]) : 0.0f;
        if (ext_row) ev = round_to_dtype_f32<T>(ev + load_f32(&ext_row[d]));
        float hv = load_f32(&hid_row[d]);
        store_f32(&out_e[d], ev * inv_e * (load_f32(&enorm_w[d]) + 1.0f));
        store_f32(&out_h[d], hv * inv_h * (load_f32(&hnorm_w[d]) + 1.0f));
    }
}

// ===========================================================================
// 10. 1-CTA GPU Top-K / Top-P Categorical Sampler (Philox-4x32-10 Gumbel-Max)
// ===========================================================================
__device__ __forceinline__ float philox_u01(uint32_t seed, uint32_t offset) {
    uint32_t c0 = offset, c1 = 0u, c2 = 0u, c3 = 0u;
    uint32_t k0 = seed, k1 = 0x9E3779B9u;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    // Map uint32 -> (0, 1] uniform float
    return (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

template <typename T>
__global__ void sample_top_k_top_p_kernel(
    const T* __restrict__ logits,
    int64_t* __restrict__ out_idx,
    const int32_t* __restrict__ step_ptr,
    const int32_t* __restrict__ seed_ptr,
    int32_t seed_base,
    int32_t salt,
    int B, int V,
    float temperature, int top_k, float top_p
) {
    constexpr int NWARPS = 8;
    __shared__ float s_p[8192];
    __shared__ float s_red[NWARPS];
    __shared__ int s_idx[NWARPS];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const T* row = logits + static_cast<size_t>(b) * V;

    // Greedy path when temperature <= 0 or top_k == 1
    if (temperature <= 0.0f || top_k == 1) {
        float best_v = -3.402823466e+38f;
        int best_i = 0;
        for (int i = tid; i < V; i += blockDim.x) {
            float v = load_f32(&row[i]);
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = gpu_shfl_xor_32(best_v, off);
            int oi = gpu_shfl_xor_32(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float g_v = -3.402823466e+38f;
            int g_i = 0;
            for (int w = 0; w < NWARPS; ++w) {
                if (s_red[w] > g_v || (s_red[w] == g_v && s_idx[w] < g_i)) {
                    g_v = s_red[w];
                    g_i = s_idx[w];
                }
            }
            out_idx[b] = static_cast<int64_t>(g_i);
        }
        return;
    }

    const float inv_temp = 1.0f / fmaxf(temperature, 1.0e-5f);
    float lmax = -3.402823466e+38f;
    for (int i = tid; i < V; i += blockDim.x) {
        float sc = load_f32(&row[i]) * inv_temp;
        s_p[i] = sc;
        lmax = fmaxf(lmax, sc);
    }
    float m = block_max<NWARPS>(lmax, s_red);

    float lsum = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) {
        float ex = expf(s_p[i] - m);
        s_p[i] = ex;
        lsum += ex;
    }
    float inv_z = 1.0f / fmaxf(block_sum<NWARPS>(lsum, s_red), 1.0e-30f);

    float lpmax = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) {
        float pv = s_p[i] * inv_z;
        s_p[i] = pv;
        lpmax = fmaxf(lpmax, pv);
    }
    float p_max = block_max<NWARPS>(lpmax, s_red);

    float thresh = 0.0f;
    if (top_p < 1.0f) {
        float lo = 0.0f;
        float hi = p_max;
        for (int iter = 0; iter < 24; ++iter) {
            float mid = 0.5f * (lo + hi);
            float part = 0.0f;
            for (int i = tid; i < V; i += blockDim.x) {
                float pv = s_p[i];
                if (pv >= mid) part += pv;
            }
            float s_ge = block_sum<NWARPS>(part, s_red);
            if (s_ge >= top_p) lo = mid;
            else hi = mid;
        }
        thresh = lo;
    }

    if (top_k > 0 && top_k < V) {
        float lo_k = thresh;
        float hi_k = p_max;
        for (int iter = 0; iter < 24; ++iter) {
            float mid = 0.5f * (lo_k + hi_k);
            float part_cnt = 0.0f;
            for (int i = tid; i < V; i += blockDim.x) {
                if (s_p[i] >= mid) part_cnt += 1.0f;
            }
            float cnt = block_sum<NWARPS>(part_cnt, s_red);
            if (cnt > static_cast<float>(top_k)) lo_k = mid;
            else hi_k = mid;
        }
        thresh = fmaxf(thresh, hi_k);
    }

    const uint32_t step_val = step_ptr ? static_cast<uint32_t>(*step_ptr) : 0u;
    const uint32_t s_val = seed_ptr ? static_cast<uint32_t>(*seed_ptr) : static_cast<uint32_t>(seed_base);
    const uint32_t rng_seed = s_val ^ (step_val * 2654435761u) ^ static_cast<uint32_t>(salt);

    float best_score = -1.0f;
    int best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float pv = s_p[i];
        bool kept = (pv >= thresh) || (pv >= p_max);
        if (kept) {
            float u = fmaxf(philox_u01(rng_seed, static_cast<uint32_t>(b * 8192 + i)), 1.0e-7f);
            float score = pv / (-logf(u));
            if (score > best_score || (score == best_score && i < best_i)) {
                best_score = score;
                best_i = i;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = gpu_shfl_xor_32(best_score, off);
        int oi = gpu_shfl_xor_32(best_i, off);
        if (ov > best_score || (ov == best_score && oi < best_i)) {
            best_score = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_red[wid] = best_score;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float g_v = -1.0f;
        int g_i = 0;
        for (int w = 0; w < NWARPS; ++w) {
            if (s_red[w] > g_v || (s_red[w] == g_v && s_idx[w] < g_i)) {
                g_v = s_red[w];
                g_i = s_idx[w];
            }
        }
        out_idx[b] = static_cast<int64_t>(g_i);
    }
}


} // namespace

cudaError_t ops_moe_router_topk(
    const void* logits, void* topk_w, int64_t* topk_ids,
    int M, int E, int top_k, int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!logits || !topk_w || !topk_ids || M < 0 || E <= 0 || E > 1024 || top_k <= 0 || top_k > E || top_k > 64) {
        return cudaErrorInvalidValue;
    }
    if (dtype == DTYPE_BF16) {
        moe_router_topk_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits), static_cast<__nv_bfloat16*>(topk_w), topk_ids, M, E, top_k);
    } else if (dtype == DTYPE_FP16) {
        moe_router_topk_kernel<__half><<<M, 256, 0, stream>>>(
            static_cast<const __half*>(logits), static_cast<__half*>(topk_w), topk_ids, M, E, top_k);
    } else if (dtype == DTYPE_FP32) {
        moe_router_topk_kernel<float><<<M, 256, 0, stream>>>(
            static_cast<const float*>(logits), static_cast<float*>(topk_w), topk_ids, M, E, top_k);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_embed_int8row_lookup(
    const int64_t* ids, const uint8_t* u8_tbl, const uint16_t* sc_f16,
    void* out, int M, int V, int D, int out_dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!ids || !u8_tbl || !sc_f16 || !out || M < 0 || V <= 0 || D <= 0) return cudaErrorInvalidValue;
    size_t total = static_cast<size_t>(M) * D;
    int blocks = static_cast<int>((total + 255) / 256);
    if (out_dtype == DTYPE_BF16) {
        embed_int8row_lookup_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(ids, u8_tbl, sc_f16, static_cast<__nv_bfloat16*>(out), M, V, D);
    } else if (out_dtype == DTYPE_FP16) {
        embed_int8row_lookup_kernel<__half><<<blocks, 256, 0, stream>>>(ids, u8_tbl, sc_f16, static_cast<__half*>(out), M, V, D);
    } else if (out_dtype == DTYPE_FP32) {
        embed_int8row_lookup_kernel<float><<<blocks, 256, 0, stream>>>(ids, u8_tbl, sc_f16, static_cast<float*>(out), M, V, D);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_embed_lookup(
    const int64_t* ids, const void* tbl, void* out,
    int M, int V, int D, int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!ids || !tbl || !out || M < 0 || V <= 0 || D <= 0) return cudaErrorInvalidValue;
    size_t total = static_cast<size_t>(M) * D;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        embed_lookup_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            ids, static_cast<const __nv_bfloat16*>(tbl), static_cast<__nv_bfloat16*>(out), M, V, D);
    } else if (dtype == DTYPE_FP16) {
        embed_lookup_kernel<__half><<<blocks, 256, 0, stream>>>(
            ids, static_cast<const __half*>(tbl), static_cast<__half*>(out), M, V, D);
    } else if (dtype == DTYPE_FP32) {
        embed_lookup_kernel<float><<<blocks, 256, 0, stream>>>(
            ids, static_cast<const float*>(tbl), static_cast<float*>(out), M, V, D);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_tower_embed_backbone(
    const int64_t* frames, const void* text_emb, const void* cb_tbl, void* out,
    int M, int D, int frame_cols, int cb_vocab, int k_bb,
    int64_t sem_start, int64_t sem_end, int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!frames || !text_emb || !cb_tbl || !out || M < 0 || D <= 0 || frame_cols <= 1 + k_bb || cb_vocab <= 0 || k_bb < 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = static_cast<size_t>(M) * D;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        tower_embed_backbone_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            frames, static_cast<const __nv_bfloat16*>(text_emb), static_cast<const __nv_bfloat16*>(cb_tbl),
            static_cast<__nv_bfloat16*>(out), M, D, frame_cols, cb_vocab, k_bb, sem_start, sem_end);
    } else if (dtype == DTYPE_FP16) {
        tower_embed_backbone_kernel<__half><<<blocks, 256, 0, stream>>>(
            frames, static_cast<const __half*>(text_emb), static_cast<const __half*>(cb_tbl),
            static_cast<__half*>(out), M, D, frame_cols, cb_vocab, k_bb, sem_start, sem_end);
    } else if (dtype == DTYPE_FP32) {
        tower_embed_backbone_kernel<float><<<blocks, 256, 0, stream>>>(
            frames, static_cast<const float*>(text_emb), static_cast<const float*>(cb_tbl),
            static_cast<float*>(out), M, D, frame_cols, cb_vocab, k_bb, sem_start, sem_end);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_tower_unseen_embed(
    const int64_t* prev_frames, const void* cb_tbl, void* out,
    int M, int D, int frame_cols, int num_codebooks, int cb_vocab, int k_bb,
    int64_t sem_start, int64_t sem_end, int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!prev_frames || !cb_tbl || !out || M < 0 || D <= 0 || frame_cols < 1 + num_codebooks || cb_vocab <= 0 || k_bb < 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = static_cast<size_t>(M) * D;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        tower_unseen_embed_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            prev_frames, static_cast<const __nv_bfloat16*>(cb_tbl), static_cast<__nv_bfloat16*>(out),
            M, D, frame_cols, num_codebooks, cb_vocab, k_bb, sem_start, sem_end);
    } else if (dtype == DTYPE_FP16) {
        tower_unseen_embed_kernel<__half><<<blocks, 256, 0, stream>>>(
            prev_frames, static_cast<const __half*>(cb_tbl), static_cast<__half*>(out),
            M, D, frame_cols, num_codebooks, cb_vocab, k_bb, sem_start, sem_end);
    } else if (dtype == DTYPE_FP32) {
        tower_unseen_embed_kernel<float><<<blocks, 256, 0, stream>>>(
            prev_frames, static_cast<const float*>(cb_tbl), static_cast<float*>(out),
            M, D, frame_cols, num_codebooks, cb_vocab, k_bb, sem_start, sem_end);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_tower_prep_eh(
    const int64_t* codes, const int64_t* main_tok,
    const void* emb_tbl, const void* extra_emb, const void* hidden,
    const void* enorm_w, const void* hnorm_w, void* out_eh,
    int M, int V, int D, int64_t sem_start, int64_t sem_end, float eps,
    int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!codes || !main_tok || !emb_tbl || !hidden || !enorm_w || !hnorm_w || !out_eh ||
        M < 0 || V <= 0 || D <= 0) {
        return cudaErrorInvalidValue;
    }
    if (dtype == DTYPE_BF16) {
        tower_prep_eh_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            codes, main_tok, static_cast<const __nv_bfloat16*>(emb_tbl), static_cast<const __nv_bfloat16*>(extra_emb),
            static_cast<const __nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(enorm_w),
            static_cast<const __nv_bfloat16*>(hnorm_w), static_cast<__nv_bfloat16*>(out_eh),
            M, V, D, sem_start, sem_end, eps);
    } else if (dtype == DTYPE_FP16) {
        tower_prep_eh_kernel<__half><<<M, 256, 0, stream>>>(
            codes, main_tok, static_cast<const __half*>(emb_tbl), static_cast<const __half*>(extra_emb),
            static_cast<const __half*>(hidden), static_cast<const __half*>(enorm_w),
            static_cast<const __half*>(hnorm_w), static_cast<__half*>(out_eh),
            M, V, D, sem_start, sem_end, eps);
    } else if (dtype == DTYPE_FP32) {
        tower_prep_eh_kernel<float><<<M, 256, 0, stream>>>(
            codes, main_tok, static_cast<const float*>(emb_tbl), static_cast<const float*>(extra_emb),
            static_cast<const float*>(hidden), static_cast<const float*>(enorm_w),
            static_cast<const float*>(hnorm_w), static_cast<float*>(out_eh),
            M, V, D, sem_start, sem_end, eps);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_sample_top_k_top_p(
    const void* logits, int64_t* out_idx,
    const int32_t* step_ptr, const int32_t* seed_ptr,
    int32_t seed_base, int32_t salt,
    int B, int V, float temperature, int top_k, float top_p,
    int dtype, cudaStream_t stream
) {
    if (B == 0) return cudaSuccess;
    if (!logits || !out_idx || B < 0 || V <= 0 || V > 8192) return cudaErrorInvalidValue;
    if (dtype == DTYPE_BF16) {
        sample_top_k_top_p_kernel<__nv_bfloat16><<<B, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits), out_idx, step_ptr, seed_ptr,
            seed_base, salt, B, V, temperature, top_k, top_p);
    } else if (dtype == DTYPE_FP16) {
        sample_top_k_top_p_kernel<__half><<<B, 256, 0, stream>>>(
            static_cast<const __half*>(logits), out_idx, step_ptr, seed_ptr,
            seed_base, salt, B, V, temperature, top_k, top_p);
    } else if (dtype == DTYPE_FP32) {
        sample_top_k_top_p_kernel<float><<<B, 256, 0, stream>>>(
            static_cast<const float*>(logits), out_idx, step_ptr, seed_ptr,
            seed_base, salt, B, V, temperature, top_k, top_p);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}


// ===========================================================================
// 11. Single-CUDA-Graph Decode Step Control Kernels
// ===========================================================================
namespace {

__global__ void ras_select_and_init_step_kernel(
    const int64_t* __restrict__ draw_cand,
    const int64_t* __restrict__ retry_cand,
    const int64_t* __restrict__ candidates,
    const int64_t* __restrict__ history,
    int64_t* __restrict__ main_cand_out,
    int64_t* __restrict__ main_tok_out,
    int64_t* __restrict__ c0_out,
    int64_t* __restrict__ clean_frame,
    int64_t* __restrict__ tower_pos,
    int64_t* __restrict__ tower_seqlen,
    int B, int V_cand, int ras_window, int frame_cols, int cb_vocab,
    int64_t sem_start, int64_t sem_end, int64_t max_cap_idx
) {
    int b = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int64_t dc = draw_cand[b];
    if (dc < 0) dc = 0;
    if (dc >= V_cand) dc = V_cand - 1;
    int64_t rc = retry_cand[b];
    if (rc < 0) rc = 0;
    if (rc >= V_cand) rc = V_cand - 1;

    int64_t draw_tok = candidates[dc];
    bool is_sem_draw = (draw_tok >= sem_start && draw_tok <= sem_end);
    bool repeated = false;
    if (is_sem_draw) {
        const int64_t* hist_row = history + static_cast<size_t>(b) * ras_window;
        for (int i = 0; i < ras_window; ++i) {
            if (hist_row[i] == draw_tok) {
                repeated = true;
                break;
            }
        }
    }

    int64_t sel_cand = repeated ? rc : dc;
    int64_t sel_tok = candidates[sel_cand];
    bool is_sem_sel = (sel_tok >= sem_start && sel_tok <= sem_end);
    int64_t c0 = sel_tok - sem_start;
    if (c0 < 0) c0 = 0;
    if (c0 >= cb_vocab) c0 = cb_vocab - 1;

    main_cand_out[b] = sel_cand;
    main_tok_out[b] = sel_tok;
    c0_out[b] = c0;

    int64_t* cf = clean_frame + static_cast<size_t>(b) * frame_cols;
    cf[0] = sel_tok;
    cf[1] = is_sem_sel ? c0 : 0;

    int64_t cur_seq = tower_seqlen[b];
    tower_pos[b] = cur_seq;
    int64_t nxt_seq = cur_seq + 1;
    if (nxt_seq > max_cap_idx) nxt_seq = max_cap_idx;
    tower_seqlen[b] = nxt_seq;
}

__global__ void tower_commit_code_kernel(
    const int64_t* __restrict__ sampled_code,
    const int64_t* __restrict__ main_tok,
    int64_t* __restrict__ clean_frame,
    int B, int frame_cols, int cb_col,
    int64_t sem_start, int64_t sem_end
) {
    int b = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int64_t tok = main_tok[b];
    bool is_sem = (tok >= sem_start && tok <= sem_end);
    clean_frame[static_cast<size_t>(b) * frame_cols + cb_col] = is_sem ? sampled_code[b] : 0;
}

__global__ void decode_commit_frame_kernel(
    const int64_t* __restrict__ clean_frame,
    const int32_t* __restrict__ step_ptr,
    int64_t* __restrict__ taken,
    uint8_t* __restrict__ done_mask,
    int64_t* __restrict__ history,
    int64_t* __restrict__ prev_frame,
    int64_t* __restrict__ bb_pos,
    int64_t* __restrict__ bb_seqlen,
    int B, int frame_cols, int ras_window, int max_steps,
    int64_t eos_id, int64_t max_cap_idx
) {
    int b = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int32_t step = *step_ptr;
    const int64_t* cf = clean_frame + static_cast<size_t>(b) * frame_cols;
    int64_t* pf = prev_frame + static_cast<size_t>(b) * frame_cols;

    if (step >= 0 && step < max_steps) {
        int64_t* dst = taken + (static_cast<size_t>(step) * B + b) * frame_cols;
        for (int c = 0; c < frame_cols; ++c) {
            dst[c] = cf[c];
        }
    }
    for (int c = 0; c < frame_cols; ++c) {
        pf[c] = cf[c];
    }

    if (cf[0] == eos_id) {
        done_mask[b] = 1;
    }

    int64_t* hist = history + static_cast<size_t>(b) * ras_window;
    for (int i = 0; i + 1 < ras_window; ++i) {
        hist[i] = hist[i + 1];
    }
    if (ras_window > 0) {
        hist[ras_window - 1] = cf[0];
    }

    int64_t cur_seq = bb_seqlen[b];
    bb_pos[b] = cur_seq;
    int64_t nxt_seq = cur_seq + 1;
    if (nxt_seq > max_cap_idx) nxt_seq = max_cap_idx;
    bb_seqlen[b] = nxt_seq;
}

__global__ void step_increment_kernel(int32_t* step_ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        step_ptr[0] += 1;
    }
}

} // namespace

cudaError_t ops_ras_select_and_init_step(
    const int64_t* draw_cand, const int64_t* retry_cand,
    const int64_t* candidates, const int64_t* history,
    int64_t* main_cand_out, int64_t* main_tok_out, int64_t* c0_out,
    int64_t* clean_frame, int64_t* tower_pos, int64_t* tower_seqlen,
    int B, int V_cand, int ras_window, int frame_cols, int cb_vocab,
    int64_t sem_start, int64_t sem_end, int64_t max_cap_idx,
    cudaStream_t stream
) {
    if (B == 0) return cudaSuccess;
    if (!draw_cand || !retry_cand || !candidates || !history || !main_cand_out || !main_tok_out ||
        !c0_out || !clean_frame || !tower_pos || !tower_seqlen || B < 0 || V_cand <= 0 || frame_cols < 2) {
        return cudaErrorInvalidValue;
    }
    int blocks = (B + 31) / 32;
    ras_select_and_init_step_kernel<<<blocks, 32, 0, stream>>>(
        draw_cand, retry_cand, candidates, history,
        main_cand_out, main_tok_out, c0_out, clean_frame,
        tower_pos, tower_seqlen,
        B, V_cand, ras_window, frame_cols, cb_vocab,
        sem_start, sem_end, max_cap_idx);
    return cudaGetLastError();
}

cudaError_t ops_tower_commit_code(
    const int64_t* sampled_code, const int64_t* main_tok, int64_t* clean_frame,
    int B, int frame_cols, int cb_col, int64_t sem_start, int64_t sem_end,
    cudaStream_t stream
) {
    if (B == 0) return cudaSuccess;
    if (!sampled_code || !main_tok || !clean_frame || B < 0 || cb_col < 2 || cb_col >= frame_cols) {
        return cudaErrorInvalidValue;
    }
    int blocks = (B + 31) / 32;
    tower_commit_code_kernel<<<blocks, 32, 0, stream>>>(
        sampled_code, main_tok, clean_frame, B, frame_cols, cb_col, sem_start, sem_end);
    return cudaGetLastError();
}

cudaError_t ops_decode_commit_frame(
    const int64_t* clean_frame, const int32_t* step_ptr, int64_t* taken,
    uint8_t* done_mask, int64_t* history, int64_t* prev_frame,
    int64_t* bb_pos, int64_t* bb_seqlen,
    int B, int frame_cols, int ras_window, int max_steps,
    int64_t eos_id, int64_t max_cap_idx,
    cudaStream_t stream
) {
    if (B == 0) return cudaSuccess;
    if (!clean_frame || !step_ptr || !taken || !done_mask || !history || !prev_frame ||
        !bb_pos || !bb_seqlen || B < 0 || frame_cols < 2 || max_steps <= 0) {
        return cudaErrorInvalidValue;
    }
    int blocks = (B + 31) / 32;
    decode_commit_frame_kernel<<<blocks, 32, 0, stream>>>(
        clean_frame, step_ptr, taken, done_mask, history, prev_frame,
        bb_pos, bb_seqlen, B, frame_cols, ras_window, max_steps, eos_id, max_cap_idx);
    return cudaGetLastError();
}

cudaError_t ops_step_increment(int32_t* step_ptr, cudaStream_t stream) {
    if (!step_ptr) return cudaErrorInvalidValue;
    step_increment_kernel<<<1, 1, 0, stream>>>(step_ptr);
    return cudaGetLastError();
}


} // namespace say_a::fitq2
