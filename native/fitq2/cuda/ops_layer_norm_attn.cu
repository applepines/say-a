// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "ops_layer_common.cuh"

namespace say_a::fitq2 {
using namespace ops_detail;
namespace {

// ===========================================================================
// 1. RMSNorm (ordinary & ZeroCentered)
// ===========================================================================
// Supports in-place y == x safely (no conflicting __restrict__ on x/y).
template <typename InT, typename OutT, int NWARPS>
__global__ void rmsnorm_kernel(
    const InT* x,
    const InT* __restrict__ w,
    OutT* y,
    int rows, int D, float eps, bool add_one
) {
    __shared__ float s_red[NWARPS];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const InT* xr = x + static_cast<size_t>(r) * D;
    OutT* yr = y + static_cast<size_t>(r) * D;

    float sumsq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = load_f32(&xr[i]);
        sumsq = fmaf(v, v, sumsq);
    }
    float total = block_sum<NWARPS>(sumsq, s_red);
    float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
    float add_c = add_one ? 1.0f : 0.0f;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = load_f32(&xr[i]);
        float wi = load_f32(&w[i]) + add_c;
        store_f32(&yr[i], v * inv_rms * wi);
    }
}

template <typename InT, typename OutT>
cudaError_t launch_rmsnorm_typed(
    const void* x, const void* w, void* y,
    int rows, int D, float eps, bool add_one, cudaStream_t stream
) {
    if (D <= 256) {
        rmsnorm_kernel<InT, OutT, 4><<<rows, 128, 0, stream>>>(
            static_cast<const InT*>(x), static_cast<const InT*>(w), static_cast<OutT*>(y),
            rows, D, eps, add_one);
    } else {
        rmsnorm_kernel<InT, OutT, 8><<<rows, 256, 0, stream>>>(
            static_cast<const InT*>(x), static_cast<const InT*>(w), static_cast<OutT*>(y),
            rows, D, eps, add_one);
    }
    return cudaGetLastError();
}

// ===========================================================================
// 2. GatedRMSNorm (DeltaNet output: ordinary weight, NO +1, * silu(z))
// ===========================================================================
template <typename T>
__global__ void gated_rmsnorm_kernel(
    const float* __restrict__ x_f32,
    const T* __restrict__ z,
    const T* __restrict__ w,
    T* __restrict__ y,
    int M_tok, int H_v, int D_v, int z_tok_stride, float eps
) {
    __shared__ float s_red[4];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M_tok * H_v) return;
    const int tok = row / H_v;
    const int hv = row - tok * H_v;

    const float* xr = x_f32 + static_cast<size_t>(row) * D_v;
    const T* zr = z + static_cast<size_t>(tok) * z_tok_stride + static_cast<size_t>(hv) * D_v;
    T* yr = y + static_cast<size_t>(row) * D_v;

    float sumsq = 0.0f;
    for (int i = threadIdx.x; i < D_v; i += blockDim.x) {
        float v = xr[i];
        sumsq = fmaf(v, v, sumsq);
    }
    float total = block_sum<4>(sumsq, s_red);
    float inv_rms = rsqrtf(total / static_cast<float>(D_v) + eps);

    for (int i = threadIdx.x; i < D_v; i += blockDim.x) {
        float v = xr[i] * inv_rms * load_f32(&w[i]);
        float zv = load_f32(&zr[i]);
        store_f32(&yr[i], v * silu_f32(zv));
    }
}

// ===========================================================================
// 3. Residual Add, SwiGLU, Scalar Gate, Attn Output Gate
// ===========================================================================
template <typename T>
__global__ void residual_add_kernel(const T* a, const T* b, T* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        store_f32(&out[i], load_f32(&a[i]) + load_f32(&b[i]));
    }
}

template <typename T>
__global__ void silu_mul_split_kernel(const T* __restrict__ gu, T* __restrict__ y, int M, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * K;
    if (idx >= total) return;
    int m = static_cast<int>(idx / K);
    int k = static_cast<int>(idx - static_cast<size_t>(m) * K);
    size_t base = static_cast<size_t>(m) * (2 * K);
    float gv = load_f32(&gu[base + k]);
    float uv = load_f32(&gu[base + K + k]);
    store_f32(&y[idx], silu_f32(gv) * uv);
}

template <typename T>
__global__ void silu_mul_pair_kernel(const T* __restrict__ g, const T* __restrict__ u, T* __restrict__ y, size_t total) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    store_f32(&y[idx], silu_f32(load_f32(&g[idx])) * load_f32(&u[idx]));
}

template <typename T>
__global__ void mul_sigmoid_scalar_gate_kernel(const T* __restrict__ x, const T* __restrict__ gate, T* __restrict__ y, int M, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * D;
    if (idx >= total) return;
    int m = static_cast<int>(idx / D);
    float s = round_to_dtype_f32<T>(sigmoid_f32(load_f32(&gate[m])));
    store_f32(&y[idx], load_f32(&x[idx]) * s);
}

template <typename T>
__global__ void attn_output_gate_kernel(
    const T* attn_out,
    const T* __restrict__ gate_src,
    T* out,
    int M, int H, int D, int gate_row_stride, bool interleaved_qg
) {
    const int HD = H * D;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * HD;
    if (idx >= total) return;
    int m = static_cast<int>(idx / HD);
    int rem = static_cast<int>(idx - static_cast<size_t>(m) * HD);
    size_t g_idx;
    if (interleaved_qg) {
        int h = rem / D;
        int d = rem - h * D;
        g_idx = static_cast<size_t>(m) * gate_row_stride + static_cast<size_t>(h) * (2 * D) + D + d;
    } else {
        g_idx = static_cast<size_t>(m) * gate_row_stride + rem;
    }
    float gv = sigmoid_f32(load_f32(&gate_src[g_idx]));
    store_f32(&out[idx], load_f32(&attn_out[idx]) * gv);
}

// ===========================================================================
// 4. RoPE ([B, T, H, D] in-place)
// ===========================================================================
template <typename T>
__global__ void apply_rope_bthd_kernel(
    T* __restrict__ x,
    const int64_t* __restrict__ pos_ptr,
    int64_t start_pos,
    int B, int T_len, int H, int D, int rot_dim,
    float rope_theta, bool interleaved
) {
    const int half = rot_dim >> 1;
    const size_t total = static_cast<size_t>(B) * T_len * H * half;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i = static_cast<int>(idx % half);
    size_t tmp = idx / half;
    int h = static_cast<int>(tmp % H);
    tmp /= H;
    int t = static_cast<int>(tmp % T_len);
    int b = static_cast<int>(tmp / T_len);

    int64_t pos = (pos_ptr != nullptr ? pos_ptr[b] : start_pos) + t;
    float exponent = static_cast<float>(2 * i) / static_cast<float>(rot_dim);
    float inv_freq = 1.0f / powf(rope_theta, exponent);
    float angle = static_cast<float>(pos) * inv_freq;
    float c = round_to_dtype_f32<T>(cosf(angle));
    float s = round_to_dtype_f32<T>(sinf(angle));

    size_t base = (((static_cast<size_t>(b) * T_len + t) * H) + h) * D;
    int idx0 = interleaved ? (2 * i) : i;
    int idx1 = interleaved ? (2 * i + 1) : (i + half);

    float x0 = load_f32(&x[base + idx0]);
    float x1 = load_f32(&x[base + idx1]);
    store_f32(&x[base + idx0], x0 * c - x1 * s);
    store_f32(&x[base + idx1], x0 * s + x1 * c);
}


// ===========================================================================
// 6. Fused QKV Prep + QK ZeroCenteredRMSNorm + RoPE + KV Cache Scatter
// ===========================================================================
// Grid: (H_q + 2 * H_kv, T, B); Block: 256 threads (handles D <= 512).
//   head_slot in [0, H_q)            -> process Q head (RMSNorm + RoPE -> q_out)
//   head_slot in [H_q, H_q + H_kv)   -> process K head (RMSNorm + RoPE -> k_cache)
//   head_slot in [H_q+H_kv, total)   -> copy V head -> v_cache
template <typename T>
__global__ void qkv_prep_rope_scatter_kernel(
    const T* __restrict__ q_src,
    int q_row_stride,
    const T* __restrict__ k_src,
    int k_row_stride,
    const T* __restrict__ v_src,
    int v_row_stride,
    const T* __restrict__ q_norm_w,
    const T* __restrict__ k_norm_w,
    T* __restrict__ q_out,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    const int64_t* __restrict__ pos_ptr,
    int64_t start_pos,
    int B, int T_len, int H_q, int H_kv, int cap, int D,
    int rot_dim, float rope_theta, float norm_eps,
    bool interleaved_qg, bool interleaved_rope
) {
    __shared__ float s_buf[512];
    __shared__ float s_red[8];

    const int slot = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B || t >= T_len) return;

    const int m = b * T_len + t;
    int64_t pos = (pos_ptr != nullptr ? pos_ptr[b] : start_pos) + t;
    if (pos < 0) pos = 0;
    if (pos >= cap) pos = cap - 1;

    if (slot < H_q) {
        // Q head
        const int h = slot;
        const size_t src_off = static_cast<size_t>(m) * q_row_stride +
                               static_cast<size_t>(h) * (interleaved_qg ? 2 * D : D);
        const T* src = q_src + src_off;
        T* dst = q_out + (((static_cast<size_t>(b) * T_len + t) * H_q) + h) * D;

        float sumsq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = load_f32(&src[d]);
            s_buf[d] = v;
            sumsq = fmaf(v, v, sumsq);
        }
        if (q_norm_w != nullptr) {
            float tot = block_sum<8>(sumsq, s_red);
            float inv_rms = rsqrtf(tot / static_cast<float>(D) + norm_eps);
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float wn = load_f32(&q_norm_w[d]) + 1.0f;
                s_buf[d] = round_to_dtype_f32<T>(s_buf[d] * inv_rms * wn);
            }
        }
        __syncthreads();

        const int half = rot_dim >> 1;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
            float angle = static_cast<float>(pos) * inv_freq;
            float c = round_to_dtype_f32<T>(cosf(angle));
            float s = round_to_dtype_f32<T>(sinf(angle));
            int i0 = interleaved_rope ? (2 * i) : i;
            int i1 = interleaved_rope ? (2 * i + 1) : (i + half);
            float x0 = s_buf[i0];
            float x1 = s_buf[i1];
            store_f32(&dst[i0], x0 * c - x1 * s);
            store_f32(&dst[i1], x0 * s + x1 * c);
        }
        for (int d = rot_dim + threadIdx.x; d < D; d += blockDim.x) {
            store_f32(&dst[d], s_buf[d]);
        }
    } else if (slot < H_q + H_kv) {
        // K head
        const int h = slot - H_q;
        const T* src = k_src + static_cast<size_t>(m) * k_row_stride + static_cast<size_t>(h) * D;
        T* dst = k_cache + (((static_cast<size_t>(b) * H_kv + h) * cap) + pos) * D;

        float sumsq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = load_f32(&src[d]);
            s_buf[d] = v;
            sumsq = fmaf(v, v, sumsq);
        }
        if (k_norm_w != nullptr) {
            float tot = block_sum<8>(sumsq, s_red);
            float inv_rms = rsqrtf(tot / static_cast<float>(D) + norm_eps);
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float wn = load_f32(&k_norm_w[d]) + 1.0f;
                s_buf[d] = round_to_dtype_f32<T>(s_buf[d] * inv_rms * wn);
            }
        }
        __syncthreads();

        const int half = rot_dim >> 1;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
            float angle = static_cast<float>(pos) * inv_freq;
            float c = round_to_dtype_f32<T>(cosf(angle));
            float s = round_to_dtype_f32<T>(sinf(angle));
            int i0 = interleaved_rope ? (2 * i) : i;
            int i1 = interleaved_rope ? (2 * i + 1) : (i + half);
            float x0 = s_buf[i0];
            float x1 = s_buf[i1];
            store_f32(&dst[i0], x0 * c - x1 * s);
            store_f32(&dst[i1], x0 * s + x1 * c);
        }
        for (int d = rot_dim + threadIdx.x; d < D; d += blockDim.x) {
            store_f32(&dst[d], s_buf[d]);
        }
    } else {
        // V head
        const int h = slot - H_q - H_kv;
        const T* src = v_src + static_cast<size_t>(m) * v_row_stride + static_cast<size_t>(h) * D;
        T* dst = v_cache + (((static_cast<size_t>(b) * H_kv + h) * cap) + pos) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

template <typename T>
__global__ void gqa_kv_scatter_prefill_kernel(
    const T* __restrict__ k_in,
    const T* __restrict__ v_in,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    int B, int T_len, int start_pos, int H_kv, int cap, int D
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * T_len * H_kv * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    size_t tmp = idx / D;
    int h = static_cast<int>(tmp % H_kv);
    tmp /= H_kv;
    int t = static_cast<int>(tmp % T_len);
    int b = static_cast<int>(tmp / T_len);
    int pos = start_pos + t;
    if (pos < 0 || pos >= cap) return;
    size_t dst_off = (((static_cast<size_t>(b) * H_kv + h) * cap) + pos) * D + d;
    k_cache[dst_off] = k_in[idx];
    v_cache[dst_off] = v_in[idx];
}

// ===========================================================================
// 7. Zero-Copy Multi-Warp Online-Softmax GQA Attention (Decode & Prefill)
// Supports D <= 512 (Drama 3 uses D = 256). 8 warps = 256 threads/CTA.
// ===========================================================================
template <typename T, int MAX_D>
__global__ void gqa_online_attn_kernel(
    const T* __restrict__ Q,       // [B, T, H_q, D]
    const T* __restrict__ K_cache, // [B, H_kv, cap, D]
    const T* __restrict__ V_cache, // [B, H_kv, cap, D]
    const int64_t* __restrict__ pos_ptr, // non-null for T=1 decode; null -> start_pos + t
    int start_pos,
    T* __restrict__ Out,           // [B, T, H_q, D]
    int B, int T_len, int H_q, int H_kv, int cap, int D, float scale
) {
    constexpr int NWARPS = 8;
    constexpr int ELEMS_PER_LANE = MAX_D / 32;

    const int t = static_cast<int>(blockIdx.x);
    const int hq = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B || hq >= H_q || t >= T_len) return;

    const int groups = H_q / H_kv;
    const int hkv = hq / groups;

    int seq_len;
    if (pos_ptr != nullptr) {
        int64_t pv = pos_ptr[b];
        if (pv < 0) pv = 0;
        seq_len = static_cast<int>(pv + 1);
    } else {
        seq_len = start_pos + t + 1;
    }
    if (seq_len > cap) seq_len = cap;
    if (seq_len < 1) seq_len = 1;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;  // 0..31

    const T* q_ptr = Q + (((static_cast<size_t>(b) * T_len + t) * H_q) + hq) * D;
    const T* k_base = K_cache + (static_cast<size_t>(b) * H_kv + hkv) * cap * D;
    const T* v_base = V_cache + (static_cast<size_t>(b) * H_kv + hkv) * cap * D;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        int d = lane + e * 32;
        q_reg[e] = (d < D) ? (load_f32(&q_ptr[d]) * scale) : 0.0f;
        acc[e] = 0.0f;
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;

    for (int n = wid; n < seq_len; n += NWARPS) {
        const T* kn = k_base + static_cast<size_t>(n) * D;
        const T* vn = v_base + static_cast<size_t>(n) * D;

        float qk = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            int d = lane + e * 32;
            if (d < D) {
                qk = fmaf(q_reg[e], load_f32(&kn[d]), qk);
            }
        }
        qk = warp_sum(qk);

        float m_new = fmaxf(m_i, qk);
        float alpha = expf(m_i - m_new);
        float p = expf(qk - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            int d = lane + e * 32;
            if (d < D) {
                acc[e] = fmaf(acc[e], alpha, p * load_f32(&vn[d]));
            }
        }
    }

    // Cross-warp exact online-softmax merge in shared memory
    __shared__ float s_m[NWARPS];
    __shared__ float s_l[NWARPS];
    __shared__ float s_acc[NWARPS][MAX_D];

    if (lane == 0) {
        s_m[wid] = m_i;
        s_l[wid] = l_i;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        int d = lane + e * 32;
        if (d < D) s_acc[wid][d] = acc[e];
    }
    __syncthreads();

    // All threads cooperate to finalize D output dimensions
    T* o_ptr = Out + (((static_cast<size_t>(b) * T_len + t) * H_q) + hq) * D;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float w_scale[NWARPS];
    float l_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_tot) : 0.0f;
        w_scale[w] = sc;
        l_tot += s_l[w] * sc;
    }
    float inv_l = 1.0f / fmaxf(l_tot, 1.0e-30f);

    for (int d = tid; d < D; d += blockDim.x) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            val = fmaf(s_acc[w][d], w_scale[w], val);
        }
        store_f32(&o_ptr[d], val * inv_l);
    }
}


} // namespace

cudaError_t ops_rmsnorm(
    const void* x, const void* weight, void* y,
    int rows, int D, float eps, bool add_one,
    int dtype, int out_dtype, cudaStream_t stream
) {
    if (rows == 0) return cudaSuccess;
    if (!x || !weight || !y || rows < 0 || D <= 0 || D > 8192) return cudaErrorInvalidValue;

    if (dtype == DTYPE_BF16) {
        if (out_dtype == DTYPE_BF16) return launch_rmsnorm_typed<__nv_bfloat16, __nv_bfloat16>(x, weight, y, rows, D, eps, add_one, stream);
        if (out_dtype == DTYPE_FP16) return launch_rmsnorm_typed<__nv_bfloat16, __half>(x, weight, y, rows, D, eps, add_one, stream);
        if (out_dtype == DTYPE_FP32) return launch_rmsnorm_typed<__nv_bfloat16, float>(x, weight, y, rows, D, eps, add_one, stream);
    } else if (dtype == DTYPE_FP16) {
        if (out_dtype == DTYPE_BF16) return launch_rmsnorm_typed<__half, __nv_bfloat16>(x, weight, y, rows, D, eps, add_one, stream);
        if (out_dtype == DTYPE_FP16) return launch_rmsnorm_typed<__half, __half>(x, weight, y, rows, D, eps, add_one, stream);
        if (out_dtype == DTYPE_FP32) return launch_rmsnorm_typed<__half, float>(x, weight, y, rows, D, eps, add_one, stream);
    } else if (dtype == DTYPE_FP32) {
        if (out_dtype == DTYPE_BF16) return launch_rmsnorm_typed<float, __nv_bfloat16>(x, weight, y, rows, D, eps, add_one, stream);
        if (out_dtype == DTYPE_FP16) return launch_rmsnorm_typed<float, __half>(x, weight, y, rows, D, eps, add_one, stream);
        if (out_dtype == DTYPE_FP32) return launch_rmsnorm_typed<float, float>(x, weight, y, rows, D, eps, add_one, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t ops_gated_rmsnorm(
    const float* x_f32, const void* z, const void* weight, void* y,
    int M_tok, int H_v, int D_v, int z_tok_stride, float eps,
    int dtype, cudaStream_t stream
) {
    if (M_tok == 0) return cudaSuccess;
    if (!x_f32 || !z || !weight || !y || M_tok < 0 || H_v <= 0 || D_v <= 0 || D_v > 2048) return cudaErrorInvalidValue;
    int z_stride = (z_tok_stride > 0) ? z_tok_stride : (H_v * D_v);
    if (z_stride < H_v * D_v) return cudaErrorInvalidValue;
    int rows = M_tok * H_v;
    if (dtype == DTYPE_BF16) {
        gated_rmsnorm_kernel<__nv_bfloat16><<<rows, 128, 0, stream>>>(
            x_f32, static_cast<const __nv_bfloat16*>(z), static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(y), M_tok, H_v, D_v, z_stride, eps);
    } else if (dtype == DTYPE_FP16) {
        gated_rmsnorm_kernel<__half><<<rows, 128, 0, stream>>>(
            x_f32, static_cast<const __half*>(z), static_cast<const __half*>(weight),
            static_cast<__half*>(y), M_tok, H_v, D_v, z_stride, eps);
    } else if (dtype == DTYPE_FP32) {
        gated_rmsnorm_kernel<float><<<rows, 128, 0, stream>>>(
            x_f32, static_cast<const float*>(z), static_cast<const float*>(weight),
            static_cast<float*>(y), M_tok, H_v, D_v, z_stride, eps);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_residual_add(const void* a, const void* b, void* out, size_t n, int dtype, cudaStream_t stream) {
    if (n == 0) return cudaSuccess;
    if (!a || !b || !out) return cudaErrorInvalidValue;
    int blocks = static_cast<int>((n + 255) / 256);
    if (dtype == DTYPE_BF16) {
        residual_add_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(out), n);
    } else if (dtype == DTYPE_FP16) {
        residual_add_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(a), static_cast<const __half*>(b), static_cast<__half*>(out), n);
    } else if (dtype == DTYPE_FP32) {
        residual_add_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out), n);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_silu_mul_split(const void* gu, void* y, int M, int K, int dtype, cudaStream_t stream) {
    if (M == 0 || K == 0) return cudaSuccess;
    if (!gu || !y || M < 0 || K < 0) return cudaErrorInvalidValue;
    size_t total = static_cast<size_t>(M) * K;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        silu_mul_split_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gu), static_cast<__nv_bfloat16*>(y), M, K);
    } else if (dtype == DTYPE_FP16) {
        silu_mul_split_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(gu), static_cast<__half*>(y), M, K);
    } else if (dtype == DTYPE_FP32) {
        silu_mul_split_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(gu), static_cast<float*>(y), M, K);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_silu_mul_pair(const void* g, const void* u, void* y, int M, int K, int dtype, cudaStream_t stream) {
    if (M == 0 || K == 0) return cudaSuccess;
    if (!g || !u || !y || M < 0 || K < 0) return cudaErrorInvalidValue;
    size_t total = static_cast<size_t>(M) * K;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        silu_mul_pair_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(g), static_cast<const __nv_bfloat16*>(u), static_cast<__nv_bfloat16*>(y), total);
    } else if (dtype == DTYPE_FP16) {
        silu_mul_pair_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(g), static_cast<const __half*>(u), static_cast<__half*>(y), total);
    } else if (dtype == DTYPE_FP32) {
        silu_mul_pair_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(g), static_cast<const float*>(u), static_cast<float*>(y), total);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_mul_sigmoid_scalar_gate(const void* x, const void* gate, void* y, int M, int D, int dtype, cudaStream_t stream) {
    if (M == 0 || D == 0) return cudaSuccess;
    if (!x || !gate || !y || M < 0 || D < 0) return cudaErrorInvalidValue;
    size_t total = static_cast<size_t>(M) * D;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        mul_sigmoid_scalar_gate_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(gate), static_cast<__nv_bfloat16*>(y), M, D);
    } else if (dtype == DTYPE_FP16) {
        mul_sigmoid_scalar_gate_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(x), static_cast<const __half*>(gate), static_cast<__half*>(y), M, D);
    } else if (dtype == DTYPE_FP32) {
        mul_sigmoid_scalar_gate_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(x), static_cast<const float*>(gate), static_cast<float*>(y), M, D);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_attn_output_gate(
    const void* attn_out, const void* gate_src, void* out,
    int M, int H, int D, int gate_row_stride, bool interleaved_qg,
    int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!attn_out || !gate_src || !out || M < 0 || H <= 0 || D <= 0) return cudaErrorInvalidValue;
    int min_stride = interleaved_qg ? (2 * H * D) : (H * D);
    int stride = (gate_row_stride > 0) ? gate_row_stride : min_stride;
    if (stride < min_stride) return cudaErrorInvalidValue;
    size_t total = static_cast<size_t>(M) * H * D;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        attn_output_gate_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(attn_out), static_cast<const __nv_bfloat16*>(gate_src),
            static_cast<__nv_bfloat16*>(out), M, H, D, stride, interleaved_qg);
    } else if (dtype == DTYPE_FP16) {
        attn_output_gate_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(attn_out), static_cast<const __half*>(gate_src),
            static_cast<__half*>(out), M, H, D, stride, interleaved_qg);
    } else if (dtype == DTYPE_FP32) {
        attn_output_gate_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(attn_out), static_cast<const float*>(gate_src),
            static_cast<float*>(out), M, H, D, stride, interleaved_qg);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_apply_rope_bthd(
    void* x, const int64_t* pos_ptr, int64_t start_pos,
    int B, int T, int H, int D, int rot_dim,
    float rope_theta, bool interleaved, int dtype, cudaStream_t stream
) {
    if (B == 0 || T == 0 || rot_dim == 0) return cudaSuccess;
    if (!x || B < 0 || T < 0 || H <= 0 || D <= 0 || rot_dim <= 0 || (rot_dim & 1) != 0 || rot_dim > D) {
        return cudaErrorInvalidValue;
    }
    size_t total = static_cast<size_t>(B) * T * H * (rot_dim >> 1);
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        apply_rope_bthd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x), pos_ptr, start_pos, B, T, H, D, rot_dim, rope_theta, interleaved);
    } else if (dtype == DTYPE_FP16) {
        apply_rope_bthd_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<__half*>(x), pos_ptr, start_pos, B, T, H, D, rot_dim, rope_theta, interleaved);
    } else if (dtype == DTYPE_FP32) {
        apply_rope_bthd_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<float*>(x), pos_ptr, start_pos, B, T, H, D, rot_dim, rope_theta, interleaved);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}


cudaError_t ops_qkv_prep_rope_scatter(
    const void* q_src, int q_row_stride,
    const void* k_src, int k_row_stride,
    const void* v_src, int v_row_stride,
    const void* q_norm_w, const void* k_norm_w,
    void* q_out, void* k_cache, void* v_cache,
    const int64_t* pos_ptr, int64_t start_pos,
    int B, int T, int H_q, int H_kv, int cap, int D,
    int rot_dim, float rope_theta, float norm_eps,
    bool interleaved_qg, bool interleaved_rope,
    int dtype, cudaStream_t stream
) {
    if (B == 0 || T == 0) return cudaSuccess;
    if (!q_src || !k_src || !v_src || !q_out || !k_cache || !v_cache ||
        B < 0 || T < 0 || H_q <= 0 || H_kv <= 0 || cap <= 0 || D <= 0 || D > 512 ||
        rot_dim < 0 || (rot_dim & 1) != 0 || rot_dim > D) {
        return cudaErrorInvalidValue;
    }
    const int64_t min_q_stride = static_cast<int64_t>(interleaved_qg ? 2 : 1) * H_q * D;
    const int64_t min_kv_stride = static_cast<int64_t>(H_kv) * D;
    const int64_t grid_x = static_cast<int64_t>(H_q) + 2LL * H_kv;
    if (static_cast<int64_t>(q_row_stride) < min_q_stride ||
        static_cast<int64_t>(k_row_stride) < min_kv_stride ||
        static_cast<int64_t>(v_row_stride) < min_kv_stride) {
        return cudaErrorInvalidValue;
    }
    if (grid_x > 2147483647LL || T > 65535 || B > 65535) {
        return cudaErrorInvalidConfiguration;
    }
    dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(T), static_cast<unsigned>(B));
    if (dtype == DTYPE_BF16) {
        qkv_prep_rope_scatter_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_src), q_row_stride,
            static_cast<const __nv_bfloat16*>(k_src), k_row_stride,
            static_cast<const __nv_bfloat16*>(v_src), v_row_stride,
            static_cast<const __nv_bfloat16*>(q_norm_w), static_cast<const __nv_bfloat16*>(k_norm_w),
            static_cast<__nv_bfloat16*>(q_out), static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            pos_ptr, start_pos, B, T, H_q, H_kv, cap, D, rot_dim, rope_theta, norm_eps,
            interleaved_qg, interleaved_rope);
    } else if (dtype == DTYPE_FP16) {
        qkv_prep_rope_scatter_kernel<__half><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(q_src), q_row_stride,
            static_cast<const __half*>(k_src), k_row_stride,
            static_cast<const __half*>(v_src), v_row_stride,
            static_cast<const __half*>(q_norm_w), static_cast<const __half*>(k_norm_w),
            static_cast<__half*>(q_out), static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
            pos_ptr, start_pos, B, T, H_q, H_kv, cap, D, rot_dim, rope_theta, norm_eps,
            interleaved_qg, interleaved_rope);
    } else if (dtype == DTYPE_FP32) {
        qkv_prep_rope_scatter_kernel<float><<<grid, 256, 0, stream>>>(
            static_cast<const float*>(q_src), q_row_stride,
            static_cast<const float*>(k_src), k_row_stride,
            static_cast<const float*>(v_src), v_row_stride,
            static_cast<const float*>(q_norm_w), static_cast<const float*>(k_norm_w),
            static_cast<float*>(q_out), static_cast<float*>(k_cache), static_cast<float*>(v_cache),
            pos_ptr, start_pos, B, T, H_q, H_kv, cap, D, rot_dim, rope_theta, norm_eps,
            interleaved_qg, interleaved_rope);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

template <typename T>
cudaError_t launch_gqa_attn_typed(
    const void* q, const void* k_cache, const void* v_cache,
    const int64_t* pos_ptr, int start_pos, void* out,
    int B, int T_len, int H_q, int H_kv, int cap, int D, cudaStream_t stream
) {
    if (H_q > 65535 || B > 65535) return cudaErrorInvalidConfiguration;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    dim3 grid(T_len, H_q, B);
    if (D <= 256) {
        gqa_online_attn_kernel<T, 256><<<grid, 256, 0, stream>>>(
            static_cast<const T*>(q), static_cast<const T*>(k_cache), static_cast<const T*>(v_cache),
            pos_ptr, start_pos, static_cast<T*>(out), B, T_len, H_q, H_kv, cap, D, scale);
    } else if (D <= 512) {
        gqa_online_attn_kernel<T, 512><<<grid, 256, 0, stream>>>(
            static_cast<const T*>(q), static_cast<const T*>(k_cache), static_cast<const T*>(v_cache),
            pos_ptr, start_pos, static_cast<T*>(out), B, T_len, H_q, H_kv, cap, D, scale);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_gqa_decode_attn(
    const void* q, const void* k_cache, const void* v_cache,
    const int64_t* pos_ptr, void* out,
    int B, int H_q, int H_kv, int cap, int D, int dtype, cudaStream_t stream
) {
    if (B == 0) return cudaSuccess;
    if (!q || !k_cache || !v_cache || !pos_ptr || !out ||
        B < 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 || cap <= 0 || D <= 0 || D > 512) {
        return cudaErrorInvalidValue;
    }
    if (dtype == DTYPE_BF16) return launch_gqa_attn_typed<__nv_bfloat16>(q, k_cache, v_cache, pos_ptr, 0, out, B, 1, H_q, H_kv, cap, D, stream);
    if (dtype == DTYPE_FP16) return launch_gqa_attn_typed<__half>(q, k_cache, v_cache, pos_ptr, 0, out, B, 1, H_q, H_kv, cap, D, stream);
    if (dtype == DTYPE_FP32) return launch_gqa_attn_typed<float>(q, k_cache, v_cache, pos_ptr, 0, out, B, 1, H_q, H_kv, cap, D, stream);
    return cudaErrorInvalidValue;
}

cudaError_t ops_gqa_prefill_attn(
    const void* q, const void* k, const void* v,
    void* k_cache, void* v_cache, void* out,
    int B, int T, int start_pos, int H_q, int H_kv, int cap, int D,
    int dtype, cudaStream_t stream
) {
    if (B == 0 || T == 0) return cudaSuccess;
    if (!q || !k_cache || !v_cache || !out ||
        B < 0 || T < 0 || start_pos < 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 ||
        cap <= 0 || D <= 0 || D > 512) {
        return cudaErrorInvalidValue;
    }
    if ((k != nullptr) != (v != nullptr)) return cudaErrorInvalidValue;

    if (k != nullptr) {
        size_t total = static_cast<size_t>(B) * T * H_kv * D;
        int blocks = static_cast<int>((total + 255) / 256);
        if (dtype == DTYPE_BF16) {
            gqa_kv_scatter_prefill_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k), static_cast<const __nv_bfloat16*>(v),
                static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
                B, T, start_pos, H_kv, cap, D);
        } else if (dtype == DTYPE_FP16) {
            gqa_kv_scatter_prefill_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(k), static_cast<const __half*>(v),
                static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
                B, T, start_pos, H_kv, cap, D);
        } else if (dtype == DTYPE_FP32) {
            gqa_kv_scatter_prefill_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(k), static_cast<const float*>(v),
                static_cast<float*>(k_cache), static_cast<float*>(v_cache),
                B, T, start_pos, H_kv, cap, D);
        } else {
            return cudaErrorInvalidValue;
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    if (dtype == DTYPE_BF16) return launch_gqa_attn_typed<__nv_bfloat16>(q, k_cache, v_cache, nullptr, start_pos, out, B, T, H_q, H_kv, cap, D, stream);
    if (dtype == DTYPE_FP16) return launch_gqa_attn_typed<__half>(q, k_cache, v_cache, nullptr, start_pos, out, B, T, H_q, H_kv, cap, D, stream);
    if (dtype == DTYPE_FP32) return launch_gqa_attn_typed<float>(q, k_cache, v_cache, nullptr, start_pos, out, B, T, H_q, H_kv, cap, D, stream);
    return cudaErrorInvalidValue;
}


} // namespace say_a::fitq2
