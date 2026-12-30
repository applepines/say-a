// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "ops_layer_common.cuh"

namespace say_a::fitq2 {
using namespace ops_detail;
namespace {

// ===========================================================================
// 5. Gated DeltaNet Gates, Causal Conv1d + SiLU, Recurrent Step/Prefill
// ===========================================================================
template <typename T>
__global__ void deltanet_gates_kernel(
    const T* __restrict__ a_proj,
    const T* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int M, int H_v
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * H_v;
    if (idx >= total) return;
    int hv = static_cast<int>(idx % H_v);
    float a = load_f32(&a_proj[idx]);
    float b = load_f32(&b_proj[idx]);
    float alog = A_log[hv];
    float dtb = dt_bias[hv];
    g_out[idx] = -expf(alog) * softplus_f32(a + dtb);
    beta_out[idx] = sigmoid_f32(b);
}

template <typename T>
__global__ void causal_conv1d_step_silu_kernel(
    const T* __restrict__ qkv_in,
    int row_stride,
    const T* __restrict__ weight, // [C, 4]
    T* __restrict__ conv_state,   // [B, C, 3]
    T* __restrict__ qkv_out,      // [B, C]
    int B, int C
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * C;
    if (idx >= total) return;
    int b = static_cast<int>(idx / C);
    int c = static_cast<int>(idx - static_cast<size_t>(b) * C);

    T* st = conv_state + (static_cast<size_t>(b) * C + c) * 3;
    const T* w = weight + static_cast<size_t>(c) * 4;

    float s0 = load_f32(&st[0]);
    float s1 = load_f32(&st[1]);
    float s2 = load_f32(&st[2]);
    T x_raw = qkv_in[static_cast<size_t>(b) * row_stride + c];
    float s3 = load_f32(&x_raw);

    // Shift state in-place: [s1, s2, x_raw]
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x_raw;

    float acc = s0 * load_f32(&w[0])
              + s1 * load_f32(&w[1])
              + s2 * load_f32(&w[2])
              + s3 * load_f32(&w[3]);
    store_f32(&qkv_out[idx], silu_f32(acc));
}

template <typename T>
__global__ void causal_conv1d_prefill_silu_kernel(
    const T* __restrict__ qkv_in, // [B, T, row_stride]
    int row_stride,
    const T* __restrict__ weight, // [C, 4]
    T* __restrict__ conv_state,   // [B, C, 3]
    T* __restrict__ qkv_out,      // [B, T, C]
    int B, int T_len, int C
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * C;
    if (idx >= total) return;
    int b = static_cast<int>(idx / C);
    int c = static_cast<int>(idx - static_cast<size_t>(b) * C);

    T* st = conv_state + (static_cast<size_t>(b) * C + c) * 3;
    const T* w = weight + static_cast<size_t>(c) * 4;
    float w0 = load_f32(&w[0]);
    float w1 = load_f32(&w[1]);
    float w2 = load_f32(&w[2]);
    float w3 = load_f32(&w[3]);

    T r0 = st[0];
    T r1 = st[1];
    T r2 = st[2];
    float s0 = load_f32(&r0);
    float s1 = load_f32(&r1);
    float s2 = load_f32(&r2);

    const size_t in_b_base = static_cast<size_t>(b) * T_len * row_stride + c;
    const size_t out_b_base = static_cast<size_t>(b) * T_len * C + c;

    for (int t = 0; t < T_len; ++t) {
        T x_raw = qkv_in[in_b_base + static_cast<size_t>(t) * row_stride];
        float s3 = load_f32(&x_raw);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        store_f32(&qkv_out[out_b_base + static_cast<size_t>(t) * C], silu_f32(acc));

        r0 = r1;
        r1 = r2;
        r2 = x_raw;
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }

    st[0] = r0;
    st[1] = r1;
    st[2] = r2;
}

// Unified exact FP32 Gated DeltaNet recurrent kernel for T >= 1 (D_k = 128, D_v = 128).
// 1 CTA = 512 threads = 4 quarters of K (32 rows each) x 128 columns of V.
// Each thread holds 32 FP32 state elements in registers across ALL T tokens!
template <typename T>
__global__ void deltanet_recurrent_128_kernel(
    const T* __restrict__ qkv_act,  // [B, T, conv_dim]
    const float* __restrict__ g,    // [B, T, H_v]
    const float* __restrict__ beta, // [B, T, H_v]
    float* __restrict__ ssm_state,  // [B, H_v, 128, 128]
    float* __restrict__ y_out,      // [B, T, H_v, 128]
    int B, int T_len, int H_k, int H_v
) {
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int K_PER_TH = 32;

    const int pid = static_cast<int>(blockIdx.x);
    if (pid >= B * H_v) return;
    const int b = pid / H_v;
    const int hv = pid - b * H_v;
    const int groups = H_v / H_k;
    const int hk = hv / groups;

    const int tid = threadIdx.x;     // 0..511
    const int kq = tid >> 7;         // 0..3
    const int vi = tid & 127;        // 0..127
    const int k_base = kq * K_PER_TH;

    const size_t key_dim = static_cast<size_t>(H_k) * DK;
    const size_t val_dim = static_cast<size_t>(H_v) * DV;
    const size_t conv_dim = 2 * key_dim + val_dim;

    __shared__ float s_q[DK];
    __shared__ float s_k[DK];
    __shared__ float s_v[DV];
    __shared__ float s_red[4][DV];
    __shared__ float s_qnorm[4];
    __shared__ float s_knorm[4];

    // Load S[k_base..k_base+31, vi] into registers ONCE
    float* s_ptr = ssm_state + (static_cast<size_t>(b) * H_v + hv) * (DK * DV);
    float s_reg[K_PER_TH];
    #pragma unroll
    for (int i = 0; i < K_PER_TH; ++i) {
        s_reg[i] = s_ptr[static_cast<size_t>(k_base + i) * DV + vi];
    }

    for (int t = 0; t < T_len; ++t) {
        const size_t tok_off = (static_cast<size_t>(b) * T_len + t) * conv_dim;
        const T* q_src = qkv_act + tok_off + static_cast<size_t>(hk) * DK;
        const T* k_src = qkv_act + tok_off + key_dim + static_cast<size_t>(hk) * DK;
        const T* v_src = qkv_act + tok_off + 2 * key_dim + static_cast<size_t>(hv) * DV;

        // Cooperative load + L2 norm of q, k, and load of v
        if (tid < DK) {
            float qv = load_f32(&q_src[tid]);
            float qsq = warp_sum(qv * qv);
            if ((tid & 31) == 0) s_qnorm[tid >> 5] = qsq;
            s_q[tid] = qv;
        } else if (tid < 2 * DK) {
            int d = tid - DK;
            float kv = load_f32(&k_src[d]);
            float ksq = warp_sum(kv * kv);
            if ((d & 31) == 0) s_knorm[d >> 5] = ksq;
            s_k[d] = kv;
        } else if (tid < 3 * DK) {
            int d = tid - 2 * DK;
            s_v[d] = load_f32(&v_src[d]);
        }
        __syncthreads();

        if (tid < DK) {
            float q_tot = s_qnorm[0] + s_qnorm[1] + s_qnorm[2] + s_qnorm[3];
            s_q[tid] *= rsqrtf(q_tot + 1e-6f) * kInvSqrt128;
        } else if (tid < 2 * DK) {
            int d = tid - DK;
            float k_tot = s_knorm[0] + s_knorm[1] + s_knorm[2] + s_knorm[3];
            s_k[d] *= rsqrtf(k_tot + 1e-6f);
        }
        __syncthreads();

        const size_t gb_idx = (static_cast<size_t>(b) * T_len + t) * H_v + hv;
        const float decay = expf(g[gb_idx]);
        const float bt = beta[gb_idx];

        // 1) Decay S and compute partial kv_mem = sum_k S[k, v] * k[k]
        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < K_PER_TH; ++i) {
            float sv = s_reg[i] * decay;
            s_reg[i] = sv;
            kv_part = fmaf(sv, s_k[k_base + i], kv_part);
        }
        s_red[kq][vi] = kv_part;
        __syncthreads();

        const float kv_mem = (s_red[0][vi] + s_red[1][vi]) + (s_red[2][vi] + s_red[3][vi]);
        const float delta = (s_v[vi] - kv_mem) * bt;
        __syncthreads(); // Protect s_red reads across all warps before reusing s_red for y_part!

        // 2) Delta update S += k * delta^T and compute partial y = sum_k S[k, v] * q[k]
        float y_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < K_PER_TH; ++i) {
            float sv = fmaf(s_k[k_base + i], delta, s_reg[i]);
            s_reg[i] = sv;
            y_part = fmaf(sv, s_q[k_base + i], y_part);
        }
        s_red[kq][vi] = y_part;
        __syncthreads();

        if (kq == 0) {
            const float y_val = (s_red[0][vi] + s_red[1][vi]) + (s_red[2][vi] + s_red[3][vi]);
            y_out[((static_cast<size_t>(b) * T_len + t) * H_v + hv) * DV + vi] = y_val;
        }
        __syncthreads();
    }

    // Store final S back to global memory ONCE
    #pragma unroll
    for (int i = 0; i < K_PER_TH; ++i) {
        s_ptr[static_cast<size_t>(k_base + i) * DV + vi] = s_reg[i];
    }
}


} // namespace

cudaError_t ops_deltanet_gates(
    const void* a_proj, const void* b_proj,
    const float* A_log, const float* dt_bias,
    float* g_out, float* beta_out,
    int M, int H_v, int dtype, cudaStream_t stream
) {
    if (M == 0) return cudaSuccess;
    if (!a_proj || !b_proj || !A_log || !dt_bias || !g_out || !beta_out || M < 0 || H_v <= 0) {
        return cudaErrorInvalidValue;
    }
    size_t total = static_cast<size_t>(M) * H_v;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        deltanet_gates_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a_proj), static_cast<const __nv_bfloat16*>(b_proj),
            A_log, dt_bias, g_out, beta_out, M, H_v);
    } else if (dtype == DTYPE_FP16) {
        deltanet_gates_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(a_proj), static_cast<const __half*>(b_proj),
            A_log, dt_bias, g_out, beta_out, M, H_v);
    } else if (dtype == DTYPE_FP32) {
        deltanet_gates_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(a_proj), static_cast<const float*>(b_proj),
            A_log, dt_bias, g_out, beta_out, M, H_v);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_causal_conv1d_step_silu(
    const void* qkv_in, int row_stride, const void* weight,
    void* conv_state, void* qkv_out, int B, int C, int dtype, cudaStream_t stream
) {
    if (B == 0) return cudaSuccess;
    if (!qkv_in || !weight || !conv_state || !qkv_out || B < 0 || C <= 0 || row_stride < C) {
        return cudaErrorInvalidValue;
    }
    size_t total = static_cast<size_t>(B) * C;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        causal_conv1d_step_silu_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_in), row_stride, static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(conv_state), static_cast<__nv_bfloat16*>(qkv_out), B, C);
    } else if (dtype == DTYPE_FP16) {
        causal_conv1d_step_silu_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(qkv_in), row_stride, static_cast<const __half*>(weight),
            static_cast<__half*>(conv_state), static_cast<__half*>(qkv_out), B, C);
    } else if (dtype == DTYPE_FP32) {
        causal_conv1d_step_silu_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(qkv_in), row_stride, static_cast<const float*>(weight),
            static_cast<float*>(conv_state), static_cast<float*>(qkv_out), B, C);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_causal_conv1d_prefill_silu(
    const void* qkv_in, int row_stride, const void* weight,
    void* conv_state, void* qkv_out, int B, int T, int C, int dtype, cudaStream_t stream
) {
    if (B == 0 || T == 0) return cudaSuccess;
    if (!qkv_in || !weight || !conv_state || !qkv_out || B < 0 || T < 0 || C <= 0 || row_stride < C) {
        return cudaErrorInvalidValue;
    }
    size_t total = static_cast<size_t>(B) * C;
    int blocks = static_cast<int>((total + 255) / 256);
    if (dtype == DTYPE_BF16) {
        causal_conv1d_prefill_silu_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_in), row_stride, static_cast<const __nv_bfloat16*>(weight),
            static_cast<__nv_bfloat16*>(conv_state), static_cast<__nv_bfloat16*>(qkv_out), B, T, C);
    } else if (dtype == DTYPE_FP16) {
        causal_conv1d_prefill_silu_kernel<__half><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(qkv_in), row_stride, static_cast<const __half*>(weight),
            static_cast<__half*>(conv_state), static_cast<__half*>(qkv_out), B, T, C);
    } else if (dtype == DTYPE_FP32) {
        causal_conv1d_prefill_silu_kernel<float><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(qkv_in), row_stride, static_cast<const float*>(weight),
            static_cast<float*>(conv_state), static_cast<float*>(qkv_out), B, T, C);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t ops_deltanet_recurrent(
    const void* qkv_act, const float* g, const float* beta,
    float* ssm_state, float* y_out,
    int B, int T, int H_k, int H_v, int D_k, int D_v,
    int dtype, cudaStream_t stream
) {
    if (B == 0 || T == 0) return cudaSuccess;
    if (!qkv_act || !g || !beta || !ssm_state || !y_out ||
        B < 0 || T < 0 || H_k <= 0 || H_v <= 0 || (H_v % H_k) != 0 || D_k != 128 || D_v != 128) {
        return cudaErrorInvalidValue;
    }
    int blocks = B * H_v;
    if (dtype == DTYPE_BF16) {
        deltanet_recurrent_128_kernel<__nv_bfloat16><<<blocks, 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_act), g, beta, ssm_state, y_out, B, T, H_k, H_v);
    } else if (dtype == DTYPE_FP16) {
        deltanet_recurrent_128_kernel<__half><<<blocks, 512, 0, stream>>>(
            static_cast<const __half*>(qkv_act), g, beta, ssm_state, y_out, B, T, H_k, H_v);
    } else if (dtype == DTYPE_FP32) {
        deltanet_recurrent_128_kernel<float><<<blocks, 512, 0, stream>>>(
            static_cast<const float*>(qkv_act), g, beta, ssm_state, y_out, B, T, H_k, H_v);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}


} // namespace say_a::fitq2
