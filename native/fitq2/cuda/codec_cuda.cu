// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure-CUDA Primitives for Drama 3 Modded-DAC Audio Codec (Zero cuDNN, Zero cuBLAS, Zero PyTorch).

#include "say_a/codec_ops.h"
#include "fp_helpers.cuh"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace say_a::fitq2 {
namespace {

using gpu_detail::load_f32;
using gpu_detail::store_f32;

template <typename T>
__device__ __forceinline__ T zero_t() {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16(0.0f);
    else if constexpr (std::is_same_v<T, __half>) return __float2half(0.0f);
    else return static_cast<T>(0.0f);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += gpu_shfl_xor_32(v, off);
    }
    return v;
}

// ===========================================================================
// 1. im2col for 1D Causal Conv (with optional streaming left history)
// ===========================================================================
template <typename T>
__global__ void codec_im2col_1d_kernel(
    const T* __restrict__ x,
    const T* __restrict__ hist,
    T* __restrict__ col,
    int T_in,
    int C_in,
    int K_sz,
    int stride,
    int dilation,
    int left_pad,
    int t_out_start,
    int M_slab
) {
    const int64_t KC = static_cast<int64_t>(K_sz) * C_in;
    const int64_t total = static_cast<int64_t>(M_slab) * KC;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int m = static_cast<int>(idx / KC);
        const int rem = static_cast<int>(idx - static_cast<int64_t>(m) * KC);
        const int kp = rem / C_in;
        const int c = rem - kp * C_in;
        const int t_out = t_out_start + m;
        const int t_in = t_out * stride + kp * dilation - left_pad;
        T v = zero_t<T>();
        if (t_in < 0) {
            const int h_idx = left_pad + t_in;
            if (hist != nullptr && h_idx >= 0 && h_idx < left_pad) {
                v = hist[static_cast<int64_t>(h_idx) * C_in + c];
            }
        } else if (t_in < T_in) {
            v = x[static_cast<int64_t>(t_in) * C_in + c];
        }
        col[idx] = v;
    }
}

// ===========================================================================
// 2. Causal history shift / update
// ===========================================================================
template <typename T>
__global__ void codec_update_hist_1d_kernel(
    const T* __restrict__ old_hist,
    const T* __restrict__ x,
    T* __restrict__ new_hist,
    int hist_len,
    int T_in,
    int C
) {
    const int64_t total = static_cast<int64_t>(hist_len) * C;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int j = static_cast<int>(idx / C);
        const int c = static_cast<int>(idx - static_cast<int64_t>(j) * C);
        T v;
        if (T_in >= hist_len) {
            v = x[static_cast<int64_t>(T_in - hist_len + j) * C + c];
        } else {
            const int keep = hist_len - T_in;
            if (j < keep) {
                v = old_hist[static_cast<int64_t>(j + T_in) * C + c];
            } else {
                v = x[static_cast<int64_t>(j - keep) * C + c];
            }
        }
        new_hist[idx] = v;
    }
}

// ===========================================================================
// 3. Causal ConvTranspose1d (k=2*s, s=s) overlap-add (zero atomics!)
// ===========================================================================
template <typename T>
__global__ void codec_tconv_overlap_add_kernel(
    const T* __restrict__ col,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int T_in,
    int stride,
    int C_out
) {
    const int64_t T_out = static_cast<int64_t>(T_in) * stride;
    const int64_t total = T_out * C_out;
    const int64_t col_stride = static_cast<int64_t>(2 * stride) * C_out;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int64_t t_out = idx / C_out;
        const int c = static_cast<int>(idx - t_out * C_out);
        const int64_t t_in = t_out / stride;
        const int r = static_cast<int>(t_out - t_in * stride);
        const float v0 = load_f32(&col[t_in * col_stride + static_cast<int64_t>(stride + r) * C_out + c]);
        const float v1 = load_f32(&col[(t_in + 1) * col_stride + static_cast<int64_t>(r) * C_out + c]);
        const float b = (bias != nullptr) ? load_f32(&bias[c]) : 0.0f;
        store_f32(&y[idx], v0 + v1 + b);
    }
}

// ===========================================================================
// 4. Causal depthwise Conv1d (groups == C, stride == 1, dilation == 1)
// ===========================================================================
template <typename T>
__global__ void codec_dwconv1d_causal_kernel(
    const T* __restrict__ x,
    const T* __restrict__ hist,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ y,
    int T_len,
    int C,
    int K_sz
) {
    const int left_pad = K_sz - 1;
    const int64_t total = static_cast<int64_t>(T_len) * C;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int t = static_cast<int>(idx / C);
        const int c = static_cast<int>(idx - static_cast<int64_t>(t) * C);
        float acc = (bias != nullptr) ? load_f32(&bias[c]) : 0.0f;
        const T* w_c = weight + static_cast<int64_t>(c) * K_sz;
        for (int kp = 0; kp < K_sz; ++kp) {
            const int t_in = t + kp - left_pad;
            float xv = 0.0f;
            if (t_in < 0) {
                if (hist != nullptr) {
                    xv = load_f32(&hist[static_cast<int64_t>(left_pad + t_in) * C + c]);
                }
            } else {
                xv = load_f32(&x[static_cast<int64_t>(t_in) * C + c]);
            }
            acc = fmaf(xv, load_f32(&w_c[kp]), acc);
        }
        store_f32(&y[idx], acc);
    }
}

// ===========================================================================
// 5. Snake1d (ALWAYS FP32 alpha & FP32 math!)
// ===========================================================================
template <typename T>
__global__ void codec_snake1d_kernel(
    const T* x,
    const float* __restrict__ alpha,
    T* y,
    int T_len,
    int C
) {
    const int64_t total = static_cast<int64_t>(T_len) * C;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += grid_stride) {
        const int c = static_cast<int>(idx % C);
        const float xf = load_f32(&x[idx]);
        const float a = alpha[c];
        const float s = sinf(a * xf);
        const float out = xf + (s * s) / (a + 1e-9f);
        store_f32(&y[idx], out);
    }
}

// ===========================================================================
// 6. LayerNorm (ConvNeXt) & Ordinary RMSNorm (CodecTransformer) — FP32 weights
// ===========================================================================
template <typename T>
__global__ void codec_layernorm_1d_kernel(
    const T* x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    T* y,
    int T_len,
    int C,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const T* x_row = x + static_cast<int64_t>(t) * C;
    T* y_row = y + static_cast<int64_t>(t) * C;

    __shared__ float smem_sum[32];
    __shared__ float smem_sq[32];

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        const float v = load_f32(&x_row[c]);
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        smem_sum[wid] = sum;
        smem_sq[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float s = (lane < nwarps) ? smem_sum[lane] : 0.0f;
        float sq = (lane < nwarps) ? smem_sq[lane] : 0.0f;
        s = warp_reduce_sum(s);
        sq = warp_reduce_sum(sq);
        if (lane == 0) {
            const float mean = s / static_cast<float>(C);
            const float var = fmaxf(0.0f, sq / static_cast<float>(C) - mean * mean);
            smem_sum[0] = mean;
            smem_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = smem_sum[0];
    const float inv_std = smem_sq[0];
    for (int c = tid; c < C; c += blockDim.x) {
        const float v = load_f32(&x_row[c]);
        const float nrm = (v - mean) * inv_std;
        const float out = nrm * weight[c] + bias[c];
        store_f32(&y_row[c], out);
    }
}

template <typename T>
__global__ void codec_rmsnorm_f32w_kernel(
    const T* __restrict__ x,
    const float* __restrict__ weight,
    T* __restrict__ y,
    int T_len,
    int D,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    const T* x_row = x + static_cast<int64_t>(t) * D;
    T* y_row = y + static_cast<int64_t>(t) * D;

    __shared__ float smem[32];

    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = load_f32(&x_row[d]);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < nwarps) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) {
            smem[0] = rsqrtf(s / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();

    const float inv = smem[0];
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = load_f32(&x_row[d]);
        store_f32(&y_row[d], v * inv * weight[d]);
    }
}

// ===========================================================================
// 7. Elementwise: GELU, LayerScale residual add, Tanh -> F32, Sub, Cast
// ===========================================================================
template <typename T>
__global__ void codec_gelu_exact_kernel(const T* x, T* y, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = load_f32(&x[i]);
        const float out = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
        store_f32(&y[i], out);
    }
}

template <typename T>
__global__ void codec_layerscale_res_add_kernel(
    const T* res,
    const T* __restrict__ x,
    const float* __restrict__ gamma,
    T* out,
    int T_len,
    int C
) {
    const int64_t total = static_cast<int64_t>(T_len) * C;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int c = static_cast<int>(idx % C);
        const float v = load_f32(&res[idx]) + load_f32(&x[idx]) * gamma[c];
        store_f32(&out[idx], v);
    }
}

template <typename T>
__global__ void codec_tanh_f32_kernel(const T* __restrict__ x, float* __restrict__ out, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = tanhf(load_f32(&x[i]));
    }
}

__global__ void codec_sub_f32_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        a[i] -= b[i];
    }
}

template <typename SrcT, typename DstT>
__global__ void codec_cast_kernel(const SrcT* __restrict__ src, DstT* __restrict__ dst, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        store_f32(&dst[i], load_f32(&src[i]));
    }
}

// ===========================================================================
// 8. CodecTransformer QKV Split + BF16-Rounded Pairwise RoPE
// ===========================================================================
template <typename T>
__global__ void codec_qkv_rope_split_kernel(
    const T* __restrict__ qkv,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    int T_len,
    int H,
    int D_h,
    int64_t offset,
    float rope_base
) {
    const int half = D_h >> 1;
    const int D = H * D_h;
    const int64_t total_pairs = static_cast<int64_t>(T_len) * H * half;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs;
         idx += stride) {
        const int pair_i = static_cast<int>(idx % half);
        const int64_t th = idx / half;
        const int h = static_cast<int>(th % H);
        const int t = static_cast<int>(th / H);

        const float inv_freq = 1.0f / powf(rope_base, static_cast<float>(2 * pair_i) / static_cast<float>(D_h));
        const float angle = static_cast<float>(offset + t) * inv_freq;
        // Exact match to PyTorch `_build_codec_rope`: .cos().to(bfloat16).to(dtype)
        T cos_t, sin_t;
        store_f32(&cos_t, __bfloat162float(__float2bfloat16(cosf(angle))));
        store_f32(&sin_t, __bfloat162float(__float2bfloat16(sinf(angle))));
        const float c = load_f32(&cos_t);
        const float s = load_f32(&sin_t);

        const int64_t qkv_base = static_cast<int64_t>(t) * (3 * D);
        const int hd = h * D_h + 2 * pair_i;
        const int64_t out_idx = static_cast<int64_t>(t) * D + hd;

        const float q0 = load_f32(&qkv[qkv_base + hd]);
        const float q1 = load_f32(&qkv[qkv_base + hd + 1]);
        store_f32(&q_out[out_idx],     q0 * c - q1 * s);
        store_f32(&q_out[out_idx + 1], q0 * s + q1 * c);

        const float k0 = load_f32(&qkv[qkv_base + D + hd]);
        const float k1 = load_f32(&qkv[qkv_base + D + hd + 1]);
        store_f32(&k_out[out_idx],     k0 * c - k1 * s);
        store_f32(&k_out[out_idx + 1], k0 * s + k1 * c);

        v_out[out_idx]     = qkv[qkv_base + 2 * D + hd];
        v_out[out_idx + 1] = qkv[qkv_base + 2 * D + hd + 1];
    }
}

// ===========================================================================
// 9. Causal Sliding-Window Attention (D_h == 64, 1 warp per (t, h), FP32 online softmax)
// ===========================================================================
template <typename T>
__global__ void codec_sliding_window_attn_d64_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_hist,
    const T* __restrict__ v_hist,
    const T* __restrict__ k_new,
    const T* __restrict__ v_new,
    T* __restrict__ out,
    int T_len,
    int H,
    int hist_len,
    int valid_hist,
    int64_t offset,
    int window_size
) {
    const int warp_id = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp_id >= T_len * H) return;

    const int t = warp_id / H;
    const int h = warp_id - t * H;
    const int D = H * 64;
    const int h_off = h * 64;

    const T* q_ptr = q + static_cast<int64_t>(t) * D + h_off;
    const float q0 = load_f32(&q_ptr[lane]);
    const float q1 = load_f32(&q_ptr[lane + 32]);

    const int64_t q_pos = offset + t;
    int64_t k_min = offset - valid_hist;
    if (k_min < 0) k_min = 0;
    if (window_size > 0) {
        const int64_t win_lo = q_pos - (window_size - 1);
        if (win_lo > k_min) k_min = win_lo;
    }
    const int64_t k_max = q_pos;

    constexpr float kScale = 0.125f; // 1 / sqrt(64)
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int64_t k_pos = k_min; k_pos <= k_max; ++k_pos) {
        const T* kp;
        const T* vp;
        if (k_pos < offset) {
            const int64_t slot = static_cast<int64_t>(hist_len) - (offset - k_pos);
            kp = k_hist + slot * D + h_off;
            vp = v_hist + slot * D + h_off;
        } else {
            const int64_t slot = k_pos - offset;
            kp = k_new + slot * D + h_off;
            vp = v_new + slot * D + h_off;
        }
        const float k0 = load_f32(&kp[lane]);
        const float k1 = load_f32(&kp[lane + 32]);
        float score = warp_reduce_sum(fmaf(q0, k0, q1 * k1)) * kScale;

        const float new_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_m);
        const float p = expf(score - new_m);

        const float v0 = load_f32(&vp[lane]);
        const float v1 = load_f32(&vp[lane + 32]);

        acc0 = fmaf(p, v0, acc0 * alpha);
        acc1 = fmaf(p, v1, acc1 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    T* o_ptr = out + static_cast<int64_t>(t) * D + h_off;
    store_f32(&o_ptr[lane],      acc0 * inv_l);
    store_f32(&o_ptr[lane + 32], acc1 * inv_l);
}

// ===========================================================================
// 10. RVQ Encode Argmax & Decode Gather
// ===========================================================================
__global__ void codec_rvq_encode_argmax_kernel(
    const float* __restrict__ z_e,
    const float* __restrict__ cb_norm,
    const float* __restrict__ cb_raw,
    int32_t* __restrict__ codes_out,
    float* __restrict__ emb_out,
    int T_len,
    int V
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float zn[8];
    __shared__ float smem_val[32];
    __shared__ int smem_idx[32];

    if (tid == 0) {
        const float* zp = z_e + static_cast<int64_t>(t) * 8;
        float sq = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) sq = fmaf(zp[d], zp[d], sq);
        const float denom = fmaxf(sqrtf(sq), 1e-12f);
        const float inv = 1.0f / denom;
        #pragma unroll
        for (int d = 0; d < 8; ++d) zn[d] = zp[d] * inv;
    }
    __syncthreads();

    float best_val = -1e30f;
    int best_idx = 0;
    for (int v = tid; v < V; v += blockDim.x) {
        const float* cp = cb_norm + static_cast<int64_t>(v) * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) dot = fmaf(zn[d], cp[d], dot);
        if (dot > best_val || (dot == best_val && v < best_idx)) {
            best_val = dot;
            best_idx = v;
        }
    }

    // Warp reduce argmax
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = gpu_shfl_xor_32(best_val, off);
        const int oi = gpu_shfl_xor_32(best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0) {
        smem_val[wid] = best_val;
        smem_idx[wid] = best_idx;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < nwarps) ? smem_val[lane] : -1e30f;
        int bi = (lane < nwarps) ? smem_idx[lane] : V;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = gpu_shfl_xor_32(bv, off);
            const int oi = gpu_shfl_xor_32(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            smem_idx[0] = bi;
            codes_out[t] = static_cast<int32_t>(bi);
        }
    }
    __syncthreads();

    if (tid < 8) {
        const int chosen = smem_idx[0];
        emb_out[static_cast<int64_t>(t) * 8 + tid] = cb_raw[static_cast<int64_t>(chosen) * 8 + tid];
    }
}

template <typename T>
__global__ void codec_rvq_decode_gather_kernel(
    const int32_t* __restrict__ codes,
    const T* __restrict__ cb,
    T* __restrict__ emb_out,
    int T_len,
    int V
) {
    const int64_t total = static_cast<int64_t>(T_len) * 8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int t = static_cast<int>(idx >> 3);
        const int d = static_cast<int>(idx & 7);
        int c = static_cast<int>(codes[t]);
        if (c < 0) c = 0;
        if (c >= V) c = V - 1;
        emb_out[idx] = cb[static_cast<int64_t>(c) * 8 + d];
    }
}

int clamp_blocks(int64_t total, int threads = 256) {
    if (total <= 0) return 0;
    const int64_t b = (total + threads - 1) / threads;
    return static_cast<int>(b > 65535 ? 65535 : b);
}

#define DISPATCH_CODEC_DTYPE(DTYPE, ...)                                        \
    do {                                                                        \
        if ((DTYPE) == DTYPE_FP16) {                                            \
            using T = __half;                                                   \
            __VA_ARGS__                                                         \
        } else if ((DTYPE) == DTYPE_BF16) {                                     \
            using T = __nv_bfloat16;                                            \
            __VA_ARGS__                                                         \
        } else if ((DTYPE) == DTYPE_FP32) {                                     \
            using T = float;                                                    \
            __VA_ARGS__                                                         \
        } else {                                                                \
            return cudaErrorInvalidValue;                                       \
        }                                                                       \
    } while (0)

} // namespace

cudaError_t codec_im2col_1d(
    const void* x,
    const void* hist,
    void* col,
    int T_in,
    int C_in,
    int K_sz,
    int stride,
    int dilation,
    int left_pad,
    int t_out_start,
    int M_slab,
    int dtype,
    cudaStream_t stream
) {
    if (M_slab <= 0) return cudaSuccess;
    const int64_t total = static_cast<int64_t>(M_slab) * K_sz * C_in;
    const int blocks = clamp_blocks(total, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_im2col_1d_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(x), static_cast<const T*>(hist), static_cast<T*>(col),
            T_in, C_in, K_sz, stride, dilation, left_pad, t_out_start, M_slab);
    });
    return cudaGetLastError();
}

cudaError_t codec_update_hist_1d(
    const void* old_hist,
    const void* x,
    void* new_hist,
    int hist_len,
    int T_in,
    int C,
    int dtype,
    cudaStream_t stream
) {
    if (hist_len <= 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(hist_len) * C, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_update_hist_1d_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(old_hist), static_cast<const T*>(x), static_cast<T*>(new_hist),
            hist_len, T_in, C);
    });
    return cudaGetLastError();
}

cudaError_t codec_tconv_overlap_add(
    const void* col,
    const void* bias,
    void* y,
    int T_in,
    int stride,
    int C_out,
    int dtype,
    cudaStream_t stream
) {
    if (T_in <= 0) return cudaSuccess;
    const int64_t total = static_cast<int64_t>(T_in) * stride * C_out;
    const int blocks = clamp_blocks(total, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_tconv_overlap_add_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(col), static_cast<const T*>(bias), static_cast<T*>(y),
            T_in, stride, C_out);
    });
    return cudaGetLastError();
}

cudaError_t codec_dwconv1d_causal(
    const void* x,
    const void* hist,
    const void* weight,
    const void* bias,
    void* y,
    int T_len,
    int C,
    int K_sz,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(T_len) * C, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_dwconv1d_causal_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(x), static_cast<const T*>(hist),
            static_cast<const T*>(weight), static_cast<const T*>(bias), static_cast<T*>(y),
            T_len, C, K_sz);
    });
    return cudaGetLastError();
}

cudaError_t codec_snake1d(
    const void* x,
    const float* alpha_f32,
    void* y,
    int T_len,
    int C,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(T_len) * C, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_snake1d_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(x), alpha_f32, static_cast<T*>(y), T_len, C);
    });
    return cudaGetLastError();
}

cudaError_t codec_layernorm_1d(
    const void* x,
    const float* weight_f32,
    const float* bias_f32,
    void* y,
    int T_len,
    int C,
    float eps,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_layernorm_1d_kernel<T><<<T_len, 256, 0, stream>>>(
            static_cast<const T*>(x), weight_f32, bias_f32, static_cast<T*>(y), T_len, C, eps);
    });
    return cudaGetLastError();
}

cudaError_t codec_rmsnorm_f32w(
    const void* x,
    const float* weight_f32,
    void* y,
    int T_len,
    int D,
    float eps,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_rmsnorm_f32w_kernel<T><<<T_len, 256, 0, stream>>>(
            static_cast<const T*>(x), weight_f32, static_cast<T*>(y), T_len, D, eps);
    });
    return cudaGetLastError();
}

cudaError_t codec_gelu_exact(
    const void* x,
    void* y,
    size_t n,
    int dtype,
    cudaStream_t stream
) {
    if (n == 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(n), 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_gelu_exact_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(x), static_cast<T*>(y), n);
    });
    return cudaGetLastError();
}

cudaError_t codec_layerscale_res_add(
    const void* res,
    const void* x,
    const float* gamma_f32,
    void* out,
    int T_len,
    int C,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(T_len) * C, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_layerscale_res_add_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(res), static_cast<const T*>(x), gamma_f32, static_cast<T*>(out), T_len, C);
    });
    return cudaGetLastError();
}

cudaError_t codec_tanh_f32(
    const void* x,
    float* out_f32,
    size_t n,
    int dtype,
    cudaStream_t stream
) {
    if (n == 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(n), 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_tanh_f32_kernel<T><<<blocks, 256, 0, stream>>>(static_cast<const T*>(x), out_f32, n);
    });
    return cudaGetLastError();
}

cudaError_t codec_qkv_rope_split(
    const void* qkv,
    void* q_out,
    void* k_out,
    void* v_out,
    int T_len,
    int H,
    int D_h,
    int64_t offset,
    float rope_base,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    const int64_t total_pairs = static_cast<int64_t>(T_len) * H * (D_h >> 1);
    const int blocks = clamp_blocks(total_pairs, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_qkv_rope_split_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(qkv), static_cast<T*>(q_out),
            static_cast<T*>(k_out), static_cast<T*>(v_out),
            T_len, H, D_h, offset, rope_base);
    });
    return cudaGetLastError();
}

cudaError_t codec_sliding_window_attn(
    const void* q,
    const void* k_hist,
    const void* v_hist,
    const void* k_new,
    const void* v_new,
    void* out,
    int T_len,
    int H,
    int D_h,
    int hist_len,
    int valid_hist,
    int64_t offset,
    int window_size,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    if (D_h != 64) return cudaErrorInvalidValue;
    const int total_warps = T_len * H;
    constexpr int warps_per_cta = 4;
    const int blocks = (total_warps + warps_per_cta - 1) / warps_per_cta;
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_sliding_window_attn_d64_kernel<T><<<blocks, warps_per_cta * 32, 0, stream>>>(
            static_cast<const T*>(q), static_cast<const T*>(k_hist), static_cast<const T*>(v_hist),
            static_cast<const T*>(k_new), static_cast<const T*>(v_new), static_cast<T*>(out),
            T_len, H, hist_len, valid_hist, offset, window_size);
    });
    return cudaGetLastError();
}

cudaError_t codec_rvq_encode_argmax(
    const float* z_e,
    const float* cb_norm,
    const float* cb_raw,
    int32_t* codes_out,
    float* emb_out,
    int T_len,
    int V,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    codec_rvq_encode_argmax_kernel<<<T_len, 256, 0, stream>>>(z_e, cb_norm, cb_raw, codes_out, emb_out, T_len, V);
    return cudaGetLastError();
}

cudaError_t codec_rvq_decode_gather(
    const int32_t* codes,
    const void* cb,
    void* emb_out,
    int T_len,
    int V,
    int dtype,
    cudaStream_t stream
) {
    if (T_len <= 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(T_len) * 8, 256);
    DISPATCH_CODEC_DTYPE(dtype, {
        codec_rvq_decode_gather_kernel<T><<<blocks, 256, 0, stream>>>(
            codes, static_cast<const T*>(cb), static_cast<T*>(emb_out), T_len, V);
    });
    return cudaGetLastError();
}

cudaError_t codec_sub_f32_inplace(float* a, const float* b, size_t n, cudaStream_t stream) {
    if (n == 0) return cudaSuccess;
    const int blocks = clamp_blocks(static_cast<int64_t>(n), 256);
    codec_sub_f32_inplace_kernel<<<blocks, 256, 0, stream>>>(a, b, n);
    return cudaGetLastError();
}

cudaError_t codec_cast_buffer(
    const void* src,
    void* dst,
    size_t n,
    int src_dtype,
    int dst_dtype,
    cudaStream_t stream
) {
    if (n == 0) return cudaSuccess;
    if (src_dtype == dst_dtype) {
        const size_t elem = (src_dtype == DTYPE_FP32) ? 4 : 2;
        return cudaMemcpyAsync(dst, src, n * elem, cudaMemcpyDeviceToDevice, stream);
    }
    const int blocks = clamp_blocks(static_cast<int64_t>(n), 256);
    if (src_dtype == DTYPE_FP32 && dst_dtype == DTYPE_FP16) {
        codec_cast_kernel<float, __half><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(src), static_cast<__half*>(dst), n);
    } else if (src_dtype == DTYPE_FP32 && dst_dtype == DTYPE_BF16) {
        codec_cast_kernel<float, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const float*>(src), static_cast<__nv_bfloat16*>(dst), n);
    } else if (src_dtype == DTYPE_FP16 && dst_dtype == DTYPE_FP32) {
        codec_cast_kernel<__half, float><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(src), static_cast<float*>(dst), n);
    } else if (src_dtype == DTYPE_BF16 && dst_dtype == DTYPE_FP32) {
        codec_cast_kernel<__nv_bfloat16, float><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<float*>(dst), n);
    } else if (src_dtype == DTYPE_FP16 && dst_dtype == DTYPE_BF16) {
        codec_cast_kernel<__half, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(src), static_cast<__nv_bfloat16*>(dst), n);
    } else if (src_dtype == DTYPE_BF16 && dst_dtype == DTYPE_FP16) {
        codec_cast_kernel<__nv_bfloat16, __half><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), n);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace say_a::fitq2
