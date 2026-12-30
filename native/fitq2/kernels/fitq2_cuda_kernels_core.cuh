// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// FITQ 2.0 Standalone CUDA / AMD HIP C++ Kernel Core (Zero PyTorch / Zero BLAS dependencies).
// Single-source GPU kernels for the standalone C++20 engine (`native/fitq2/`).
#pragma once

#if defined(__HIPCC__) || defined(SAY_A_USE_HIP)
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "fitq2_decode.cuh"

namespace fitq2_kernels {

#if defined(__HIPCC__) || defined(SAY_A_USE_HIP)
using bf16_t       = __hip_bfloat16;
using bf162_t      = __hip_bfloat162;
using gpu_stream_t = hipStream_t;
#else
using bf16_t       = __nv_bfloat16;
using bf162_t      = __nv_bfloat162;
using gpu_stream_t = cudaStream_t;
#endif

static constexpr float INV_SQRT_128 = 0.08838834764831844f; // 1.0f / sqrtf(128.0f) = 0x3DB504F3

// ============================================================================
// Device Primitives (Unified CUDA + AMD HIP RDNA2/3/4 & CDNA2/3)
// ============================================================================

template<typename T>
__device__ __forceinline__ T load_ro(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__) || defined(SAY_A_USE_HIP)
    return *p;
#else
    return __ldg(p);
#endif
}

template<typename T>
__device__ __forceinline__ T shfl_xor_32(T v, int d) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__) || defined(SAY_A_USE_HIP)
    return __shfl_xor(v, d, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, d);
#endif
}

template<typename T>
__device__ __forceinline__ T shfl_xor_8(T v, int d) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__) || defined(SAY_A_USE_HIP)
    return __shfl_xor(v, d, 8);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, d);
#endif
}

// Explicit wave-local LDS memory ordering barrier for tile staging in sm_w[4][2*W].
// Every call site uses 128 threads/CTA (4 logical 32-lane warps) where each warp `wid = tid >> 5`
// exclusively reads/writes its own `sm_w[wid]`. On AMDGPU (both Wave32 RDNA and Wave64 CDNA),
// all 32 lanes of `wid` execute in lockstep inside one hardware wavefront with an in-order LDS
// queue, so a wave scheduling barrier + signal fence preserves exact ds_store -> ds_load ordering
// without stalling sibling waves on a full-CTA `s_barrier`.
__device__ __forceinline__ void tile_sync() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_wave_barrier();
    __atomic_signal_fence(__ATOMIC_ACQ_REL);
#elif defined(__HIPCC__) || defined(SAY_A_USE_HIP)
    __syncthreads();
#else
    __syncwarp(0xFFFFFFFFu);
#endif
}

__device__ __forceinline__ float load_in_f32(const void* src, size_t idx, int in_dtype) {
    if (in_dtype == 0) {
        return __bfloat162float(reinterpret_cast<const bf16_t*>(src)[idx]);
    } else if (in_dtype == 1) {
        return __half2float(reinterpret_cast<const __half*>(src)[idx]);
    } else {
        return reinterpret_cast<const float*>(src)[idx];
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ __half f32_to_f16_safe_rn(float x) {
    if (isnan(x)) return __float2half_rn(x);
    return __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, x)));
}

__device__ __forceinline__ void store_out_val(void* dst, size_t idx, float val, int out_dtype) {
    if (out_dtype == 0) {
        reinterpret_cast<uint16_t*>(dst)[idx] = f32_to_bf16_rn(val);
    } else if (out_dtype == 1) {
        reinterpret_cast<uint16_t*>(dst)[idx] = __half_as_ushort(f32_to_f16_safe_rn(val));
    } else {
        reinterpret_cast<float*>(dst)[idx] = val;
    }
}

__device__ __forceinline__ float round_and_opt_store_val(void* y_opt, size_t idx, float val, int dtype) {
    if (dtype == 0) {
        const uint16_t bits = f32_to_bf16_rn(val);
        if (y_opt) reinterpret_cast<uint16_t*>(y_opt)[idx] = bits;
        return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    } else if (dtype == 1) {
        const __half h = f32_to_f16_safe_rn(val);
        if (y_opt) reinterpret_cast<uint16_t*>(y_opt)[idx] = __half_as_ushort(h);
        return __half2float(h);
    } else {
        if (y_opt) reinterpret_cast<float*>(y_opt)[idx] = val;
        return val;
    }
}

// Mixed-sign 4-byte integer dot product: sum_{i=0..3} uint8(a_u8[i]) * int8(b_s8[i]) + c.
// - NVIDIA CUDA: hardware `dp4a.u32.s32`
// - AMD RDNA3/4 (gfx11xx / gfx12xx): hardware `v_dot4_i32_iu8` via `__builtin_amdgcn_sudot4`
// - AMD RDNA2/CDNA2/3 (gfx1030 / gfx90a / gfx942): hardware `v_dot4c_i32_i8` with XOR-128 shift,
//   restored bit-exactly once per 128-element block in `finish_dot_block()` (+128 * sum_a).
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
     defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx90a__) || defined(__gfx942__))
static constexpr bool kFitq2DotUsesXor128 = true;
#else
static constexpr bool kFitq2DotUsesXor128 = false;
#endif

__device__ __forceinline__ int32_t dp4a_u8_s8(uint32_t a_u8, uint32_t b_s8, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(
        false, static_cast<int32_t>(a_u8),
        true,  static_cast<int32_t>(b_s8),
        c, false);
#elif defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
     defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx90a__) || defined(__gfx942__))
    return __builtin_amdgcn_sdot4(
        static_cast<int32_t>(a_u8 ^ 0x80808080u),
        static_cast<int32_t>(b_s8),
        c, false);
#elif defined(__CUDA_ARCH__)
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
    return d;
#else
    uint32_t acc = static_cast<uint32_t>(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = static_cast<int>((a_u8 >> (8 * i)) & 255u);
        const int y = static_cast<int>((b_s8 >> (8 * i)) & 255u);
        const int sy = (y >= 128) ? (y - 256) : y;
        acc += static_cast<uint32_t>(x * sy);
    }
    return static_cast<int32_t>(acc);
#endif
}

__device__ __forceinline__ float finish_dot_block(int32_t acc, int32_t sa, float centre) {
    if constexpr (kFitq2DotUsesXor128) {
        const int32_t exact_acc = acc + (sa << 7);
        return fmaf(-centre, static_cast<float>(sa), static_cast<float>(exact_acc));
    } else {
        return fmaf(-centre, static_cast<float>(sa), static_cast<float>(acc));
    }
}

// ZERO-SYNC, ZERO-SMEM 1-WARP Sylvester FWHT_128 (unnormalized H_128).
// 32 lanes hold 4 elements each: (lane, lane+32, lane+64, lane+96).
__device__ __forceinline__ void fwht_128_1warp(float& y0, float& y1, float& y2, float& y3, int lane) {
    float a0 = y0 + y1, a1 = y0 - y1;
    float b0 = y2 + y3, b1 = y2 - y3;
    y0 = a0 + b0;
    y1 = a1 + b1;
    y2 = a0 - b0;
    y3 = a1 - b1;
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float o0 = shfl_xor_32(y0, d);
        float o1 = shfl_xor_32(y1, d);
        float o2 = shfl_xor_32(y2, d);
        float o3 = shfl_xor_32(y3, d);
        bool neg = (lane & d) != 0;
        y0 = neg ? (o0 - y0) : (y0 + o0);
        y1 = neg ? (o1 - y1) : (y1 + o1);
        y2 = neg ? (o2 - y2) : (y2 + o2);
        y3 = neg ? (o3 - y3) : (y3 + o3);
    }
}

__device__ __forceinline__ void quantize_block128_warp(
    float v0, float v1, float v2, float v3,
    int8_t* __restrict__ aq_blk,
    float* __restrict__ scale_out,
    int32_t* __restrict__ sum_out,
    int lane
) {
    fwht_128_1warp(v0, v1, v2, v3, lane);
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        amax = fmaxf(amax, shfl_xor_32(amax, d));
    }
    amax = fmaxf(amax, 1e-8f);
    const float s_inv = 127.0f / amax;

    const int q0 = max(-127, min(127, static_cast<int>(rintf(v0 * s_inv))));
    const int q1 = max(-127, min(127, static_cast<int>(rintf(v1 * s_inv))));
    const int q2 = max(-127, min(127, static_cast<int>(rintf(v2 * s_inv))));
    const int q3 = max(-127, min(127, static_cast<int>(rintf(v3 * s_inv))));

    aq_blk[lane +  0] = static_cast<int8_t>(q0);
    aq_blk[lane + 32] = static_cast<int8_t>(q1);
    aq_blk[lane + 64] = static_cast<int8_t>(q2);
    aq_blk[lane + 96] = static_cast<int8_t>(q3);

    int32_t sum_a = q0 + q1 + q2 + q3;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sum_a += shfl_xor_32(sum_a, d);
    }
    if (lane == 0) {
        *scale_out = amax / 127.0f;
        *sum_out = sum_a;
    }
}

// ============================================================================
// Kernel 1: Fused Block-128 Rotated A8 Quantizer (Zero-SMEM, 4 Warps/CTA)
// ============================================================================

__global__ void fitq2_rot_a8_block128_kernel(
    const void*    __restrict__ x_ptr,
    const int8_t*  __restrict__ signs_ptr,   // [K] or [E, K]
    const int64_t* __restrict__ eids_ptr,    // nullptr or [M]
    int8_t*        __restrict__ aq_ptr,      // [M, K]
    float*         __restrict__ scale_ptr,   // [M, K/128]
    int32_t*       __restrict__ sum_ptr,     // [M, K/128]
    int M, int K, int in_dtype, int per_expert_signs
) {
    const int n_blk = K >> 7;
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int blk_g = blockIdx.x * 4 + wid;
    const int total = M * n_blk;
    if (blk_g >= total) return;

    const int m = blk_g / n_blk;
    const int b = blk_g - m * n_blk;
    const size_t x_off = static_cast<size_t>(m) * K + static_cast<size_t>(b) * 128;
    const size_t s_off = (per_expert_signs ? static_cast<size_t>(eids_ptr[m]) * K : 0u)
                       + static_cast<size_t>(b) * 128;

    const float v0 = load_in_f32(x_ptr, x_off + lane +  0, in_dtype) * static_cast<float>(load_ro(signs_ptr + s_off + lane +  0));
    const float v1 = load_in_f32(x_ptr, x_off + lane + 32, in_dtype) * static_cast<float>(load_ro(signs_ptr + s_off + lane + 32));
    const float v2 = load_in_f32(x_ptr, x_off + lane + 64, in_dtype) * static_cast<float>(load_ro(signs_ptr + s_off + lane + 64));
    const float v3 = load_in_f32(x_ptr, x_off + lane + 96, in_dtype) * static_cast<float>(load_ro(signs_ptr + s_off + lane + 96));

    quantize_block128_warp(
        v0, v1, v2, v3,
        aq_ptr + x_off,
        scale_ptr + blk_g,
        sum_ptr + blk_g,
        lane
    );
}

// ============================================================================
// Kernel 1A: 1-Pass Fused RMSNorm + Optional Rounded Output + Rot128 A8
// Preserves the exact FP32 sumsq + block_sum<NWARPS> reduction topology of
// ops_rmsnorm (NWARPS=4 for D<=256, NWARPS=8 for D>256) so normalized output
// and rotated A8 match unfused ops_rmsnorm + fitq2_rot_a8_block128 bit-for-bit.
// Supports in-place y_opt == x_ptr safely.
// ============================================================================

template <int NWARPS>
__global__ void fitq2_rmsnorm_rot_a8_block128_kernel(
    const void*   x_ptr,
    const void*   __restrict__ w_ptr,
    const int8_t* __restrict__ signs_ptr,
    void*         y_opt,
    int8_t*       __restrict__ aq_ptr,
    float*        __restrict__ scale_ptr,
    int32_t*      __restrict__ sum_ptr,
    int M, int D, float eps, int add_one, int dtype
) {
    __shared__ float s_red[NWARPS];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(D);

    // Pass 1: exact strided FP32 sum-of-squares reduction matching ops_rmsnorm
    float sumsq = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += NWARPS * 32) {
        const float v = load_in_f32(x_ptr, row_base + static_cast<size_t>(i), dtype);
        sumsq = fmaf(v, v, sumsq);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sumsq += shfl_xor_32(sumsq, d);
    }
    if (lane == 0) s_red[wid] = sumsq;
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < NWARPS) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            tot += shfl_xor_32(tot, d);
        }
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(D) + eps);
    const float add_c = add_one ? 1.0f : 0.0f;
    const int n_blk = D >> 7;

    // Pass 2 (row is L1-resident): normalize -> round (& opt store y_opt) -> sign-flip -> FWHT-128 A8
    for (int b = wid; b < n_blk; b += NWARPS) {
        const int off = b * 128;
        const size_t x_off = row_base + static_cast<size_t>(off);

        const float x0 = load_in_f32(x_ptr, x_off + lane +  0, dtype);
        const float x1 = load_in_f32(x_ptr, x_off + lane + 32, dtype);
        const float x2 = load_in_f32(x_ptr, x_off + lane + 64, dtype);
        const float x3 = load_in_f32(x_ptr, x_off + lane + 96, dtype);

        const float w0 = load_in_f32(w_ptr, static_cast<size_t>(off + lane +  0), dtype) + add_c;
        const float w1 = load_in_f32(w_ptr, static_cast<size_t>(off + lane + 32), dtype) + add_c;
        const float w2 = load_in_f32(w_ptr, static_cast<size_t>(off + lane + 64), dtype) + add_c;
        const float w3 = load_in_f32(w_ptr, static_cast<size_t>(off + lane + 96), dtype) + add_c;

        const float h0 = round_and_opt_store_val(y_opt, x_off + lane +  0, x0 * inv_rms * w0, dtype);
        const float h1 = round_and_opt_store_val(y_opt, x_off + lane + 32, x1 * inv_rms * w1, dtype);
        const float h2 = round_and_opt_store_val(y_opt, x_off + lane + 64, x2 * inv_rms * w2, dtype);
        const float h3 = round_and_opt_store_val(y_opt, x_off + lane + 96, x3 * inv_rms * w3, dtype);

        const float v0 = h0 * static_cast<float>(load_ro(signs_ptr + off + lane +  0));
        const float v1 = h1 * static_cast<float>(load_ro(signs_ptr + off + lane + 32));
        const float v2 = h2 * static_cast<float>(load_ro(signs_ptr + off + lane + 64));
        const float v3 = h3 * static_cast<float>(load_ro(signs_ptr + off + lane + 96));

        const size_t blk_g = static_cast<size_t>(row) * static_cast<size_t>(n_blk) + static_cast<size_t>(b);
        quantize_block128_warp(
            v0, v1, v2, v3,
            aq_ptr + x_off,
            scale_ptr + blk_g,
            sum_ptr + blk_g,
            lane
        );
    }
}

// ============================================================================
// Kernel 1B: Fused SiLU(gate)*up + Block-128 Rotated A8 Quantizer (Zero-SMEM)
// ============================================================================

__global__ void fitq2_silu_mul_rot_a8_block128_kernel(
    const void*    __restrict__ gu_ptr,      // [P, 2*K]
    const int8_t*  __restrict__ signs_ptr,   // [E, K] or [K]
    const int64_t* __restrict__ eids_ptr,    // [P] or nullptr
    int8_t*        __restrict__ aq_ptr,      // [P, K]
    float*         __restrict__ scale_ptr,   // [P, K/128]
    int32_t*       __restrict__ sum_ptr,     // [P, K/128]
    int P, int K, int in_dtype, int per_expert_signs
) {
    const int n_blk = K >> 7;
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int blk_g = blockIdx.x * 4 + wid;
    const int total = P * n_blk;
    if (blk_g >= total) return;

    const int p = blk_g / n_blk;
    const int b = blk_g - p * n_blk;
    const size_t g_off = static_cast<size_t>(p) * (static_cast<size_t>(2) * static_cast<size_t>(K))
                       + static_cast<size_t>(b) * 128;
    const size_t u_off = g_off + K;
    const size_t a_off = static_cast<size_t>(p) * K + static_cast<size_t>(b) * 128;
    const size_t s_off = (per_expert_signs ? static_cast<size_t>(eids_ptr[p]) * K : 0u)
                       + static_cast<size_t>(b) * 128;

    auto silu_mul = [&](int off) -> float {
        const float g = load_in_f32(gu_ptr, g_off + off, in_dtype);
        const float u = load_in_f32(gu_ptr, u_off + off, in_dtype);
        const float m = (g / (1.0f + expf(-g))) * u;
        return m * static_cast<float>(load_ro(signs_ptr + s_off + off));
    };

    const float v0 = silu_mul(lane +  0);
    const float v1 = silu_mul(lane + 32);
    const float v2 = silu_mul(lane + 64);
    const float v3 = silu_mul(lane + 96);

    quantize_block128_warp(
        v0, v1, v2, v3,
        aq_ptr + a_off,
        scale_ptr + blk_g,
        sum_ptr + blk_g,
        lane
    );
}

// ============================================================================
// Kernel 1C: 1-Warp Zero-SMEM Output Unrotation (V^T = diag(s_out) H_128 / sqrt(128))
// ============================================================================

__global__ void fitq2_unrot_out_128_kernel(
    const void*    __restrict__ y_in_ptr,    // [M, N]
    const int8_t*  __restrict__ sout_ptr,    // [N] or [E, N]
    const int64_t* __restrict__ eids_ptr,    // nullptr or [M]
    void*          __restrict__ y_out_ptr,   // [M, N]
    int M, int N, float scale, int in_dtype, int out_dtype, int per_expert_signs
) {
    const int n_blk = N >> 7;
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int blk_g = blockIdx.x * 4 + wid;
    const int total = M * n_blk;
    if (blk_g >= total) return;

    const int m = blk_g / n_blk;
    const int b = blk_g - m * n_blk;
    const size_t off   = static_cast<size_t>(m) * N + static_cast<size_t>(b) * 128;
    const size_t s_off = (per_expert_signs ? static_cast<size_t>(eids_ptr[m]) * N : 0u)
                       + static_cast<size_t>(b) * 128;

    float y0 = load_in_f32(y_in_ptr, off + lane +  0, in_dtype) * scale;
    float y1 = load_in_f32(y_in_ptr, off + lane + 32, in_dtype) * scale;
    float y2 = load_in_f32(y_in_ptr, off + lane + 64, in_dtype) * scale;
    float y3 = load_in_f32(y_in_ptr, off + lane + 96, in_dtype) * scale;

    fwht_128_1warp(y0, y1, y2, y3, lane);

    y0 *= static_cast<float>(load_ro(sout_ptr + s_off + lane +  0));
    y1 *= static_cast<float>(load_ro(sout_ptr + s_off + lane + 32));
    y2 *= static_cast<float>(load_ro(sout_ptr + s_off + lane + 64));
    y3 *= static_cast<float>(load_ro(sout_ptr + s_off + lane + 96));

    store_out_val(y_out_ptr, off + lane +  0, y0, out_dtype);
    store_out_val(y_out_ptr, off + lane + 32, y1, out_dtype);
    store_out_val(y_out_ptr, off + lane + 64, y2, out_dtype);
    store_out_val(y_out_ptr, off + lane + 96, y3, out_dtype);
}

// ============================================================================
// Kernel 1D: Fast Block-128 A8 Reconstruct (for M > 16 Prefill cuBLAS Tensor Cores)
// ============================================================================

__global__ void fitq2_a8_dequant_kernel(
    const int8_t* __restrict__ aq_ptr,
    const float*  __restrict__ scale_ptr,
    void*         __restrict__ out_ptr,
    size_t total_elems, int out_dtype
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float sc = load_ro(scale_ptr + (idx >> 7));
    const float val = static_cast<float>(load_ro(aq_ptr + idx)) * sc;
    store_out_val(out_ptr, idx, val, out_dtype);
}

// ============================================================================
// Lock-Free Split-K Epilogue (FP32 partials [split_k, P, N] -> scale + FWHT_128 + out)
// ============================================================================
// Supports both dense linear (eids_ptr == nullptr) and MoE (eids_ptr != nullptr).

__global__ void fitq2_splitk_epilogue_kernel(
    const float*   __restrict__ partial_ptr, // [split_k, P, N]
    const float*   __restrict__ s_row_ptr,   // [N] or [E, N] (already multiplied by unit)
    const int8_t*  __restrict__ sout_ptr,    // nullptr, [N], or [E, N]
    const int64_t* __restrict__ eids_ptr,    // nullptr or [P]
    void*          __restrict__ out_ptr,     // [P, N]
    int P, int N, int split_k, int rot_out, int out_dtype
) {
    const int bn   = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p    = blockIdx.y * 4 + wid;
    if (p >= P) return;

    const int r0 = bn * 128 + lane;
    const int r1 = r0 + 32;
    const int r2 = r0 + 64;
    const int r3 = r0 + 96;

    const size_t stride_sk = static_cast<size_t>(P) * N;
    const float* base_p = partial_ptr + static_cast<size_t>(p) * N;
    const size_t eb = (eids_ptr != nullptr) ? static_cast<size_t>(eids_ptr[p]) * N : 0u;
    const float inv_s = (rot_out == 128) ? INV_SQRT_128 : 1.0f;

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if (rot_out == 128) {
        for (int s = 0; s < split_k; ++s) {
            const float* ps = base_p + static_cast<size_t>(s) * stride_sk;
            y0 += ps[r0];
            y1 += ps[r1];
            y2 += ps[r2];
            y3 += ps[r3];
        }
        y0 *= load_ro(s_row_ptr + eb + r0) * inv_s;
        y1 *= load_ro(s_row_ptr + eb + r1) * inv_s;
        y2 *= load_ro(s_row_ptr + eb + r2) * inv_s;
        y3 *= load_ro(s_row_ptr + eb + r3) * inv_s;
        fwht_128_1warp(y0, y1, y2, y3, lane);
        y0 *= static_cast<float>(load_ro(sout_ptr + eb + r0));
        y1 *= static_cast<float>(load_ro(sout_ptr + eb + r1));
        y2 *= static_cast<float>(load_ro(sout_ptr + eb + r2));
        y3 *= static_cast<float>(load_ro(sout_ptr + eb + r3));
        const size_t ob = static_cast<size_t>(p) * N;
        store_out_val(out_ptr, ob + r0, y0, out_dtype);
        store_out_val(out_ptr, ob + r1, y1, out_dtype);
        store_out_val(out_ptr, ob + r2, y2, out_dtype);
        store_out_val(out_ptr, ob + r3, y3, out_dtype);
    } else {
        const size_t ob = static_cast<size_t>(p) * N;
        auto finish_one = [&](int r) {
            if (r >= N) return;
            float acc = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                acc += base_p[static_cast<size_t>(s) * stride_sk + r];
            }
            store_out_val(out_ptr, ob + r, acc * load_ro(s_row_ptr + eb + r), out_dtype);
        };
        finish_one(r0);
        finish_one(r1);
        finish_one(r2);
        finish_one(r3);
    }
}

// ============================================================================
// Kernel 2: Dense Packed Zero-LUT dp4a.u32.s32 GEMV (ALL 15 fq Codes, M_TILE=1,2,4)
// ============================================================================
// Reads [K/16, N/16, W] input_major directly. 128 threads/CTA (4 warps = 8 tiles = 128 rows).

template<int CODE_ID, int M_TILE>
__global__ void __launch_bounds__(128) fitq2_linear_gemv_kernel(
    const uint32_t* __restrict__ aq_ptr,     // [M, K/4]
    const float*    __restrict__ scale_ptr,  // [M, K/128]
    const int32_t*  __restrict__ sum_ptr,    // [M, K/128]
    const uint32_t* __restrict__ streams_ptr,// [K/16, N/16, W]
    const float*    __restrict__ s_row_ptr,  // [N] (s_row * unit)
    const int8_t*   __restrict__ sout_ptr,   // [N] or nullptr
    void*           __restrict__ out_ptr,    // [M, N] if sk==1 else [sk, M, N] fp32
    int M, int N, int K, int split_k, int rot_out, int out_dtype
) {
    using Tr = fitq2::CodeTraits<CODE_ID>;
    constexpr int W = Tr::W;
    constexpr float CENTRE = Tr::CENTRE;

    const int bn     = blockIdx.x;
    const int sk     = blockIdx.y;
    const int m_base = blockIdx.z * M_TILE;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;   // 0..3
    const int lane   = tid & 31;   // 0..31
    const int half   = lane >> 4;  // 0..1
    const int lr     = lane & 15;  // 0..15

    const int n_tiles = N >> 4;
    const int n_blk   = K >> 7;
    const int k_words = K >> 2;
    const int b_start = static_cast<int>((static_cast<int64_t>(n_blk) * sk) / split_k);
    const int b_end   = static_cast<int>((static_cast<int64_t>(n_blk) * (sk + 1)) / split_k);

    const int nt_warp_base = bn * 8 + wid * 2;
    const int valid_tiles  = max(0, min(2, n_tiles - nt_warp_base));
    const int load_words   = valid_tiles * W;
    const int row          = bn * 128 + tid;
    const bool row_valid   = (row < N);

    __shared__ uint32_t sm_w[4][2 * W];
    __shared__ float    sm_epi[M_TILE][128];

    float sum_y[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) sum_y[m] = 0.0f;

    const int m_len = min(M_TILE, M - m_base);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * W;

    for (int b = b_start; b < b_end; ++b) {
        int32_t acc0[M_TILE], acc1[M_TILE];
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) { acc0[m] = 0; acc1[m] = 0; }

        for (int tk = 0; tk < 8; ++tk) {
            const int kt = (b << 3) + tk;
            const uint32_t* g_ptr = streams_ptr + static_cast<size_t>(kt) * kt_stride
                                  + static_cast<size_t>(nt_warp_base) * W;
            for (int i = lane; i < load_words; i += 32) {
                sm_w[wid][i] = load_ro(g_ptr + i);
            }
            tile_sync();

            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            if (row_valid) {
                fitq2::decode_tile_row<CODE_ID>(&sm_w[wid][half * W], lr, w0, w1, w2, w3);
            }

#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                const int mr = (m < m_len) ? (m_base + m) : m_base;
                const uint4 xv = load_ro(reinterpret_cast<const uint4*>(
                    aq_ptr + static_cast<size_t>(mr) * k_words + kt * 4
                ));
                acc0[m] = dp4a_u8_s8(w0, xv.x, acc0[m]);
                acc1[m] = dp4a_u8_s8(w1, xv.y, acc1[m]);
                acc0[m] = dp4a_u8_s8(w2, xv.z, acc0[m]);
                acc1[m] = dp4a_u8_s8(w3, xv.w, acc1[m]);
            }
            tile_sync();
        }

#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_len) {
                const size_t sb_idx = static_cast<size_t>(m_base + m) * n_blk + b;
                const float sc = load_ro(scale_ptr + sb_idx);
                const int32_t sa = load_ro(sum_ptr + sb_idx);
                const float diff = finish_dot_block(acc0[m] + acc1[m], sa, CENTRE);
                sum_y[m] = fmaf(sc, diff, sum_y[m]);
            }
        }
    }

    if (split_k > 1) {
        if (row_valid) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m < m_len) {
                    reinterpret_cast<float*>(out_ptr)[(static_cast<size_t>(sk) * M + (m_base + m)) * N + row] = sum_y[m];
                }
            }
        }
        return;
    }

    if (rot_out == 1) {
        if (row_valid) {
            const float sr = load_ro(s_row_ptr + row);
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m < m_len) {
                    store_out_val(out_ptr, static_cast<size_t>(m_base + m) * N + row, sum_y[m] * sr, out_dtype);
                }
            }
        }
        return;
    }

    // rot_out == 128: fused 1-warp FWHT_128 + s_out epilogue (all M_TILE warps in parallel!)
    const float se = load_ro(s_row_ptr + row) * INV_SQRT_128;
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < m_len) sm_epi[m][tid] = sum_y[m] * se;
    }
    __syncthreads();

    if (wid < m_len) {
        float y0 = sm_epi[wid][lane +  0];
        float y1 = sm_epi[wid][lane + 32];
        float y2 = sm_epi[wid][lane + 64];
        float y3 = sm_epi[wid][lane + 96];
        fwht_128_1warp(y0, y1, y2, y3, lane);
        const int r0 = bn * 128 + lane;
        y0 *= static_cast<float>(load_ro(sout_ptr + r0 +  0));
        y1 *= static_cast<float>(load_ro(sout_ptr + r0 + 32));
        y2 *= static_cast<float>(load_ro(sout_ptr + r0 + 64));
        y3 *= static_cast<float>(load_ro(sout_ptr + r0 + 96));
        const size_t ob = static_cast<size_t>(m_base + wid) * N;
        store_out_val(out_ptr, ob + r0 +  0, y0, out_dtype);
        store_out_val(out_ptr, ob + r0 + 32, y1, out_dtype);
        store_out_val(out_ptr, ob + r0 + 64, y2, out_dtype);
        store_out_val(out_ptr, ob + r0 + 96, y3, out_dtype);
    }
}

// ============================================================================
// Kernel 3A: Direct Batched MoE GEMV (Low-Latency M=1 Path with Optional Split-K)
// ============================================================================
// Grid: (ceil(N/128), split_k, P). Reads [E, K/16, N/16, W] directly!
// tok_div: top_k for gate_up (a_row = p / tok_div), 1 for down (a_row = p).

template<int CODE_ID>
__global__ void __launch_bounds__(128) fitq2_moe_gemv_direct_kernel(
    const uint32_t* __restrict__ aq_ptr,     // [M_a, K/4]
    const float*    __restrict__ scale_ptr,  // [M_a, K/128]
    const int32_t*  __restrict__ sum_ptr,    // [M_a, K/128]
    const int64_t*  __restrict__ eids_ptr,   // [P]
    const uint32_t* __restrict__ streams_ptr,// [E, K/16, N/16, W]
    const float*    __restrict__ s_row_ptr,  // [E, N] (s_row * unit)
    const int8_t*   __restrict__ sout_ptr,   // [E, N] or nullptr
    void*           __restrict__ out_ptr,    // [P, N] if sk==1 else [sk, P, N] fp32
    int P, int N, int K, int tok_div, int split_k, int rot_out, int out_dtype
) {
    using Tr = fitq2::CodeTraits<CODE_ID>;
    constexpr int W = Tr::W;
    constexpr float CENTRE = Tr::CENTRE;

    const int bn   = blockIdx.x;
    const int sk   = blockIdx.y;
    const int p    = blockIdx.z;
    if (p >= P) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int lr   = lane & 15;

    const int64_t eid   = load_ro(eids_ptr + p);
    const int a_row     = (tok_div > 1) ? (p / tok_div) : p;
    const int n_tiles   = N >> 4;
    const int k_tiles   = K >> 4;
    const int n_blk     = K >> 7;
    const int k_words   = K >> 2;
    const int b_start   = static_cast<int>((static_cast<int64_t>(n_blk) * sk) / split_k);
    const int b_end     = static_cast<int>((static_cast<int64_t>(n_blk) * (sk + 1)) / split_k);

    const int nt_warp_base = bn * 8 + wid * 2;
    const int valid_tiles  = max(0, min(2, n_tiles - nt_warp_base));
    const int load_words   = valid_tiles * W;
    const int row          = bn * 128 + tid;
    const bool row_valid   = (row < N);

    const size_t kt_stride     = static_cast<size_t>(n_tiles) * W;
    const size_t expert_stride = static_cast<size_t>(k_tiles) * kt_stride;
    const uint32_t* exp_streams = streams_ptr + static_cast<size_t>(eid) * expert_stride
                                + static_cast<size_t>(nt_warp_base) * W;
    const uint32_t* aq_row    = aq_ptr + static_cast<size_t>(a_row) * k_words;
    const float*    sc_row    = scale_ptr + static_cast<size_t>(a_row) * n_blk;
    const int32_t*  sa_row    = sum_ptr + static_cast<size_t>(a_row) * n_blk;

    __shared__ uint32_t sm_w[4][2 * W];
    __shared__ float    sm_epi[128];

    float sum_y = 0.0f;

    for (int b = b_start; b < b_end; ++b) {
        int32_t acc0 = 0;
        int32_t acc1 = 0;
        for (int tk = 0; tk < 8; ++tk) {
            const int kt = (b << 3) + tk;
            const uint32_t* g_ptr = exp_streams + static_cast<size_t>(kt) * kt_stride;
            for (int i = lane; i < load_words; i += 32) {
                sm_w[wid][i] = load_ro(g_ptr + i);
            }
            tile_sync();

            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            if (row_valid) {
                fitq2::decode_tile_row<CODE_ID>(&sm_w[wid][half * W], lr, w0, w1, w2, w3);
            }
            const uint4 xv = load_ro(reinterpret_cast<const uint4*>(aq_row + kt * 4));
            acc0 = dp4a_u8_s8(w0, xv.x, acc0);
            acc1 = dp4a_u8_s8(w1, xv.y, acc1);
            acc0 = dp4a_u8_s8(w2, xv.z, acc0);
            acc1 = dp4a_u8_s8(w3, xv.w, acc1);
            tile_sync();
        }
        const float sc = load_ro(sc_row + b);
        const int32_t sa = load_ro(sa_row + b);
        sum_y = fmaf(sc, finish_dot_block(acc0 + acc1, sa, CENTRE), sum_y);
    }

    if (split_k > 1) {
        if (row_valid) {
            reinterpret_cast<float*>(out_ptr)[(static_cast<size_t>(sk) * P + p) * N + row] = sum_y;
        }
        return;
    }

    const size_t eb = static_cast<size_t>(eid) * N;
    if (rot_out == 1) {
        if (row_valid) {
            store_out_val(out_ptr, static_cast<size_t>(p) * N + row, sum_y * load_ro(s_row_ptr + eb + row), out_dtype);
        }
        return;
    }

    sm_epi[tid] = sum_y * (load_ro(s_row_ptr + eb + row) * INV_SQRT_128);
    __syncthreads();

    if (wid == 0) {
        float y0 = sm_epi[lane +  0];
        float y1 = sm_epi[lane + 32];
        float y2 = sm_epi[lane + 64];
        float y3 = sm_epi[lane + 96];
        fwht_128_1warp(y0, y1, y2, y3, lane);
        const int r0 = bn * 128 + lane;
        const int8_t* so = sout_ptr + eb;
        y0 *= static_cast<float>(load_ro(so + r0 +  0));
        y1 *= static_cast<float>(load_ro(so + r0 + 32));
        y2 *= static_cast<float>(load_ro(so + r0 + 64));
        y3 *= static_cast<float>(load_ro(so + r0 + 96));
        const size_t ob = static_cast<size_t>(p) * N;
        store_out_val(out_ptr, ob + r0 +  0, y0, out_dtype);
        store_out_val(out_ptr, ob + r0 + 32, y1, out_dtype);
        store_out_val(out_ptr, ob + r0 + 64, y2, out_dtype);
        store_out_val(out_ptr, ob + r0 + 96, y3, out_dtype);
    }
}

// ============================================================================
// Kernel 3B: 1-CTA CUDA-Graph-Safe Expert Counting Sort + G=4 Tile Builder
// ============================================================================

__global__ void fitq2_moe_sort_tiles_kernel(
    const int64_t* __restrict__ eids_flat,      // [P]
    int32_t*       __restrict__ sorted_tok_idx, // [P]
    int32_t*       __restrict__ sorted_pair_idx,// [P]
    int64_t*       __restrict__ sorted_eid,     // [P]
    int32_t*       __restrict__ tile_eid,       // [P]
    int32_t*       __restrict__ tile_start,     // [P]
    int32_t*       __restrict__ tile_len,       // [P]
    int32_t*       __restrict__ num_tiles_out,  // [1]
    int P, int E, int top_k
) {
    // Supports E <= 512 in 1 CTA (512 threads) with zero host sync!
    const int e = threadIdx.x;
    __shared__ int32_t counts[512];
    __shared__ int32_t offsets[512];
    __shared__ int32_t cursor[512];
    __shared__ int32_t tile_off[512];
    __shared__ int32_t bad_eid;

    counts[e] = 0;
    if (e == 0) bad_eid = 0;
    __syncthreads();

    for (int p = e; p < P; p += 512) {
        const int64_t raw = eids_flat[p];
        if (raw < 0 || raw >= static_cast<int64_t>(E)) {
            atomicExch(&bad_eid, 1);
            continue;
        }
        atomicAdd(&counts[static_cast<int>(raw)], 1);
    }
    __syncthreads();

    if (bad_eid != 0) {
        if (e == 0) num_tiles_out[0] = 0;
        return;
    }

    const int c  = (e < E) ? counts[e] : 0;
    const int nt = (c + 3) >> 2;  // groups of up to G = 4 tokens per expert!
    offsets[e]  = c;
    tile_off[e] = nt;
    __syncthreads();

    for (int d = 1; d < 512; d <<= 1) {
        const int v1 = (e >= d) ? offsets[e - d] : 0;
        const int v2 = (e >= d) ? tile_off[e - d] : 0;
        __syncthreads();
        offsets[e]  += v1;
        tile_off[e] += v2;
        __syncthreads();
    }

    const int my_off  = offsets[e] - c;
    const int my_toff = tile_off[e] - nt;
    cursor[e] = my_off;
    if (e == E - 1) {
        num_tiles_out[0] = tile_off[E - 1];
    }
    __syncthreads();

    for (int p = e; p < P; p += 512) {
        const int eid = static_cast<int>(eids_flat[p]);
        const int slot = atomicAdd(&cursor[eid], 1);
        sorted_tok_idx[slot]  = p / top_k;
        sorted_pair_idx[slot] = p;
        sorted_eid[slot]      = static_cast<int64_t>(eid);
    }

    if (e < E) {
        for (int k = 0; k < nt; ++k) {
            const int ti  = my_toff + k;
            const int rem = c - (k << 2);
            tile_eid[ti]   = e;
            tile_start[ti] = my_off + (k << 2);
            tile_len[ti]   = (rem > 4) ? 4 : rem;
        }
    }
}

// ============================================================================
// Kernel 3C: Persistent Token-Sorted Grouped MoE GEMV (G=4 Reuse, ALL 15 fq Codes!)
// ============================================================================
// USE_TOK_IDX == 1 (gate_up): reads a_q[sorted_tok_idx[t_start + g]], writes out[t_start + g] (sorted)
// USE_TOK_IDX == 0 (down):    reads a_q[t_start + g] (sorted), writes out[sorted_pair_idx[t_start + g]] (unsorted)

template<int CODE_ID, int USE_TOK_IDX>
__global__ void __launch_bounds__(128) fitq2_moe_grouped_gemv_kernel(
    const uint32_t* __restrict__ aq_ptr,
    const float*    __restrict__ scale_ptr,
    const int32_t*  __restrict__ sum_ptr,
    const int32_t*  __restrict__ idx_ptr,        // sorted_tok_idx (gu) or sorted_pair_idx (dn)
    const int32_t*  __restrict__ tile_eid_ptr,
    const int32_t*  __restrict__ tile_start_ptr,
    const int32_t*  __restrict__ tile_len_ptr,
    const int32_t*  __restrict__ num_tiles_ptr,
    const uint32_t* __restrict__ streams_ptr,    // [E, K/16, N/16, W]
    const float*    __restrict__ s_row_ptr,      // [E, N] (s_row * unit)
    const int8_t*   __restrict__ sout_ptr,       // [E, N] or nullptr
    void*           __restrict__ out_ptr,        // [P, N]
    int N, int K, int rot_out, int out_dtype
) {
    using Tr = fitq2::CodeTraits<CODE_ID>;
    constexpr int W = Tr::W;
    constexpr float CENTRE = Tr::CENTRE;
    constexpr int G = 4;

    const int total_tiles = load_ro(num_tiles_ptr);
    const int bn   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int lr   = lane & 15;

    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    const int n_blk   = K >> 7;
    const int k_words = K >> 2;
    const size_t kt_stride     = static_cast<size_t>(n_tiles) * W;
    const size_t expert_stride = static_cast<size_t>(k_tiles) * kt_stride;

    const int nt_warp_base = bn * 8 + wid * 2;
    const int valid_tiles  = max(0, min(2, n_tiles - nt_warp_base));
    const int load_words   = valid_tiles * W;
    const int row          = bn * 128 + tid;
    const bool row_valid   = (row < N);

    __shared__ uint32_t sm_w[4][2 * W];
    __shared__ float    sm_epi[G][128];
    __shared__ int32_t  sm_in_row[G];
    __shared__ int32_t  sm_out_row[G];

    for (int ti = blockIdx.y; ti < total_tiles; ti += gridDim.y) {
        const int eid     = load_ro(tile_eid_ptr + ti);
        const int t_start = load_ro(tile_start_ptr + ti);
        const int t_len   = load_ro(tile_len_ptr + ti);

        if (tid < G) {
            if (tid < t_len) {
                const int idx_val = load_ro(idx_ptr + t_start + tid);
                sm_in_row[tid]  = USE_TOK_IDX ? idx_val : (t_start + tid);
                sm_out_row[tid] = USE_TOK_IDX ? (t_start + tid) : idx_val;
            } else {
                sm_in_row[tid]  = 0;
                sm_out_row[tid] = 0;
            }
        }
        __syncthreads();

        int32_t in_r[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            in_r[g] = (g < t_len) ? sm_in_row[g] : sm_in_row[0];
        }

        const uint32_t* exp_streams = streams_ptr + static_cast<size_t>(eid) * expert_stride
                                    + static_cast<size_t>(nt_warp_base) * W;

        float sum_y[G];
#pragma unroll
        for (int g = 0; g < G; ++g) sum_y[g] = 0.0f;

        for (int b = 0; b < n_blk; ++b) {
            int32_t acc0[G], acc1[G];
#pragma unroll
            for (int g = 0; g < G; ++g) { acc0[g] = 0; acc1[g] = 0; }

            for (int tk = 0; tk < 8; ++tk) {
                const int kt = (b << 3) + tk;
                const uint32_t* g_ptr = exp_streams + static_cast<size_t>(kt) * kt_stride;
                for (int i = lane; i < load_words; i += 32) {
                    sm_w[wid][i] = load_ro(g_ptr + i);
                }
                tile_sync();

                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                if (row_valid) {
                    fitq2::decode_tile_row<CODE_ID>(&sm_w[wid][half * W], lr, w0, w1, w2, w3);
                }

#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g < t_len) {
                        const uint4 xv = load_ro(reinterpret_cast<const uint4*>(
                            aq_ptr + static_cast<size_t>(in_r[g]) * k_words + kt * 4
                        ));
                        acc0[g] = dp4a_u8_s8(w0, xv.x, acc0[g]);
                        acc1[g] = dp4a_u8_s8(w1, xv.y, acc1[g]);
                        acc0[g] = dp4a_u8_s8(w2, xv.z, acc0[g]);
                        acc1[g] = dp4a_u8_s8(w3, xv.w, acc1[g]);
                    }
                }
                tile_sync();
            }

#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g < t_len) {
                    const size_t sb_idx = static_cast<size_t>(in_r[g]) * n_blk + b;
                    const float sc = load_ro(scale_ptr + sb_idx);
                    const int32_t sa = load_ro(sum_ptr + sb_idx);
                    sum_y[g] = fmaf(sc, finish_dot_block(acc0[g] + acc1[g], sa, CENTRE), sum_y[g]);
                }
            }
        }

        const size_t eb = static_cast<size_t>(eid) * N;
        if (rot_out == 1) {
            if (row_valid) {
                const float sr = load_ro(s_row_ptr + eb + row);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g < t_len) {
                        store_out_val(out_ptr, static_cast<size_t>(sm_out_row[g]) * N + row, sum_y[g] * sr, out_dtype);
                    }
                }
            }
        } else {
            const float se = load_ro(s_row_ptr + eb + row) * INV_SQRT_128;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g < t_len) sm_epi[g][tid] = sum_y[g] * se;
            }
            __syncthreads();

            if (wid < t_len) {
                float y0 = sm_epi[wid][lane +  0];
                float y1 = sm_epi[wid][lane + 32];
                float y2 = sm_epi[wid][lane + 64];
                float y3 = sm_epi[wid][lane + 96];
                fwht_128_1warp(y0, y1, y2, y3, lane);
                const int r0 = bn * 128 + lane;
                const int8_t* so = sout_ptr + eb;
                y0 *= static_cast<float>(load_ro(so + r0 +  0));
                y1 *= static_cast<float>(load_ro(so + r0 + 32));
                y2 *= static_cast<float>(load_ro(so + r0 + 64));
                y3 *= static_cast<float>(load_ro(so + r0 + 96));
                const size_t ob = static_cast<size_t>(sm_out_row[wid]) * N;
                store_out_val(out_ptr, ob + r0 +  0, y0, out_dtype);
                store_out_val(out_ptr, ob + r0 + 32, y1, out_dtype);
                store_out_val(out_ptr, ob + r0 + 64, y2, out_dtype);
                store_out_val(out_ptr, ob + r0 + 96, y3, out_dtype);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 3D: Fused MoE Weighted Sum + Shared Residual Add
// ============================================================================
// out[m, n] = shared[m, n] + sum_{k=0..top_k-1} topk_w[m, k] * dn_out[m, k, n]

__global__ void fitq2_moe_weighted_sum_add_kernel(
    const void* __restrict__ dn_ptr,      // [M, top_k, N]
    const void* __restrict__ topk_w_ptr,  // [M, top_k]
    const void* __restrict__ shared_ptr,  // [M, N] or nullptr
    void*       __restrict__ out_ptr,     // [M, N]
    int M, int top_k, int N, int dn_dtype, int w_dtype, int out_dtype
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) return;

    const int m = static_cast<int>(idx / N);
    const int n = static_cast<int>(idx - static_cast<size_t>(m) * N);
    float acc = (shared_ptr != nullptr) ? load_in_f32(shared_ptr, idx, out_dtype) : 0.0f;
    const size_t base = static_cast<size_t>(m) * top_k * N + n;
    const size_t wbase = static_cast<size_t>(m) * top_k;
    for (int k = 0; k < top_k; ++k) {
        const float w = load_in_f32(topk_w_ptr, wbase + k, w_dtype);
        const float v = load_in_f32(dn_ptr, base + static_cast<size_t>(k) * N, dn_dtype);
        acc = fmaf(w, v, acc);
    }
    store_out_val(out_ptr, idx, acc, out_dtype);
}

// ============================================================================
// Kernel 4: Fast Packed Tile Dequantizer ([E, K/16, N/16, W] -> [E, N, K])
// ============================================================================
// Supports out_dtype = 0 (BF16), 1 (FP16), 2 (FP32), 3 (raw uint8 q values).

template<int CODE_ID>
__global__ void __launch_bounds__(128) fitq2_dequant_tiles_kernel(
    const uint32_t* __restrict__ streams_ptr, // [E, K/16, N/16, W]
    const float*    __restrict__ s_row_ptr,   // [E, N] or nullptr (when out_dtype==3)
    float           unit,
    void*           __restrict__ out_ptr,     // [E, N, K]
    int E, int N, int K, int out_dtype
) {
    using Tr = fitq2::CodeTraits<CODE_ID>;
    constexpr int W = Tr::W;
    constexpr float CENTRE = Tr::CENTRE;

    const int bn   = blockIdx.x;
    const int kt   = blockIdx.y;
    const int e    = blockIdx.z;
    if (e >= E) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int lr   = lane & 15;

    const int n_tiles = N >> 4;
    const int k_tiles = K >> 4;
    const int nt_warp_base = bn * 8 + wid * 2;
    const int valid_tiles  = max(0, min(2, n_tiles - nt_warp_base));
    const int load_words   = valid_tiles * W;

    __shared__ uint32_t sm_w[4][2 * W];

    const size_t tile_base = ((static_cast<size_t>(e) * k_tiles + kt) * n_tiles + nt_warp_base) * W;
    for (int i = lane; i < load_words; i += 32) {
        sm_w[wid][i] = load_ro(streams_ptr + tile_base + i);
    }
    tile_sync();

    const int row = bn * 128 + tid;
    if (row >= N) return;

    uint32_t w0, w1, w2, w3;
    fitq2::decode_tile_row<CODE_ID>(&sm_w[wid][half * W], lr, w0, w1, w2, w3);

    const size_t out_off = (static_cast<size_t>(e) * N + row) * K + kt * 16;
    if (out_dtype == 3) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out_ptr) + out_off);
        dst32[0] = w0;
        dst32[1] = w1;
        dst32[2] = w2;
        dst32[3] = w3;
        return;
    }

    const float sr = load_ro(s_row_ptr + static_cast<size_t>(e) * N + row);
    const uint32_t ws[4] = {w0, w1, w2, w3};
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u;
    if (out_dtype == 0 && aligned16) {
        uint16_t tmp[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = ws[q];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float qf = static_cast<float>((w >> (b * 8)) & 0xFFu);
                // Exact FORMAT.md §2 FP32 chain: ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)
                tmp[q * 4 + b] = f32_to_bf16_rn(((qf - CENTRE) * unit) * sr);
            }
        }
        uint4 v0, v1;
        memcpy(&v0, tmp + 0, 16);
        memcpy(&v1, tmp + 8, 16);
        uint4* dst128 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + out_off);
        dst128[0] = v0;
        dst128[1] = v1;
        return;
    }
    if (out_dtype == 1 && aligned16) {
        uint16_t tmp[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = ws[q];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float qf = static_cast<float>((w >> (b * 8)) & 0xFFu);
                tmp[q * 4 + b] = __half_as_ushort(f32_to_f16_safe_rn(((qf - CENTRE) * unit) * sr));
            }
        }
        uint4 v0, v1;
        memcpy(&v0, tmp + 0, 16);
        memcpy(&v1, tmp + 8, 16);
        uint4* dst128 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + out_off);
        dst128[0] = v0;
        dst128[1] = v1;
        return;
    }
    if (out_dtype == 2 && aligned16) {
        float4* dst128 = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + out_off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = ws[q];
            float4 fv;
            fv.x = ((static_cast<float>((w >>  0) & 0xFFu) - CENTRE) * unit) * sr;
            fv.y = ((static_cast<float>((w >>  8) & 0xFFu) - CENTRE) * unit) * sr;
            fv.z = ((static_cast<float>((w >> 16) & 0xFFu) - CENTRE) * unit) * sr;
            fv.w = ((static_cast<float>((w >> 24) & 0xFFu) - CENTRE) * unit) * sr;
            dst128[q] = fv;
        }
        return;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w = ws[q];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float qf = static_cast<float>((w >> (b * 8)) & 0xFFu);
            // Exact FORMAT.md §2 FP32 chain: ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)
            const float val = ((qf - CENTRE) * unit) * sr;
            store_out_val(out_ptr, out_off + q * 4 + b, val, out_dtype);
        }
    }
}

// ============================================================================
// Kernel 5: Coalesced 8-Lane Sub-Warp plain8 Rotated W8A8 GEMV (M_TILE = 1, 2, 4)
// ============================================================================
// 256 threads/CTA = 32 sub-warps of 8 lanes. Each sub-warp owns 4 rows (128 rows/CTA).
// Each lane8 loads uint4 (16 bytes) -> 8 * 16 = 128 bytes = 1 perfect coalesced transaction!

template<int M_TILE>
__global__ void __launch_bounds__(256) fitq2_plain8_gemv_kernel(
    const uint32_t* __restrict__ aq_ptr,    // [M, K/4]
    const float*    __restrict__ scale_ptr, // [M, K/128]
    const int32_t*  __restrict__ sum_ptr,   // [M, K/128]
    const uint8_t*  __restrict__ u8_ptr,    // [N, K]
    const float*    __restrict__ s_row_ptr, // [N]
    const int8_t*   __restrict__ sout_ptr,  // [N] or nullptr
    void*           __restrict__ out_ptr,   // [M, N] if sk==1 else [sk, M, N] fp32
    int M, int N, int K, int split_k, int rot_out, int out_dtype
) {
    const int bn     = blockIdx.x;
    const int sk     = blockIdx.y;
    const int m_base = blockIdx.z * M_TILE;
    const int tid    = threadIdx.x;
    const int sub_id = tid >> 3;  // 0..31
    const int lane8  = tid & 7;   // 0..7

    const int n_blk   = K >> 7;
    const int k_words = K >> 2;
    const int b_start = static_cast<int>((static_cast<int64_t>(n_blk) * sk) / split_k);
    const int b_end   = static_cast<int>((static_cast<int64_t>(n_blk) * (sk + 1)) / split_k);
    const int m_len   = min(M_TILE, M - m_base);

    const int r_idx[4] = {
        bn * 128 + sub_id +  0,
        bn * 128 + sub_id + 32,
        bn * 128 + sub_id + 64,
        bn * 128 + sub_id + 96
    };

    float sum_y[M_TILE][4];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
#pragma unroll
        for (int k = 0; k < 4; ++k) sum_y[m][k] = 0.0f;
    }

    for (int b = b_start; b < b_end; ++b) {
        uint4 x_vec[M_TILE];
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const int mr = (m < m_len) ? (m_base + m) : m_base;
            x_vec[m] = load_ro(reinterpret_cast<const uint4*>(
                aq_ptr + static_cast<size_t>(mr) * k_words + (b << 5) + (lane8 << 2)
            ));
        }

        float sc_m[M_TILE];
        int32_t sa_m[M_TILE];
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const int mr = (m < m_len) ? (m_base + m) : m_base;
            const size_t sb_idx = static_cast<size_t>(mr) * n_blk + b;
            sc_m[m] = load_ro(scale_ptr + sb_idx);
            sa_m[m] = load_ro(sum_ptr + sb_idx);
        }

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = r_idx[k];
            const uint4 w_vec = (r < N)
                ? load_ro(reinterpret_cast<const uint4*>(
                      u8_ptr + static_cast<size_t>(r) * K + (b << 7) + (lane8 << 4)))
                : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                int32_t acc0 = dp4a_u8_s8(w_vec.x, x_vec[m].x, 0);
                int32_t acc1 = dp4a_u8_s8(w_vec.y, x_vec[m].y, 0);
                acc0 = dp4a_u8_s8(w_vec.z, x_vec[m].z, acc0);
                acc1 = dp4a_u8_s8(w_vec.w, x_vec[m].w, acc1);
                int32_t acc = acc0 + acc1;
                acc += shfl_xor_8(acc, 4);
                acc += shfl_xor_8(acc, 2);
                acc += shfl_xor_8(acc, 1);
                if (lane8 == 0 && m < m_len) {
                    sum_y[m][k] = fmaf(
                        sc_m[m],
                        finish_dot_block(acc, sa_m[m], 128.0f),
                        sum_y[m][k]
                    );
                }
            }
        }
    }

    if (split_k > 1) {
        if (lane8 == 0) {
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m < m_len) {
                    const size_t pb = (static_cast<size_t>(sk) * M + (m_base + m)) * N;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (r_idx[k] < N) reinterpret_cast<float*>(out_ptr)[pb + r_idx[k]] = sum_y[m][k];
                    }
                }
            }
        }
        return;
    }

    if (rot_out == 1) {
        if (lane8 == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = r_idx[k];
                if (r < N) {
                    const float sr = load_ro(s_row_ptr + r);
#pragma unroll
                    for (int m = 0; m < M_TILE; ++m) {
                        if (m < m_len) {
                            store_out_val(out_ptr, static_cast<size_t>(m_base + m) * N + r, sum_y[m][k] * sr, out_dtype);
                        }
                    }
                }
            }
        }
        return;
    }

    __shared__ float sm_epi[M_TILE][128];
    if (lane8 == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float se = load_ro(s_row_ptr + r_idx[k]) * INV_SQRT_128;
#pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m < m_len) sm_epi[m][sub_id + k * 32] = sum_y[m][k] * se;
            }
        }
    }
    __syncthreads();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (wid < m_len) {
        float y0 = sm_epi[wid][lane +  0];
        float y1 = sm_epi[wid][lane + 32];
        float y2 = sm_epi[wid][lane + 64];
        float y3 = sm_epi[wid][lane + 96];
        fwht_128_1warp(y0, y1, y2, y3, lane);
        const int r0 = bn * 128 + lane;
        y0 *= static_cast<float>(load_ro(sout_ptr + r0 +  0));
        y1 *= static_cast<float>(load_ro(sout_ptr + r0 + 32));
        y2 *= static_cast<float>(load_ro(sout_ptr + r0 + 64));
        y3 *= static_cast<float>(load_ro(sout_ptr + r0 + 96));
        const size_t ob = static_cast<size_t>(m_base + wid) * N;
        store_out_val(out_ptr, ob + r0 +  0, y0, out_dtype);
        store_out_val(out_ptr, ob + r0 + 32, y1, out_dtype);
        store_out_val(out_ptr, ob + r0 + 64, y2, out_dtype);
        store_out_val(out_ptr, ob + r0 + 96, y3, out_dtype);
    }
}

// ============================================================================
// Kernel 5B: Coalesced plain8 Dequantizer (for M > 16 Prefill cuBLAS Tensor Cores)
// ============================================================================

__global__ void fitq2_dequant_plain8_kernel(
    const uint8_t* __restrict__ u8_ptr,
    const float*   __restrict__ s_row_ptr,
    void*          __restrict__ out_ptr,
    int N, int K, int out_dtype
) {
    const int k16 = K >> 4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * k16;
    if (idx >= total) return;

    const int r  = static_cast<int>(idx / k16);
    const int c  = static_cast<int>(idx - static_cast<size_t>(r) * k16) << 4;
    const float sr = load_ro(s_row_ptr + r);
    const size_t off = static_cast<size_t>(r) * K + c;
    const uint4 wv = load_ro(reinterpret_cast<const uint4*>(u8_ptr + off));
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u;
    if (out_dtype == 0 && aligned16) {
        uint16_t tmp[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = ws[q];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                tmp[q * 4 + b] = f32_to_bf16_rn((static_cast<float>((w >> (b * 8)) & 0xFFu) - 128.0f) * sr);
            }
        }
        uint4 v0, v1;
        memcpy(&v0, tmp + 0, 16);
        memcpy(&v1, tmp + 8, 16);
        uint4* dst128 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + off);
        dst128[0] = v0;
        dst128[1] = v1;
        return;
    }
    if (out_dtype == 1 && aligned16) {
        uint16_t tmp[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = ws[q];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                tmp[q * 4 + b] = __half_as_ushort(f32_to_f16_safe_rn((static_cast<float>((w >> (b * 8)) & 0xFFu) - 128.0f) * sr));
            }
        }
        uint4 v0, v1;
        memcpy(&v0, tmp + 0, 16);
        memcpy(&v1, tmp + 8, 16);
        uint4* dst128 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + off);
        dst128[0] = v0;
        dst128[1] = v1;
        return;
    }
    if (out_dtype == 2 && aligned16) {
        float4* dst128 = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = ws[q];
            float4 fv;
            fv.x = (static_cast<float>((w >>  0) & 0xFFu) - 128.0f) * sr;
            fv.y = (static_cast<float>((w >>  8) & 0xFFu) - 128.0f) * sr;
            fv.z = (static_cast<float>((w >> 16) & 0xFFu) - 128.0f) * sr;
            fv.w = (static_cast<float>((w >> 24) & 0xFFu) - 128.0f) * sr;
            dst128[q] = fv;
        }
        return;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w = ws[q];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float val = (static_cast<float>((w >> (b * 8)) & 0xFFu) - 128.0f) * sr;
            store_out_val(out_ptr, off + q * 4 + b, val, out_dtype);
        }
    }
}

// ============================================================================
// Kernel 6A: Coalesced 8-Lane Sub-Warp Symmetric Per-Row INT8 (W8A16) GEMV
//            Zero activation quantization error, 1-launch, CUDA-Graph safe!
// ============================================================================

template<int M_TILE, int IN_DTYPE>
__global__ void fitq2_int8row_sym_gemv_kernel(
    const void*   __restrict__ x_ptr,      // [M, K] bf16 / fp16 / fp32
    const int8_t* __restrict__ w_s8_ptr,   // [N, K] int8
    const float*  __restrict__ scale_ptr,  // [N] fp32
    void*         __restrict__ out_ptr,    // [M, N] out_dtype (sk==1) or [sk, M, N] fp32 (sk>1)
    int M, int N, int K, int split_k, int out_dtype
) {
    const int tid    = threadIdx.x;        // 0..255 (32 sub-warps of 8 lanes)
    const int sub_id = tid >> 3;           // 0..31
    const int lane8  = tid & 7;            // 0..7
    const int r      = blockIdx.x * 32 + sub_id;
    const int sk     = blockIdx.y;
    const int m_base = blockIdx.z * M_TILE;
    const int m_len  = min(M_TILE, M - m_base);
    if (m_len <= 0) return;

    const int n_blk      = K >> 7; // 128 elements per K-step (8 lanes * 16 elems/lane)
    const int blk_per_sk = (n_blk + split_k - 1) / split_k;
    const int b_start    = sk * blk_per_sk;
    const int b_end      = min(n_blk, b_start + blk_per_sk);

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    const int8_t* w_row = (r < N) ? (w_s8_ptr + static_cast<size_t>(r) * K) : nullptr;

    for (int b = b_start; b < b_end; ++b) {
        const size_t k_off = (static_cast<size_t>(b) << 7) + (static_cast<size_t>(lane8) << 4);
        const uint4 wv = (r < N)
            ? load_ro(reinterpret_cast<const uint4*>(w_row + k_off))
            : make_uint4(0u, 0u, 0u, 0u);
        int8_t wb[16];
        memcpy(wb, &wv, 16);
        float wf[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            wf[i] = static_cast<float>(wb[i]);
        }

#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_len) {
                const size_t x_off = static_cast<size_t>(m_base + m) * K + k_off;
                if constexpr (IN_DTYPE == 0) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const bf16_t*>(x_ptr) + x_off);
                    const uint4 xv[2] = {load_ro(xp), load_ro(xp + 1)};
                    bf162_t xb[8];
                    memcpy(xb, xv, 32);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800) && !defined(__HIP_DEVICE_COMPILE__)
                        const float2 xf2 = make_float2(__bfloat162float(xb[p].x), __bfloat162float(xb[p].y));
#else
                        const float2 xf2 = __bfloat1622float2(xb[p]);
#endif
                        acc[m] = fmaf(xf2.x, wf[p * 2 + 0], acc[m]);
                        acc[m] = fmaf(xf2.y, wf[p * 2 + 1], acc[m]);
                    }
                } else if constexpr (IN_DTYPE == 1) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __half*>(x_ptr) + x_off);
                    const uint4 xv[2] = {load_ro(xp), load_ro(xp + 1)};
                    __half2 xh[8];
                    memcpy(xh, xv, 32);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float2 xf2 = __half22float2(xh[p]);
                        acc[m] = fmaf(xf2.x, wf[p * 2 + 0], acc[m]);
                        acc[m] = fmaf(xf2.y, wf[p * 2 + 1], acc[m]);
                    }
                } else {
                    const float4* xp = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(x_ptr) + x_off);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 xf4 = load_ro(xp + q);
                        acc[m] = fmaf(xf4.x, wf[q * 4 + 0], acc[m]);
                        acc[m] = fmaf(xf4.y, wf[q * 4 + 1], acc[m]);
                        acc[m] = fmaf(xf4.z, wf[q * 4 + 2], acc[m]);
                        acc[m] = fmaf(xf4.w, wf[q * 4 + 3], acc[m]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        float s = acc[m];
        s += shfl_xor_8(s, 4);
        s += shfl_xor_8(s, 2);
        s += shfl_xor_8(s, 1);
        if (lane8 == 0 && m < m_len && r < N) {
            if (split_k > 1) {
                const size_t pb = (static_cast<size_t>(sk) * M + (m_base + m)) * N;
                reinterpret_cast<float*>(out_ptr)[pb + r] = s;
            } else {
                const float sc = load_ro(scale_ptr + r);
                store_out_val(out_ptr, static_cast<size_t>(m_base + m) * N + r, s * sc, out_dtype);
            }
        }
    }
}

__global__ void fitq2_int8row_sym_splitk_reduce_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ scale_ptr,
    void*        __restrict__ out_ptr,
    int M, int N, int split_k, int out_dtype
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / N);
    const int r = static_cast<int>(idx - static_cast<size_t>(m) * N);
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        s += partials[(static_cast<size_t>(sk) * M + m) * N + r];
    }
    store_out_val(out_ptr, idx, s * load_ro(scale_ptr + r), out_dtype);
}

// ============================================================================
// Kernel 6B: Coalesced Symmetric Per-Row INT8 Dequantizer (for M > 16 Prefill)
// ============================================================================

__global__ void fitq2_dequant_int8row_sym_kernel(
    const int8_t* __restrict__ w_s8_ptr,
    const float*  __restrict__ scale_ptr,
    void*         __restrict__ out_ptr,
    int N, int K, int out_dtype
) {
    const int k16 = K >> 4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * k16;
    if (idx >= total) return;

    const int r = static_cast<int>(idx / k16);
    const int c = static_cast<int>(idx - static_cast<size_t>(r) * k16) << 4;
    const float sr = load_ro(scale_ptr + r);
    const size_t off = static_cast<size_t>(r) * K + c;
    const uint4 wv = load_ro(reinterpret_cast<const uint4*>(w_s8_ptr + off));
    int8_t wb[16];
    memcpy(wb, &wv, 16);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u;
    if (out_dtype == 0 && aligned16) {
        uint16_t tmp[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) tmp[i] = f32_to_bf16_rn(static_cast<float>(wb[i]) * sr);
        uint4 v0, v1;
        memcpy(&v0, tmp + 0, 16);
        memcpy(&v1, tmp + 8, 16);
        uint4* dst128 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + off);
        dst128[0] = v0;
        dst128[1] = v1;
        return;
    }
    if (out_dtype == 1 && aligned16) {
        uint16_t tmp[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) tmp[i] = __half_as_ushort(f32_to_f16_safe_rn(static_cast<float>(wb[i]) * sr));
        uint4 v0, v1;
        memcpy(&v0, tmp + 0, 16);
        memcpy(&v1, tmp + 8, 16);
        uint4* dst128 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_ptr) + off);
        dst128[0] = v0;
        dst128[1] = v1;
        return;
    }
    if (out_dtype == 2 && aligned16) {
        float4* dst128 = reinterpret_cast<float4*>(reinterpret_cast<float*>(out_ptr) + off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 fv;
            fv.x = static_cast<float>(wb[q * 4 + 0]) * sr;
            fv.y = static_cast<float>(wb[q * 4 + 1]) * sr;
            fv.z = static_cast<float>(wb[q * 4 + 2]) * sr;
            fv.w = static_cast<float>(wb[q * 4 + 3]) * sr;
            dst128[q] = fv;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        store_out_val(out_ptr, off + i, static_cast<float>(wb[i]) * sr, out_dtype);
    }
}

// ============================================================================
// Dispatch Helpers
// ============================================================================

template<int CODE_ID>
void launch_linear_gemv(
    const uint32_t* aq, const float* sc, const int32_t* sa,
    const uint32_t* streams, const float* s_row, const int8_t* sout,
    void* out, int M, int N, int K, int split_k, int rot_out, int out_dtype,
    gpu_stream_t stream
) {
    const int grid_n = (N + 127) >> 7;
    if (M <= 1) {
        dim3 grid(grid_n, split_k, 1);
        fitq2_linear_gemv_kernel<CODE_ID, 1><<<grid, 128, 0, stream>>>(
            aq, sc, sa, streams, s_row, sout, out, M, N, K, split_k, rot_out, out_dtype);
    } else if (M == 2) {
        dim3 grid(grid_n, split_k, 1);
        fitq2_linear_gemv_kernel<CODE_ID, 2><<<grid, 128, 0, stream>>>(
            aq, sc, sa, streams, s_row, sout, out, M, N, K, split_k, rot_out, out_dtype);
    } else {
        dim3 grid(grid_n, split_k, (M + 3) >> 2);
        fitq2_linear_gemv_kernel<CODE_ID, 4><<<grid, 128, 0, stream>>>(
            aq, sc, sa, streams, s_row, sout, out, M, N, K, split_k, rot_out, out_dtype);
    }
}

template<int CODE_ID>
void launch_moe_direct(
    const uint32_t* aq, const float* sc, const int32_t* sa, const int64_t* eids,
    const uint32_t* streams, const float* s_row, const int8_t* sout,
    void* out, int P, int N, int K, int tok_div, int split_k, int rot_out, int out_dtype,
    gpu_stream_t stream
) {
    dim3 grid((N + 127) >> 7, split_k, P);
    fitq2_moe_gemv_direct_kernel<CODE_ID><<<grid, 128, 0, stream>>>(
        aq, sc, sa, eids, streams, s_row, sout, out, P, N, K, tok_div, split_k, rot_out, out_dtype);
}

template<int CODE_ID>
void launch_moe_grouped(
    const uint32_t* aq, const float* sc, const int32_t* sa, const int32_t* idx,
    const int32_t* teid, const int32_t* tstart, const int32_t* tlen, const int32_t* ntiles,
    const uint32_t* streams, const float* s_row, const int8_t* sout, void* out,
    int N, int K, int rot_out, int out_dtype, int use_tok_idx, int grid_y,
    gpu_stream_t stream
) {
    dim3 grid((N + 127) >> 7, grid_y, 1);
    if (use_tok_idx) {
        fitq2_moe_grouped_gemv_kernel<CODE_ID, 1><<<grid, 128, 0, stream>>>(
            aq, sc, sa, idx, teid, tstart, tlen, ntiles, streams, s_row, sout, out, N, K, rot_out, out_dtype);
    } else {
        fitq2_moe_grouped_gemv_kernel<CODE_ID, 0><<<grid, 128, 0, stream>>>(
            aq, sc, sa, idx, teid, tstart, tlen, ntiles, streams, s_row, sout, out, N, K, rot_out, out_dtype);
    }
}

template<int CODE_ID>
void launch_dequant_tiles(
    const uint32_t* streams, const float* s_row, float unit, void* out,
    int E, int N, int K, int out_dtype, gpu_stream_t stream
) {
    dim3 grid((N + 127) >> 7, K >> 4, E);
    fitq2_dequant_tiles_kernel<CODE_ID><<<grid, 128, 0, stream>>>(
        streams, s_row, unit, out, E, N, K, out_dtype);
}


} // namespace fitq2_kernels
