// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
// Shared device math helpers for Drama 3 layer CUDA/HIP kernels.
#pragma once

#include "say_a/ops.h"
#include "fp_helpers.cuh"

#include <cmath>
#include <cstdint>

namespace say_a::fitq2 {
namespace ops_detail {

using gpu_detail::load_f32;
using gpu_detail::store_f32;

template <typename T>
__device__ __forceinline__ float round_to_dtype_f32(float v) {
    return v;
}
template <>
__device__ __forceinline__ float round_to_dtype_f32<__nv_bfloat16>(float v) {
    return __bfloat162float(__float2bfloat16(v));
}
template <>
__device__ __forceinline__ float round_to_dtype_f32<__half>(float v) {
    return __half2float(isnan(v) ? __float2half_rn(v) : __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, v))));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    // Matches torch.nn.functional.softplus (beta=1, threshold=20)
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += gpu_shfl_xor_32(v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, gpu_shfl_xor_32(v, off));
    }
    return v;
}

template <int NWARPS>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < NWARPS) ? smem[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

template <int NWARPS>
__device__ __forceinline__ float block_max(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = -3.402823466e+38f;
    if (wid == 0) {
        out = (lane < NWARPS) ? smem[lane] : -3.402823466e+38f;
        out = warp_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}


} // namespace ops_detail
} // namespace say_a::fitq2
