// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
// Shared private CUDA/HIP FP16/BF16 device load/store helpers.
#pragma once

#include "say_a/gpu_compat.h"

#include <cmath>

namespace say_a::fitq2::gpu_detail {

template <typename T>
__device__ __forceinline__ float load_f32(const T* p) {
    return static_cast<float>(*p);
}
template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}
template <>
__device__ __forceinline__ float load_f32<__half>(const __half* p) {
    return __half2float(*p);
}

template <typename T>
__device__ __forceinline__ void store_f32(T* p, float v) {
    *p = static_cast<T>(v);
}
template <>
__device__ __forceinline__ void store_f32<__nv_bfloat16>(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16(v);
}
template <>
__device__ __forceinline__ void store_f32<__half>(__half* p, float v) {
    *p = isnan(v) ? __float2half_rn(v) : __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, v)));
}

} // namespace say_a::fitq2::gpu_detail
