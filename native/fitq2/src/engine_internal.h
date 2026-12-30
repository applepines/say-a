// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
// Internal helpers shared across Drama3Engine implementation units.
#pragma once

#include "say_a/engine.h"
#include "say_a/gpu_compat.h"
#include "say_a/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace say_a::fitq2 {
namespace engine_detail {

#define ENG_CHECK_CUDA(expr)                                                              \
    do {                                                                                  \
        cudaError_t _e = (expr);                                                          \
        if (_e != cudaSuccess) {                                                          \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e) \
                                     + " at " #expr);                                     \
        }                                                                                 \
    } while (0)

inline int choose_split_k_moe(int P, int N, int K) noexcept {
    int n_blk = K >> 7;
    if (n_blk <= 1) return 1;
    int grid_n = (N + 127) >> 7;
    int base = grid_n * P;
#if defined(SAY_A_USE_HIP)
    // On AMD RDNA/CDNA, sk=4 across P=8 active experts keeps all WGPs saturated during tail waves
    // and improves L2 activation reuse (measured +11-14% across fq1p75..fq4p5 on gfx1200).
    if (base >= 256) return 1;
    for (int cand : {4, 2}) {
        if (cand <= n_blk && n_blk >= cand * 2 && base * cand <= 1024) return cand;
    }
    return 1;
#else
    if (base >= 216) return 1;
    for (int cand : {4, 2}) {
        if (cand <= n_blk && n_blk >= cand * 2 && base * cand <= 432) return cand;
    }
    return 1;
#endif
}

inline float bf16_to_f32_host(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_f32_host(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

inline void dev_to_f32_append(const void* d_ptr, size_t n, int dtype, std::vector<float>& dst) {
    size_t old_sz = dst.size();
    dst.resize(old_sz + n);
    if (dtype == DTYPE_FP32) {
        ENG_CHECK_CUDA(cudaMemcpy(dst.data() + old_sz, d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        return;
    }
    std::vector<uint16_t> raw(n);
    ENG_CHECK_CUDA(cudaMemcpy(raw.data(), d_ptr, n * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        dst[old_sz + i] = (dtype == DTYPE_BF16) ? bf16_to_f32_host(raw[i]) : fp16_to_f32_host(raw[i]);
    }
}

using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

} // namespace engine_detail
} // namespace say_a::fitq2
