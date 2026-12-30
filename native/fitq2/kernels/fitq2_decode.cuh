// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// FITQ 2.0 Zero-LUT Bit-Exact Tile Row Decoder for all supported quantization codes.
// Dual-compiled (__host__ __device__) so the exact same implementation passes host unit tests
// and executes at peak throughput inside CUDA and AMD HIP GPU kernels.
#pragma once

#include <stdint.h>

#if !defined(__CUDACC__) && !defined(__HIPCC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#ifdef _MSC_VER
#define __forceinline__ __forceinline
#else
#define __forceinline__ inline __attribute__((always_inline))
#endif
#endif
#endif

namespace fitq2 {

// Frozen FITQ 2.0 32-bit wrapping hash constants (FORMAT.md §2).
__host__ __device__ __forceinline__ constexpr uint32_t k0_of(int ph) {
    return (ph == 0) ? 0xA4B0A0D3u
         : ((ph == 1) ? 0x56A38BFBu
         : ((ph == 2) ? 0x67BC822Du : 0xED744423u));
}

__host__ __device__ __forceinline__ constexpr uint32_t k1_of(int ph) {
    return (ph == 0) ? 0xCA260199u
         : ((ph == 1) ? 0xE0A3BAE7u
         : ((ph == 2) ? 0x30541CA5u : 0x6764AA37u));
}

enum CodeId : int {
    CODE_FQ0P5  = 0,
    CODE_FQ0P75 = 1,
    CODE_FQ1    = 2,
    CODE_FQ1P25 = 3,
    CODE_FQ1P5  = 4,
    CODE_FQ1P75 = 5,
    CODE_FQ2    = 6,
    CODE_FQ2P5  = 7,
    CODE_FQ3    = 8,
    CODE_FQ3P5  = 9,
    CODE_FQ4    = 10,
    CODE_FQ4P5  = 11,
    CODE_FQ5    = 12,
    CODE_FQ5P5  = 13,
    CODE_FQ6    = 14,
    NUM_CODES   = 15,
};

template<int CODE_ID>
struct CodeTraits;

#define DEFINE_FITQ2_TRAITS(ID, V_, L_, KSC_, FB_, SC_, DEL_, MODE_, WC_, WF_, W_, CEN_) \
template<> struct CodeTraits<ID> {                                                       \
    static constexpr int V       = (V_);                                                 \
    static constexpr int L       = (L_);                                                 \
    static constexpr int KS_C    = (KSC_);                                               \
    static constexpr int F_BITS  = (FB_);                                                \
    static constexpr int SC      = (SC_);                                                \
    static constexpr int DELTA   = (DEL_);                                               \
    static constexpr int MODE_ID = (MODE_);                                              \
    static constexpr int W_C     = (WC_);                                                \
    static constexpr int W_F     = (WF_);                                                \
    static constexpr int W       = (W_);                                                 \
    static constexpr float CENTRE = (CEN_);                                              \
};

DEFINE_FITQ2_TRAITS(CODE_FQ0P5,  16, 32,  8, 0, 1, 0, 19,  4,  0,  4,   1.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ0P75, 16, 32, 12, 0, 1, 0, 17,  6,  0,  6,   1.0f)
DEFINE_FITQ2_TRAITS(CODE_FQ1,     8, 32,  8, 0, 1, 0, 16,  8,  0,  8,   7.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ1P25,  8, 32, 10, 0, 1, 0,  1, 10,  0, 10,  15.0f)
DEFINE_FITQ2_TRAITS(CODE_FQ1P5,   8, 32, 12, 0, 1, 0,  1, 12,  0, 12,  15.0f)
DEFINE_FITQ2_TRAITS(CODE_FQ1P75,  4, 32,  7, 0, 1, 0,  1, 14,  0, 14,  15.0f)
DEFINE_FITQ2_TRAITS(CODE_FQ2,     4, 32,  8, 0, 1, 0,  2, 16,  0, 16,  22.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ2P5,   4, 32, 10, 0, 1, 0,  2, 20,  0, 20,  22.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ3,     4, 32,  8, 1, 1, 8,  1, 16,  8, 24,  19.0f)
DEFINE_FITQ2_TRAITS(CODE_FQ3P5,   4, 24,  6, 2, 1, 4,  1, 12, 16, 28,  21.0f)
DEFINE_FITQ2_TRAITS(CODE_FQ4,     4, 32,  8, 2, 1, 4,  2, 16, 16, 32,  28.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ4P5,   4, 32, 10, 2, 1, 4,  2, 20, 16, 36,  28.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ5,     4, 32,  8, 3, 4, 7,  2, 16, 24, 40, 114.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ5P5,   4, 24,  6, 4, 3, 4,  2, 12, 32, 44,  97.5f)
DEFINE_FITQ2_TRAITS(CODE_FQ6,     4, 32,  8, 4, 3, 4,  3, 16, 32, 48, 120.0f)

#undef DEFINE_FITQ2_TRAITS

__host__ __device__ __forceinline__ int code_words(int code_id) {
    static constexpr int TBL[NUM_CODES] = {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48};
    return (code_id >= 0 && code_id < NUM_CODES) ? TBL[code_id] : 0;
}

__host__ __device__ __forceinline__ float code_centre(int code_id) {
    static constexpr float TBL[NUM_CODES] = {
        1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
        19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f
    };
    return (code_id >= 0 && code_id < NUM_CODES) ? TBL[code_id] : 0.0f;
}

// Return ((uint64_t(hi) << 32) | uint64_t(lo)) >> sh for sh in 0..31.
__host__ __device__ __forceinline__ uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, sh);
#elif defined(__CUDA_ARCH__)
    uint32_t d;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
#else
    const uint64_t win = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(win >> sh);
#endif
}

template<int L, int KS_C, int W_C>
__host__ __device__ __forceinline__ uint32_t extract_coarse_state(const uint32_t* tile, int t) {
    const int end_bit = (t + 1) * KS_C;
    const int word    = (end_bit - 1) >> 5;
    const int prev    = (word == 0) ? (W_C - 1) : (word - 1);
    const uint32_t sh = static_cast<uint32_t>((-end_bit) & 31);
    uint32_t st = funnel_r(tile[word], tile[prev], sh);
    if constexpr (L < 32) {
        st &= ((1u << L) - 1u);
    }
    return st;
}

__host__ __device__ __forceinline__ uint32_t q2_packed(uint32_t x) {
    return x - 15u * ((x >> 4) & 0x0F0F0F0Fu);
}

template<int MODE_ID, int PH>
__host__ __device__ __forceinline__ uint32_t eval_coarse_v4(uint32_t st) {
    constexpr uint32_t k0 = k0_of(PH);
    constexpr uint32_t k1 = k1_of(PH);
    const uint32_t A = st * k0;
    if constexpr (MODE_ID == 1) {
        return q2_packed(A);
    } else if constexpr (MODE_ID == 2) {
        const uint32_t B = st * k1;
        return q2_packed(A) + (B & 0x0F0F0F0Fu);
    } else {
        const uint32_t B = st * k1;
        return q2_packed(A) + q2_packed(B);
    }
}

// Decode ONE row `lr` (0..15) of a 16x16 FITQ 2.0 tile `tile[0..W-1]` into 4 packed uint32 words
// `(w0, w1, w2, w3)` holding 16 uint8 code values q[0..15] (cols 0..3, 4..7, 8..11, 12..15).
// Byte `e` (bits 8*e .. 8*e+7) of `w_q` is exact unsigned q value at col `4*q + e` (0..240).
template<int CODE_ID>
__host__ __device__ __forceinline__ void decode_tile_row(
    const uint32_t* __restrict__ tile,
    int lr,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3
) {
    using T = CodeTraits<CODE_ID>;

    if constexpr (T::V == 16) {
        // fq0p5 (mode 19, kS_c=8, W_c=4) and fq0p75 (mode 17, kS_c=12, W_c=6): 1 step per row!
        const uint32_t st = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, lr);
        const uint32_t k0 = k0_of(lr & 3);
        uint32_t A = st * k0;
        if constexpr (T::MODE_ID == 17) {
            A = A - ((A >> 1) & 0x55555555u);
        }
        w0 = A & 0x03030303u;
        w1 = (A >> 2) & 0x03030303u;
        w2 = (A >> 4) & 0x03030303u;
        w3 = (A >> 6) & 0x03030303u;
    } else if constexpr (T::V == 8) {
        // fq1 (mode 16, kS_c=8), fq1p25 (mode 1, kS_c=10), fq1p5 (mode 1, kS_c=12): 2 steps per row!
        const uint32_t s0 = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, 2 * lr);
        const uint32_t s1 = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, 2 * lr + 1);
        const bool odd = (lr & 1) != 0;
        const uint32_t k0_a = odd ? k0_of(2) : k0_of(0);
        const uint32_t k0_b = odd ? k0_of(3) : k0_of(1);
        if constexpr (T::MODE_ID == 16) {
            const uint32_t A0 = s0 * k0_a;
            const uint32_t A1 = s1 * k0_b;
            w0 = A0 & 0x0F0F0F0Fu;
            w1 = (A0 >> 4) & 0x0F0F0F0Fu;
            w2 = A1 & 0x0F0F0F0Fu;
            w3 = (A1 >> 4) & 0x0F0F0F0Fu;
        } else {
            const uint32_t k1_a = odd ? k1_of(2) : k1_of(0);
            const uint32_t k1_b = odd ? k1_of(3) : k1_of(1);
            w0 = q2_packed(s0 * k0_a);
            w1 = q2_packed(s0 * k1_a);
            w2 = q2_packed(s1 * k0_b);
            w3 = q2_packed(s1 * k1_b);
        }
    } else {
        // V == 4 (fq1p75 .. fq6): 4 steps per row with fixed compile-time phases 0, 1, 2, 3!
        uint32_t s0, s1, s2, s3;
        if constexpr (T::KS_C == 8 && T::L == 32 && T::W_C == 16) {
            // Ultra-fast 2-load path for fq2, fq3, fq4, fq5, fq6!
            const uint32_t lo = tile[lr];
            const uint32_t hi = tile[(lr - 1) & 15];
            s0 = funnel_r(lo, hi, 24u);
            s1 = funnel_r(lo, hi, 16u);
            s2 = funnel_r(lo, hi,  8u);
            s3 = lo;
        } else {
            const int t0 = lr << 2;
            s0 = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, t0 + 0);
            s1 = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, t0 + 1);
            s2 = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, t0 + 2);
            s3 = extract_coarse_state<T::L, T::KS_C, T::W_C>(tile, t0 + 3);
        }

        const uint32_t c0 = eval_coarse_v4<T::MODE_ID, 0>(s0);
        const uint32_t c1 = eval_coarse_v4<T::MODE_ID, 1>(s1);
        const uint32_t c2 = eval_coarse_v4<T::MODE_ID, 2>(s2);
        const uint32_t c3 = eval_coarse_v4<T::MODE_ID, 3>(s3);

        if constexpr (T::F_BITS == 0) {
            w0 = c0; w1 = c1; w2 = c2; w3 = c3;
        } else {
            const uint32_t* wf = tile + T::W_C;
            if constexpr (T::F_BITS == 1) {
                // fq3: sc=1, delta=8
                uint32_t u = wf[lr >> 1] >> ((lr & 1) ? 4u : 0u);
                w0 = c0 + ((u & 0x01010101u) << 3);
                w1 = c1 + (((u >> 1) & 0x01010101u) << 3);
                w2 = c2 + (((u >> 2) & 0x01010101u) << 3);
                w3 = c3 + (((u >> 3) & 0x01010101u) << 3);
            } else if constexpr (T::F_BITS == 2) {
                // fq3p5, fq4, fq4p5: sc=1, delta=4
                const uint32_t u = wf[lr];
                w0 = c0 + ((u << 2) & 0x0C0C0C0Cu);
                w1 = c1 + (u & 0x0C0C0C0Cu);
                w2 = c2 + ((u >> 2) & 0x0C0C0C0Cu);
                w3 = c3 + ((u >> 4) & 0x0C0C0C0Cu);
            } else if constexpr (T::F_BITS == 3) {
                // fq5: sc=4, delta=7
                const int g = lr >> 1;
                uint32_t f0, f1, f2, f3;
                if ((lr & 1) == 0) {
                    const uint32_t u0 = wf[3 * g + 0];
                    const uint32_t u1 = wf[3 * g + 1];
                    f0 = u0 & 0x07070707u;
                    f1 = (u0 >> 3) & 0x07070707u;
                    f2 = u1 & 0x07070707u;
                    f3 = (u1 >> 3) & 0x07070707u;
                } else {
                    const uint32_t u0 = wf[3 * g + 0];
                    const uint32_t u1 = wf[3 * g + 1];
                    const uint32_t u2 = wf[3 * g + 2];
                    f0 = u2 & 0x07070707u;
                    f1 = (u2 >> 3) & 0x07070707u;
                    f2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    f3 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                }
                w0 = (c0 << 2) + 7u * f0;
                w1 = (c1 << 2) + 7u * f1;
                w2 = (c2 << 2) + 7u * f2;
                w3 = (c3 << 2) + 7u * f3;
            } else {
                // f_bits == 4 (fq5p5, fq6): sc=3, delta=4
                const uint32_t u0 = wf[2 * lr + 0];
                const uint32_t u1 = wf[2 * lr + 1];
                w0 = 3u * c0 + ((u0 & 0x0F0F0F0Fu) << 2);
                w1 = 3u * c1 + (((u0 >> 4) & 0x0F0F0F0Fu) << 2);
                w2 = 3u * c2 + ((u1 & 0x0F0F0F0Fu) << 2);
                w3 = 3u * c3 + (((u1 >> 4) & 0x0F0F0F0Fu) << 2);
            }
        }
    }
}

#define FITQ2_DISPATCH_CODE(CODE_ID_VAL, FN, ...)            \
    switch (CODE_ID_VAL) {                                   \
        case ::fitq2::CODE_FQ0P5:  FN<::fitq2::CODE_FQ0P5>(__VA_ARGS__);  break; \
        case ::fitq2::CODE_FQ0P75: FN<::fitq2::CODE_FQ0P75>(__VA_ARGS__); break; \
        case ::fitq2::CODE_FQ1:    FN<::fitq2::CODE_FQ1>(__VA_ARGS__);    break; \
        case ::fitq2::CODE_FQ1P25: FN<::fitq2::CODE_FQ1P25>(__VA_ARGS__); break; \
        case ::fitq2::CODE_FQ1P5:  FN<::fitq2::CODE_FQ1P5>(__VA_ARGS__);  break; \
        case ::fitq2::CODE_FQ1P75: FN<::fitq2::CODE_FQ1P75>(__VA_ARGS__); break; \
        case ::fitq2::CODE_FQ2:    FN<::fitq2::CODE_FQ2>(__VA_ARGS__);    break; \
        case ::fitq2::CODE_FQ2P5:  FN<::fitq2::CODE_FQ2P5>(__VA_ARGS__);  break; \
        case ::fitq2::CODE_FQ3:    FN<::fitq2::CODE_FQ3>(__VA_ARGS__);    break; \
        case ::fitq2::CODE_FQ3P5:  FN<::fitq2::CODE_FQ3P5>(__VA_ARGS__);  break; \
        case ::fitq2::CODE_FQ4:    FN<::fitq2::CODE_FQ4>(__VA_ARGS__);    break; \
        case ::fitq2::CODE_FQ4P5:  FN<::fitq2::CODE_FQ4P5>(__VA_ARGS__);  break; \
        case ::fitq2::CODE_FQ5:    FN<::fitq2::CODE_FQ5>(__VA_ARGS__);    break; \
        case ::fitq2::CODE_FQ5P5:  FN<::fitq2::CODE_FQ5P5>(__VA_ARGS__);  break; \
        case ::fitq2::CODE_FQ6:    FN<::fitq2::CODE_FQ6>(__VA_ARGS__);    break; \
        default: break;                                      \
    }

} // namespace fitq2
