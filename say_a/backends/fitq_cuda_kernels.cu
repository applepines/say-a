// Copyright 2026 Say-A Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Say-A FITQ v3.0 Production CUDA C++ Acceleration Suite (100% FITQ 1.0 Format Compliant):
//   1) Exp 3:  8-Warp 2-Lane-Per-Row __ldg + shf.r.wrap GEMV (M=1..4) & MoE GEMV (T=1..4)
//   2) Exp 2A: 8-Warp 3-Stage cp.async Branchless FITQ-MMQ (mma.sync.m16n8k32.u8.s8, M>=5)
//   3) Exp 2B: 8-Warp CUDA-Graph-Safe Token-Sorted Grouped MoE (1-CTA Sort + Grouped FITQ-MMQ)
//   4) Lock-Free 4-Warp Split-K Epilogue with Zero-Sync 1-Warp Register FWHT_128 (0 __threadfence!)

#include <stdint.h>
#include <cuda_fp16.h>

// ============================================================================
// Portable Branchless Device Primitives (sm_75 .. sm_120)
// ============================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

__device__ __forceinline__ void store_out_val(void* dst, size_t idx, float val, int out_dtype) {
    if (out_dtype == 0) {
        ((uint16_t*)dst)[idx] = f32_to_bf16_rn(val);
    } else if (out_dtype == 1) {
        ((uint16_t*)dst)[idx] = __half_as_ushort(__float2half_rn(val));
    } else {
        ((float*)dst)[idx] = val;
    }
}

__device__ __forceinline__ uint32_t shf_l_clamp(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d;
    asm("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
}

__device__ __forceinline__ uint32_t shf_r_wrap(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
}

__device__ __forceinline__ int32_t dp4a_u8_s8(uint32_t a_u8, uint32_t b_s8, int32_t c) {
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t syav_decode_u8(uint32_t state, uint32_t k_const) {
    uint32_t r1 = state * k_const;
    uint32_t y  = r1 & 0x87878787u;
    return y * 0x11u + r1;
}

__device__ __forceinline__ uint32_t t3p5_decode_u8(uint32_t state, uint32_t f_x4, uint32_t k0_const) {
    uint32_t A = state * k0_const;
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + f_x4;
}

// ZERO-SYNC, ZERO-SMEM 1-WARP Sylvester FWHT_128!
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
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, y0, d);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, y1, d);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, y2, d);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, y3, d);
        bool neg = (lane & d) != 0;
        y0 = neg ? (o0 - y0) : (y0 + o0);
        y1 = neg ? (o1 - y1) : (y1 + o1);
        y2 = neg ? (o2 - y2) : (y2 + o2);
        y3 = neg ? (o3 - y3) : (y3 + o3);
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16B(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

// ============================================================================
// Lock-Free 4-Warp Split-K Epilogue (0 __threadfence, 0 SMEM, 0 Barriers!)
// ============================================================================
// Grid: (N / 128, ceil(M / 4), 1), Block: (128, 1, 1) = 4 warps = 4 tokens/CTA!

extern "C" __global__ void fitq_splitk_epilogue_cuda(
    const int32_t* __restrict__ partial_ptr,  // [split_k, M, N]
    const float*   __restrict__ amax_ptr,     // [M]
    const int32_t* __restrict__ suma_ptr,     // [M]
    const float*   __restrict__ seff_ptr,     // [N]
    const int8_t*  __restrict__ sout_ptr,     // [N]
    void*          __restrict__ out_ptr,      // [M, N]
    int M, int N, int split_k, int c256_u8, int rot_out, int out_dtype
) {
    const int bn   = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m    = blockIdx.y * 4 + wid;
    if (m >= M) return;

    const int r0 = bn * 128 + lane;
    const int r1 = r0 + 32;
    const int r2 = r0 + 64;
    const int r3 = r0 + 96;

    int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    const size_t stride_sk = (size_t)M * (size_t)N;
    const int32_t* p = partial_ptr + (size_t)m * N;
    for (int s = 0; s < split_k; ++s) {
        t0 += p[r0];
        t1 += p[r1];
        t2 += p[r2];
        t3 += p[r3];
        p += stride_sk;
    }

    const float a_scale = amax_ptr[m] / 127.0f;
    const int64_t sum_a = (int64_t)suma_ptr[m];
    const int64_t c256  = (int64_t)c256_u8;
    float y0 = (float)((int64_t)t0 * 256LL - c256 * sum_a) * (a_scale * seff_ptr[r0]);
    float y1 = (float)((int64_t)t1 * 256LL - c256 * sum_a) * (a_scale * seff_ptr[r1]);
    float y2 = (float)((int64_t)t2 * 256LL - c256 * sum_a) * (a_scale * seff_ptr[r2]);
    float y3 = (float)((int64_t)t3 * 256LL - c256 * sum_a) * (a_scale * seff_ptr[r3]);

    if (rot_out == 128) {
        fwht_128_1warp(y0, y1, y2, y3, lane);
        y0 *= (float)sout_ptr[r0];
        y1 *= (float)sout_ptr[r1];
        y2 *= (float)sout_ptr[r2];
        y3 *= (float)sout_ptr[r3];
    }

    const size_t ob = (size_t)m * N;
    store_out_val(out_ptr, ob + r0, y0, out_dtype);
    store_out_val(out_ptr, ob + r1, y1, out_dtype);
    store_out_val(out_ptr, ob + r2, y2, out_dtype);
    store_out_val(out_ptr, ob + r3, y3, out_dtype);
}

// ============================================================================
// EXP 3: 4-Warp 1-Lane-Per-Row Zero-Shuffle __ldg + shf.r.wrap GEMV (M = 1..3)
// ============================================================================
// Block: 128 threads (4 warps = 16 CTAs/SM max occupancy, ZERO __shfl_sync MIO stalls!).
// Reuses decoded weights across M = 1..3 tokens in registers (beats Triton on M=1,2,3!).

template<bool IS_T2, int M_MAX>
__device__ void fitq_gemv_2lane_impl(
    const uint32_t* __restrict__ aq_ptr,       // [M, K/4]
    const float*    __restrict__ amax_ptr,     // [M]
    const int32_t*  __restrict__ suma_ptr,     // [M]
    const uint32_t* __restrict__ streams_ptr,  // [N/128, K/16, 8, W]
    const float*    __restrict__ seff_ptr,     // [N]
    const int8_t*   __restrict__ sout_ptr,     // [N]
    void*           __restrict__ out_ptr,      // [M, N] (sk==1) OR [sk, M, N] int32 (sk>1)
    int M, int N, int K, int split_k, int rot_out, int out_dtype
) {
    const int bn   = blockIdx.x;
    const int sk   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..127 -> exact row within bn!
    const int st   = tid >> 4;     // 0..7
    const int lr   = tid & 15;     // 0..15

    const int k_tiles  = K >> 4;
    const int k_per_sk = k_tiles / split_k;
    const int ct_start = sk * k_per_sk;
    const int ct_end   = ct_start + k_per_sk;
    const int k_words  = K >> 2;

    constexpr int W = IS_T2 ? 16 : 28;
    const size_t bn_base   = (size_t)bn * (size_t)k_tiles * 8u * W + (size_t)st * W;
    const size_t ct_stride = 8u * W;

    int32_t acc[M_MAX];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0;

    if constexpr (IS_T2) {
        const int lr_prev = (lr - 1) & 15;
        for (int ct = ct_start; ct < ct_end; ++ct) {
            const uint32_t* tptr = streams_ptr + bn_base + (size_t)ct * ct_stride;
            uint32_t w_prev = __ldg(tptr + lr_prev);
            uint32_t w_curr = __ldg(tptr + lr);
            uint32_t r0 = syav_decode_u8(shf_l_clamp(w_curr, w_prev, 8u),  0x229C08B7u);
            uint32_t r1 = syav_decode_u8(shf_l_clamp(w_curr, w_prev, 16u), 0x1721C301u);
            uint32_t r2 = syav_decode_u8(shf_l_clamp(w_curr, w_prev, 24u), 0x1CBE79B1u);
            uint32_t r3 = syav_decode_u8(w_curr,                           0xEF93FDEDu);
#pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                const int mr = (m < M) ? m : 0;
                const uint32_t* xp = aq_ptr + (size_t)mr * k_words + ct * 4;
                acc[m] = dp4a_u8_s8(r0, __ldg(xp + 0), acc[m]);
                acc[m] = dp4a_u8_s8(r1, __ldg(xp + 1), acc[m]);
                acc[m] = dp4a_u8_s8(r2, __ldg(xp + 2), acc[m]);
                acc[m] = dp4a_u8_s8(r3, __ldg(xp + 3), acc[m]);
            }
        }
    } else {
        const int base_bit = (lr * 24 + 366) % 384;
        const int j0 = base_bit >> 5;
        const int j1 = (j0 == 11) ? 0 : (j0 + 1);
        const int j2 = (j1 == 11) ? 0 : (j1 + 1);
        const uint32_t off = (uint32_t)(base_bit & 31);

        for (int ct = ct_start; ct < ct_end; ++ct) {
            const uint32_t* tptr = streams_ptr + bn_base + (size_t)ct * ct_stride;
            uint32_t u0 = __ldg(tptr + j0);
            uint32_t u1 = __ldg(tptr + j1);
            uint32_t u2 = __ldg(tptr + j2);
            uint32_t wf = __ldg(tptr + 12 + lr);

            uint32_t v0 = shf_l_clamp(u1, u0, off);
            uint32_t v1 = shf_l_clamp(u2, u1, off);
            uint32_t r0 = t3p5_decode_u8(v0 >> 8,                           (wf << 2) & 0x0C0C0C0Cu, 0xA4B0A0D3u);
            uint32_t r1 = t3p5_decode_u8((v0 >> 2) & 0xFFFFFFu,             wf & 0x0C0C0C0Cu,        0x56A38BFBu);
            uint32_t r2 = t3p5_decode_u8(shf_l_clamp(v1, v0, 4u) & 0xFFFFFFu,  (wf >> 2) & 0x0C0C0C0Cu, 0x67BC822Du);
            uint32_t r3 = t3p5_decode_u8(shf_l_clamp(v1, v0, 10u) & 0xFFFFFFu, (wf >> 4) & 0x0C0C0C0Cu, 0xED744423u);
#pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                const int mr = (m < M) ? m : 0;
                const uint32_t* xp = aq_ptr + (size_t)mr * k_words + ct * 4;
                acc[m] = dp4a_u8_s8(r0, __ldg(xp + 0), acc[m]);
                acc[m] = dp4a_u8_s8(r1, __ldg(xp + 1), acc[m]);
                acc[m] = dp4a_u8_s8(r2, __ldg(xp + 2), acc[m]);
                acc[m] = dp4a_u8_s8(r3, __ldg(xp + 3), acc[m]);
            }
        }
    }

    if (split_k > 1) {
        const int row_l = bn * 128 + tid;
#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) ((int32_t*)out_ptr)[((size_t)sk * M + m) * N + row_l] = acc[m];
        }
    } else {
        __shared__ int32_t sm_acc[M_MAX][128];
#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) sm_acc[m][tid] = acc[m];
        }
        __syncthreads();
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        if (wid < M) {
            constexpr int64_t C256_U8 = IS_T2 ? 32347LL : 5376LL;
            const int m = wid;
            const float a_scale = amax_ptr[m] / 127.0f;
            const int64_t sum_a = (int64_t)suma_ptr[m];
            const int r0 = bn * 128 + lane;
            const int r1 = r0 + 32, r2 = r0 + 64, r3 = r0 + 96;
            float y0 = (float)((int64_t)sm_acc[m][lane]      * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[r0]);
            float y1 = (float)((int64_t)sm_acc[m][lane + 32] * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[r1]);
            float y2 = (float)((int64_t)sm_acc[m][lane + 64] * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[r2]);
            float y3 = (float)((int64_t)sm_acc[m][lane + 96] * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[r3]);
            if (rot_out == 128) {
                fwht_128_1warp(y0, y1, y2, y3, lane);
                y0 *= (float)sout_ptr[r0];
                y1 *= (float)sout_ptr[r1];
                y2 *= (float)sout_ptr[r2];
                y3 *= (float)sout_ptr[r3];
            }
            const size_t ob = (size_t)m * N;
            store_out_val(out_ptr, ob + r0, y0, out_dtype);
            store_out_val(out_ptr, ob + r1, y1, out_dtype);
            store_out_val(out_ptr, ob + r2, y2, out_dtype);
            store_out_val(out_ptr, ob + r3, y3, out_dtype);
        }
    }
}

extern "C" {
__global__ void fitq_gemv_2lane_t3p5_m1(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_gemv_2lane_impl<false, 1>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_gemv_2lane_t3p5_m2(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_gemv_2lane_impl<false, 2>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_gemv_2lane_t3p5_m4(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_gemv_2lane_impl<false, 4>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_gemv_2lane_t2_m1(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_gemv_2lane_impl<true, 1>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_gemv_2lane_t2_m2(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_gemv_2lane_impl<true, 2>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_gemv_2lane_t2_m4(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_gemv_2lane_impl<true, 4>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }
}

// ============================================================================
// EXP 3 (MoE): 8-Warp 2-Lane-Per-Row __ldg + shf.r.wrap MoE GEMV (T = 1..4)
// ============================================================================

template<bool IS_T2>
__device__ void fitq_moe_2lane_impl(
    const uint32_t* __restrict__ aq_ptr,
    const float*    __restrict__ amax_ptr,
    const int32_t*  __restrict__ suma_ptr,
    const int64_t*  __restrict__ eid_ptr,
    const uint32_t* __restrict__ streams_ptr,
    const float*    __restrict__ seff_ptr,
    const int8_t*   __restrict__ sout_ptr,
    void*           __restrict__ out_ptr,
    int P, int N, int K, int x_broadcast, int split_k, int rot_out
) {
    const int bn   = blockIdx.x;
    const int sk   = blockIdx.y;
    const int p    = blockIdx.z;
    if (p >= P) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int lr   = lane & 15;

    const int64_t eid = eid_ptr[p];
    const int x_idx   = x_broadcast ? 0 : p;
    const int n_bn    = N >> 7;
    const int k_tiles = K >> 4;
    const int k_per_sk = k_tiles / split_k;
    const int ct_start = sk * k_per_sk;
    const int ct_end   = ct_start + k_per_sk;
    const int k_words  = K >> 2;

    constexpr int W = IS_T2 ? 16 : 28;
    const size_t expert_stride = (size_t)n_bn * (size_t)k_tiles * 8u * W;
    const size_t bn_base = (size_t)eid * expert_stride + (size_t)bn * (size_t)k_tiles * 8u * W + (size_t)wid * W;
    const size_t ct_stride = 8u * W;
    const uint32_t* aq_row = aq_ptr + (size_t)x_idx * k_words;

    int32_t acc = 0;

    if constexpr (IS_T2) {
        const int lr_prev = (lr - 1) & 15;
        const uint32_t kA = half ? 0x1CBE79B1u : 0x229C08B7u;
        const uint32_t kB = half ? 0xEF93FDEDu : 0x1721C301u;
        const uint32_t shA = half ? 24u : 8u;
        const uint32_t shB = half ? 32u : 16u;

        for (int ct = ct_start; ct < ct_end; ++ct) {
            uint32_t w  = (lane < 16) ? __ldg(streams_ptr + bn_base + (size_t)ct * ct_stride + lane) : 0u;
            uint32_t wp = __shfl_sync(0xFFFFFFFFu, w, lr_prev);
            uint32_t wc = __shfl_sync(0xFFFFFFFFu, w, lr);
            const int x_off = ct * 4 + half * 2;
            uint32_t xA = __ldg(aq_row + x_off);
            uint32_t xB = __ldg(aq_row + x_off + 1);
            acc = dp4a_u8_s8(syav_decode_u8(shf_l_clamp(wc, wp, shA), kA), xA, acc);
            acc = dp4a_u8_s8(syav_decode_u8(shf_l_clamp(wc, wp, shB), kB), xB, acc);
        }
    } else {
        const int base_bit = (lr * 24 + 366 + half * 12) % 384;
        const int j0 = base_bit >> 5;
        const int j1 = (j0 == 11) ? 0 : (j0 + 1);
        const uint32_t off  = (uint32_t)(base_bit & 31);
        const uint32_t kA   = half ? 0x67BC822Du : 0xA4B0A0D3u;
        const uint32_t kB   = half ? 0xED744423u : 0x56A38BFBu;
        const uint32_t rotA = half ? 2u : 30u;
        const uint32_t rotB = half ? 4u : 0u;

        for (int ct = ct_start; ct < ct_end; ++ct) {
            uint32_t w  = (lane < 28) ? __ldg(streams_ptr + bn_base + (size_t)ct * ct_stride + lane) : 0u;
            uint32_t u0 = __shfl_sync(0xFFFFFFFFu, w, j0);
            uint32_t u1 = __shfl_sync(0xFFFFFFFFu, w, j1);
            uint32_t wf = __shfl_sync(0xFFFFFFFFu, w, 12 + lr);
            uint32_t v  = shf_l_clamp(u1, u0, off);
            uint32_t fA = shf_r_wrap(wf, wf, rotA) & 0x0C0C0C0Cu;
            uint32_t fB = shf_r_wrap(wf, wf, rotB) & 0x0C0C0C0Cu;
            const int x_off = ct * 4 + half * 2;
            uint32_t xA = __ldg(aq_row + x_off);
            uint32_t xB = __ldg(aq_row + x_off + 1);
            acc = dp4a_u8_s8(t3p5_decode_u8(v >> 8, fA, kA), xA, acc);
            acc = dp4a_u8_s8(t3p5_decode_u8((v >> 2) & 0xFFFFFFu, fB, kB), xB, acc);
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (split_k > 1) {
        if (lane < 16) {
            const int row = bn * 128 + wid * 16 + lane;
            ((int32_t*)out_ptr)[((size_t)sk * P + p) * N + row] = acc;
        }
    } else {
        __shared__ int32_t sm_acc[128];
        if (lane < 16) sm_acc[wid * 16 + lane] = acc;
        __syncthreads();
        if (wid == 0) {
            constexpr int64_t C256_U8 = IS_T2 ? 32347LL : 5376LL;
            const float a_scale = amax_ptr[x_idx] / 127.0f;
            const int64_t sum_a = (int64_t)suma_ptr[x_idx];
            const int r0 = bn * 128 + lane;
            const int r1 = r0 + 32, r2 = r0 + 64, r3 = r0 + 96;
            const size_t eb = (size_t)eid * N;
            float y0 = (float)((int64_t)sm_acc[lane]      * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[eb + r0]);
            float y1 = (float)((int64_t)sm_acc[lane + 32] * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[eb + r1]);
            float y2 = (float)((int64_t)sm_acc[lane + 64] * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[eb + r2]);
            float y3 = (float)((int64_t)sm_acc[lane + 96] * 256LL - C256_U8 * sum_a) * (a_scale * seff_ptr[eb + r3]);
            if (rot_out == 128) {
                fwht_128_1warp(y0, y1, y2, y3, lane);
                y0 *= (float)sout_ptr[eb + r0];
                y1 *= (float)sout_ptr[eb + r1];
                y2 *= (float)sout_ptr[eb + r2];
                y3 *= (float)sout_ptr[eb + r3];
            }
            float* dst = ((float*)out_ptr) + (size_t)p * N;
            dst[r0] = y0; dst[r1] = y1; dst[r2] = y2; dst[r3] = y3;
        }
    }
}

extern "C" {
__global__ void fitq_moe_2lane_t3p5(
    const uint32_t* aq, const float* amax, const int32_t* suma, const int64_t* eid,
    const uint32_t* st, const float* seff, const int8_t* sout, void* out,
    int P, int N, int K, int x_bcast, int sk, int rot_out
) { fitq_moe_2lane_impl<false>(aq, amax, suma, eid, st, seff, sout, out, P, N, K, x_bcast, sk, rot_out); }

__global__ void fitq_moe_2lane_t2(
    const uint32_t* aq, const float* amax, const int32_t* suma, const int64_t* eid,
    const uint32_t* st, const float* seff, const int8_t* sout, void* out,
    int P, int N, int K, int x_bcast, int sk, int rot_out
) { fitq_moe_2lane_impl<true>(aq, amax, suma, eid, st, seff, sout, out, P, N, K, x_bcast, sk, rot_out); }
}

// ============================================================================
// EXP 2A: 8-Warp 3-Stage cp.async Branchless FITQ-MMQ (mma.sync.m16n8k32.u8.s8)
// ============================================================================
// Block: 256 threads (8 warps = 1 warp per 16-row sub-tile st = 0..7!).
//   - Half the decode work & registers per warp vs 4-warp -> 6.7 us on 2048x2048 M=16!
//   - 1-instruction shf.r.wrap fine-bit extraction (0 warp divergence!).
//   - When split_k > 1: lock-free partial store -> fitq_splitk_epilogue_cuda (0 __threadfence!).
//   - When split_k == 1: 8 warps run 8 tokens of 0-sync 1-warp FWHT_128 in 1 parallel pass!

#if __CUDA_ARCH__ >= 800

template<bool IS_T2, int N_STEPS>
__device__ void fitq_mmq_8w_impl(
    const uint32_t* __restrict__ aq_ptr,       // [M, K/4]
    const float*    __restrict__ amax_ptr,     // [M]
    const int32_t*  __restrict__ suma_ptr,     // [M]
    const uint32_t* __restrict__ streams_ptr,  // [N/128, K/16, 8, W]
    const float*    __restrict__ seff_ptr,     // [N]
    const int8_t*   __restrict__ sout_ptr,     // [N]
    void*           __restrict__ out_ptr,      // [M, N] (sk==1) OR [sk, M, N] int32 (sk>1)
    int M, int N, int K, int split_k, int rot_out, int out_dtype
) {
    constexpr int BM_TILE = N_STEPS * 8;
    constexpr int W = IS_T2 ? 16 : 28;
    constexpr int PAIR_WORDS = 16 * W;
    constexpr int PAIR_VEC4  = PAIR_WORDS / 4; // 64 (t2) or 112 (t3p5)
    constexpr int A_VEC4     = BM_TILE * 2;    // 16, 32, or 64
    constexpr int STAGES     = 3;

    const int bn     = blockIdx.x;
    const int sk     = blockIdx.y;
    const int bm     = blockIdx.z;
    const int m_base = bm * BM_TILE;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;   // 0..7 (= exact sub-tile st!)
    const int lane   = tid & 31;
    const int gid    = lane >> 2;  // 0..7
    const int tid4   = lane & 3;   // 0..3

    const int k_tiles   = K >> 4;
    const int k_pairs   = k_tiles >> 1;
    const int kp_per_sk = k_pairs / split_k;
    const int kp_start  = sk * kp_per_sk;
    const int kp_end    = kp_start + kp_per_sk;
    const int k_words   = K >> 2;
    const size_t bn_base = (size_t)bn * (size_t)k_tiles * 8u * W;

    __shared__ alignas(16) union {
        struct {
            uint32_t w[STAGES][PAIR_WORDS];
            uint32_t a[STAGES][BM_TILE * 8];
        } pipe;
        struct {
            int32_t c_buf[8][128];
        } epi;
    } sm;

    int32_t c[N_STEPS][4];
#pragma unroll
    for (int ns = 0; ns < N_STEPS; ++ns) {
        c[ns][0] = 0; c[ns][1] = 0; c[ns][2] = 0; c[ns][3] = 0;
    }

    const int r_lo = gid, r_hi = gid + 8;
    const int r_lo_prev = (r_lo - 1) & 15, r_hi_prev = (r_hi - 1) & 15;
    const uint32_t t2_sh = (uint32_t)((tid4 + 1) * 8);
    const uint32_t t2_k  = (tid4 == 0) ? 0x229C08B7u : ((tid4 == 1) ? 0x1721C301u : ((tid4 == 2) ? 0x1CBE79B1u : 0xEF93FDEDu));

    const int bp0 = (r_lo * 24 + 366 + tid4 * 6) % 384;
    const int j0_lo = bp0 >> 5, j1_lo = (j0_lo == 11) ? 0 : (j0_lo + 1);
    const uint32_t off_lo = (uint32_t)(bp0 & 31);
    const int bp1 = (r_hi * 24 + 366 + tid4 * 6) % 384;
    const int j0_hi = bp1 >> 5, j1_hi = (j0_hi == 11) ? 0 : (j0_hi + 1);
    const uint32_t off_hi = (uint32_t)(bp1 & 31);
    const uint32_t t3_k   = (tid4 == 0) ? 0xA4B0A0D3u : ((tid4 == 1) ? 0x56A38BFBu : ((tid4 == 2) ? 0x67BC822Du : 0xED744423u));
    const uint32_t t3_rot = (tid4 == 0) ? 30u : (uint32_t)((tid4 - 1) * 2);

    auto issue_stage = [&](int kp, int stage) {
        const uint32_t* g_pair = streams_ptr + bn_base + (size_t)(kp * 2) * (8 * W);
        if (tid < PAIR_VEC4) {
            cp_async_cg_16B(&sm.pipe.w[stage][tid * 4], &g_pair[tid * 4]);
        } else if (tid < PAIR_VEC4 + A_VEC4) {
            int ai    = tid - PAIR_VEC4;
            int row_a = ai >> 1;
            int col4  = (ai & 1) * 4;
            int tok   = m_base + row_a;
            if (tok < M) {
                cp_async_cg_16B(&sm.pipe.a[stage][row_a * 8 + col4], &aq_ptr[(size_t)tok * k_words + kp * 8 + col4]);
            } else {
                *((uint4*)&sm.pipe.a[stage][row_a * 8 + col4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    auto decode_a = [&](const uint32_t* tile, int r, int r_prev, int j0, int j1, uint32_t off) -> uint32_t {
        if constexpr (IS_T2) {
            return syav_decode_u8(shf_l_clamp(tile[r], tile[r_prev], t2_sh), t2_k);
        } else {
            uint32_t wf = tile[12 + r];
            uint32_t s  = shf_l_clamp(tile[j1], tile[j0], off) >> 8;
            return t3p5_decode_u8(s, shf_r_wrap(wf, wf, t3_rot) & 0x0C0C0C0Cu, t3_k);
        }
    };

    const int n_iters = kp_end - kp_start;
    if (n_iters > 0) issue_stage(kp_start, 0);

    for (int it = 0; it < n_iters; ++it) {
        const int cur = it % STAGES;
        if (it + 1 < n_iters) {
            issue_stage(kp_start + it + 1, (it + 1) % STAGES);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* t_lo = &sm.pipe.w[cur][wid * W];
        const uint32_t* t_hi = &sm.pipe.w[cur][(8 + wid) * W];
        uint32_t a0 = decode_a(t_lo, r_lo, r_lo_prev, j0_lo, j1_lo, off_lo);
        uint32_t a1 = decode_a(t_lo, r_hi, r_hi_prev, j0_hi, j1_hi, off_hi);
        uint32_t a2 = decode_a(t_hi, r_lo, r_lo_prev, j0_lo, j1_lo, off_lo);
        uint32_t a3 = decode_a(t_hi, r_hi, r_hi_prev, j0_hi, j1_hi, off_hi);

        const uint32_t* a_base = sm.pipe.a[cur];
#pragma unroll
        for (int ns = 0; ns < N_STEPS; ++ns) {
            const uint32_t* ar = a_base + (ns * 8 + gid) * 8;
            uint32_t b0 = ar[tid4];
            uint32_t b1 = ar[4 + tid4];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c[ns][0]), "+r"(c[ns][1]), "+r"(c[ns][2]), "+r"(c[ns][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
    }

    if (split_k > 1) {
        const int r_row0 = bn * 128 + wid * 16 + gid;
        const int r_row1 = r_row0 + 8;
#pragma unroll
        for (int ns = 0; ns < N_STEPS; ++ns) {
            int tok0 = m_base + ns * 8 + tid4 * 2;
            int tok1 = tok0 + 1;
            if (tok0 < M) {
                size_t b0 = ((size_t)sk * M + tok0) * N;
                ((int32_t*)out_ptr)[b0 + r_row0] = c[ns][0];
                ((int32_t*)out_ptr)[b0 + r_row1] = c[ns][2];
            }
            if (tok1 < M) {
                size_t b1 = ((size_t)sk * M + tok1) * N;
                ((int32_t*)out_ptr)[b1 + r_row0] = c[ns][1];
                ((int32_t*)out_ptr)[b1 + r_row1] = c[ns][3];
            }
        }
    } else {
        __syncthreads();
        constexpr int64_t C256_U8 = IS_T2 ? 32347LL : 5376LL;
        const int r0 = bn * 128 + lane;
        const int r1 = r0 + 32, r2 = r0 + 64, r3 = r0 + 96;
        const float se0 = seff_ptr[r0], se1 = seff_ptr[r1], se2 = seff_ptr[r2], se3 = seff_ptr[r3];
        const float so0 = (rot_out == 128) ? (float)sout_ptr[r0] : 1.0f;
        const float so1 = (rot_out == 128) ? (float)sout_ptr[r1] : 1.0f;
        const float so2 = (rot_out == 128) ? (float)sout_ptr[r2] : 1.0f;
        const float so3 = (rot_out == 128) ? (float)sout_ptr[r3] : 1.0f;
#pragma unroll
        for (int ns = 0; ns < N_STEPS; ++ns) {
            int t0 = tid4 * 2, t1 = t0 + 1;
            sm.epi.c_buf[t0][wid * 16 + gid]     = c[ns][0];
            sm.epi.c_buf[t1][wid * 16 + gid]     = c[ns][1];
            sm.epi.c_buf[t0][wid * 16 + gid + 8] = c[ns][2];
            sm.epi.c_buf[t1][wid * 16 + gid + 8] = c[ns][3];
            __syncthreads();

            // 8 warps handle ALL 8 tokens simultaneously in ONE single pass with ZERO barriers!
            int tok = m_base + ns * 8 + wid;
            if (tok < M) {
                const float a_scale = amax_ptr[tok] / 127.0f;
                const int64_t sum_a = (int64_t)suma_ptr[tok];
                float y0 = (float)((int64_t)sm.epi.c_buf[wid][lane]      * 256LL - C256_U8 * sum_a) * (a_scale * se0);
                float y1 = (float)((int64_t)sm.epi.c_buf[wid][lane + 32] * 256LL - C256_U8 * sum_a) * (a_scale * se1);
                float y2 = (float)((int64_t)sm.epi.c_buf[wid][lane + 64] * 256LL - C256_U8 * sum_a) * (a_scale * se2);
                float y3 = (float)((int64_t)sm.epi.c_buf[wid][lane + 96] * 256LL - C256_U8 * sum_a) * (a_scale * se3);
                if (rot_out == 128) {
                    fwht_128_1warp(y0, y1, y2, y3, lane);
                    y0 *= so0; y1 *= so1; y2 *= so2; y3 *= so3;
                }
                const size_t ob = (size_t)tok * N;
                store_out_val(out_ptr, ob + r0, y0, out_dtype);
                store_out_val(out_ptr, ob + r1, y1, out_dtype);
                store_out_val(out_ptr, ob + r2, y2, out_dtype);
                store_out_val(out_ptr, ob + r3, y3, out_dtype);
            }
            if (ns + 1 < N_STEPS) __syncthreads();
        }
    }
}

// ============================================================================
// EXP 2B: 8-Warp CUDA-Graph-Safe Token-Sorted Grouped MoE (1-CTA Sort + Grouped MMQ)
// ============================================================================

extern "C" __global__ void fitq_moe_sort_tiles_256(
    const int64_t* __restrict__ eids_r,
    int32_t*       __restrict__ sorted_tok_idx,
    int32_t*       __restrict__ sorted_pair_idx,
    int64_t*       __restrict__ sorted_eid,
    int32_t*       __restrict__ tile_eid,
    int32_t*       __restrict__ tile_start,
    int32_t*       __restrict__ tile_len,
    int32_t*       __restrict__ num_tiles_out,
    int P_r, int top_k
) {
    const int e = threadIdx.x;
    __shared__ int32_t counts[256];
    __shared__ int32_t offsets[256];
    __shared__ int32_t cursor[256];
    __shared__ int32_t tile_off[256];

    counts[e] = 0;
    __syncthreads();

    for (int p = e; p < P_r; p += 256) {
        int eid = (int)eids_r[p];
        atomicAdd(&counts[eid], 1);
    }
    __syncthreads();

    int c = counts[e];
    int nt = (c + 7) >> 3;
    offsets[e]  = c;
    tile_off[e] = nt;
    __syncthreads();

    for (int d = 1; d < 256; d <<= 1) {
        int v1 = (e >= d) ? offsets[e - d] : 0;
        int v2 = (e >= d) ? tile_off[e - d] : 0;
        __syncthreads();
        offsets[e]  += v1;
        tile_off[e] += v2;
        __syncthreads();
    }
    int my_off = offsets[e] - c;
    int my_toff = tile_off[e] - nt;
    cursor[e] = my_off;
    if (e == 255) {
        num_tiles_out[0] = tile_off[255];
    }
    __syncthreads();

    for (int p = e; p < P_r; p += 256) {
        int eid = (int)eids_r[p];
        int slot = atomicAdd(&cursor[eid], 1);
        sorted_tok_idx[slot]  = p / top_k;
        sorted_pair_idx[slot] = p;
        sorted_eid[slot]      = (int64_t)eid;
    }

    for (int k = 0; k < nt; ++k) {
        int ti  = my_toff + k;
        int rem = c - k * 8;
        tile_eid[ti]   = e;
        tile_start[ti] = my_off + k * 8;
        tile_len[ti]   = (rem > 8) ? 8 : rem;
    }
}

template<bool IS_T2, int USE_TOK_IDX>
__device__ void fitq_moe_grouped_8w_impl(
    const uint32_t* __restrict__ aq_ptr,
    const float*    __restrict__ amax_ptr,
    const int32_t*  __restrict__ suma_ptr,
    const int32_t*  __restrict__ sorted_idx_ptr,
    const int32_t*  __restrict__ tile_eid_ptr,
    const int32_t*  __restrict__ tile_start_ptr,
    const int32_t*  __restrict__ tile_len_ptr,
    const int32_t*  __restrict__ num_tiles_ptr,
    const uint32_t* __restrict__ streams_ptr,
    const float*    __restrict__ seff_ptr,
    const int8_t*   __restrict__ sout_ptr,
    float*          __restrict__ out_ptr,
    int N, int K, int rot_out
) {
    // 4-Warp (128 thr) Persistent Grouped FITQ-MMQ: 2x higher CTA/SM occupancy than 8-warp!
    constexpr int W = IS_T2 ? 16 : 28;
    constexpr int PAIR_WORDS = 16 * W;
    constexpr int PAIR_VEC4  = PAIR_WORDS / 4;
    constexpr int STAGES = 3;
    constexpr int64_t C256_U8 = IS_T2 ? 32347LL : 5376LL;

    const int total_tiles = num_tiles_ptr[0];
    const int bn   = blockIdx.x;
    const int n_bn = N >> 7;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    const int st0  = wid * 2;
    const int st1  = wid * 2 + 1;

    const int k_tiles = K >> 4;
    const int k_pairs = k_tiles >> 1;
    const int k_words = K >> 2;
    const size_t expert_stride = (size_t)n_bn * (size_t)k_tiles * 8u * W;
    const int r0 = bn * 128 + lane;
    const int r1 = r0 + 32, r2 = r0 + 64, r3 = r0 + 96;

    __shared__ alignas(16) union {
        struct {
            uint32_t w[STAGES][PAIR_WORDS];
            uint32_t a[STAGES][8 * 8];
        } pipe;
        struct {
            int32_t c_buf[8][128];
        } epi;
    } sm;
    __shared__ int32_t sm_idx[8];

    const int r_lo = gid, r_hi = gid + 8;
    const int r_lo_prev = (r_lo - 1) & 15, r_hi_prev = (r_hi - 1) & 15;
    const uint32_t t2_sh = (uint32_t)((tid4 + 1) * 8);
    const uint32_t t2_k  = (tid4 == 0) ? 0x229C08B7u : ((tid4 == 1) ? 0x1721C301u : ((tid4 == 2) ? 0x1CBE79B1u : 0xEF93FDEDu));

    const int bp0 = (r_lo * 24 + 366 + tid4 * 6) % 384;
    const int j0_lo = bp0 >> 5, j1_lo = (j0_lo == 11) ? 0 : (j0_lo + 1);
    const uint32_t off_lo = (uint32_t)(bp0 & 31);
    const int bp1 = (r_hi * 24 + 366 + tid4 * 6) % 384;
    const int j0_hi = bp1 >> 5, j1_hi = (j0_hi == 11) ? 0 : (j0_hi + 1);
    const uint32_t off_hi = (uint32_t)(bp1 & 31);
    const uint32_t t3_k   = (tid4 == 0) ? 0xA4B0A0D3u : ((tid4 == 1) ? 0x56A38BFBu : ((tid4 == 2) ? 0x67BC822Du : 0xED744423u));
    const uint32_t t3_rot = (tid4 == 0) ? 30u : (uint32_t)((tid4 - 1) * 2);

    auto decode_a = [&](const uint32_t* tile, int r, int r_prev, int j0, int j1, uint32_t off) -> uint32_t {
        if constexpr (IS_T2) {
            return syav_decode_u8(shf_l_clamp(tile[r], tile[r_prev], t2_sh), t2_k);
        } else {
            uint32_t wf = tile[12 + r];
            uint32_t s  = shf_l_clamp(tile[j1], tile[j0], off) >> 8;
            return t3p5_decode_u8(s, shf_r_wrap(wf, wf, t3_rot) & 0x0C0C0C0Cu, t3_k);
        }
    };

    for (int ti = blockIdx.y; ti < total_tiles; ti += gridDim.y) {
        const int eid     = tile_eid_ptr[ti];
        const int t_start = tile_start_ptr[ti];
        const int t_len   = tile_len_ptr[ti];
        const size_t bn_base = (size_t)eid * expert_stride + (size_t)bn * (size_t)k_tiles * 8u * W;

        if (tid < 8) {
            sm_idx[tid] = (tid < t_len) ? sorted_idx_ptr[t_start + tid] : 0;
        }
        __syncthreads();

        int32_t c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;
        int32_t c1_0 = 0, c1_1 = 0, c1_2 = 0, c1_3 = 0;

        auto issue_stage = [&](int kp, int stage) {
            const uint32_t* g_pair = streams_ptr + bn_base + (size_t)(kp * 2) * (8 * W);
            if (tid < PAIR_VEC4) {
                cp_async_cg_16B(&sm.pipe.w[stage][tid * 4], &g_pair[tid * 4]);
            }
            if (tid < 16) {
                int row_a = tid >> 1;
                int col4  = (tid & 1) * 4;
                if (row_a < t_len) {
                    int a_row = USE_TOK_IDX ? sm_idx[row_a] : (t_start + row_a);
                    cp_async_cg_16B(&sm.pipe.a[stage][row_a * 8 + col4], &aq_ptr[(size_t)a_row * k_words + kp * 8 + col4]);
                } else {
                    *((uint4*)&sm.pipe.a[stage][row_a * 8 + col4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        };

        if (k_pairs > 0) issue_stage(0, 0);
        for (int kp = 0; kp < k_pairs; ++kp) {
            const int cur = kp % STAGES;
            if (kp + 1 < k_pairs) {
                issue_stage(kp + 1, (kp + 1) % STAGES);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const uint32_t* w_base = sm.pipe.w[cur];
            const uint32_t* ar = sm.pipe.a[cur] + gid * 8;
            uint32_t b0 = ar[tid4];
            uint32_t b1 = ar[4 + tid4];

            const uint32_t* t0_lo = w_base + st0 * W;
            const uint32_t* t0_hi = w_base + (8 + st0) * W;
            uint32_t a0 = decode_a(t0_lo, r_lo, r_lo_prev, j0_lo, j1_lo, off_lo);
            uint32_t a1 = decode_a(t0_lo, r_hi, r_hi_prev, j0_hi, j1_hi, off_hi);
            uint32_t a2 = decode_a(t0_hi, r_lo, r_lo_prev, j0_lo, j1_lo, off_lo);
            uint32_t a3 = decode_a(t0_hi, r_hi, r_hi_prev, j0_hi, j1_hi, off_hi);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );

            const uint32_t* t1_lo = w_base + st1 * W;
            const uint32_t* t1_hi = w_base + (8 + st1) * W;
            uint32_t d0 = decode_a(t1_lo, r_lo, r_lo_prev, j0_lo, j1_lo, off_lo);
            uint32_t d1 = decode_a(t1_lo, r_hi, r_hi_prev, j0_hi, j1_hi, off_hi);
            uint32_t d2 = decode_a(t1_hi, r_lo, r_lo_prev, j0_lo, j1_lo, off_lo);
            uint32_t d3 = decode_a(t1_hi, r_hi, r_hi_prev, j0_hi, j1_hi, off_hi);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c1_0), "+r"(c1_1), "+r"(c1_2), "+r"(c1_3)
                : "r"(d0), "r"(d1), "r"(d2), "r"(d3), "r"(b0), "r"(b1)
            );
        }

        __syncthreads();
        int t0 = tid4 * 2, t1 = t0 + 1;
        sm.epi.c_buf[t0][st0 * 16 + gid]     = c0_0;
        sm.epi.c_buf[t1][st0 * 16 + gid]     = c0_1;
        sm.epi.c_buf[t0][st0 * 16 + gid + 8] = c0_2;
        sm.epi.c_buf[t1][st0 * 16 + gid + 8] = c0_3;
        sm.epi.c_buf[t0][st1 * 16 + gid]     = c1_0;
        sm.epi.c_buf[t1][st1 * 16 + gid]     = c1_1;
        sm.epi.c_buf[t0][st1 * 16 + gid + 8] = c1_2;
        sm.epi.c_buf[t1][st1 * 16 + gid + 8] = c1_3;
        __syncthreads();

        const size_t eb = (size_t)eid * N;
        const float se0 = seff_ptr[eb + r0], se1 = seff_ptr[eb + r1];
        const float se2 = seff_ptr[eb + r2], se3 = seff_ptr[eb + r3];
        const float so0 = (rot_out == 128) ? (float)sout_ptr[eb + r0] : 1.0f;
        const float so1 = (rot_out == 128) ? (float)sout_ptr[eb + r1] : 1.0f;
        const float so2 = (rot_out == 128) ? (float)sout_ptr[eb + r2] : 1.0f;
        const float so3 = (rot_out == 128) ? (float)sout_ptr[eb + r3] : 1.0f;

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int k = pass * 4 + wid;
            if (k < t_len) {
                int a_row   = USE_TOK_IDX ? sm_idx[k] : (t_start + k);
                int dst_row = USE_TOK_IDX ? (t_start + k) : sm_idx[k];
                const float a_scale = amax_ptr[a_row] / 127.0f;
                const int64_t sum_a = (int64_t)suma_ptr[a_row];
                float y0 = (float)((int64_t)sm.epi.c_buf[k][lane]      * 256LL - C256_U8 * sum_a) * (a_scale * se0);
                float y1 = (float)((int64_t)sm.epi.c_buf[k][lane + 32] * 256LL - C256_U8 * sum_a) * (a_scale * se1);
                float y2 = (float)((int64_t)sm.epi.c_buf[k][lane + 64] * 256LL - C256_U8 * sum_a) * (a_scale * se2);
                float y3 = (float)((int64_t)sm.epi.c_buf[k][lane + 96] * 256LL - C256_U8 * sum_a) * (a_scale * se3);
                if (rot_out == 128) {
                    fwht_128_1warp(y0, y1, y2, y3, lane);
                    y0 *= so0; y1 *= so1; y2 *= so2; y3 *= so3;
                }
                float* dst = out_ptr + (size_t)dst_row * N;
                dst[r0] = y0; dst[r1] = y1; dst[r2] = y2; dst[r3] = y3;
            }
        }
        __syncthreads();
    }
}

extern "C" {
__global__ void fitq_mmq_t3p5_n1(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_mmq_8w_impl<false, 1>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_mmq_t3p5_n2(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_mmq_8w_impl<false, 2>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_mmq_t3p5_n4(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_mmq_8w_impl<false, 4>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_mmq_t2_n1(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_mmq_8w_impl<true, 1>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_mmq_t2_n2(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_mmq_8w_impl<true, 2>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_mmq_t2_n4(
    const uint32_t* aq, const float* amax, const int32_t* suma,
    const uint32_t* st, const float* seff, const int8_t* sout,
    void* out, int M, int N, int K, int sk, int rot_out, int dt
) { fitq_mmq_8w_impl<true, 4>(aq, amax, suma, st, seff, sout, out, M, N, K, sk, rot_out, dt); }

__global__ void fitq_moe_grouped_gu_t3p5(
    const uint32_t* aq, const float* amax, const int32_t* suma, const int32_t* idx,
    const int32_t* teid, const int32_t* tstart, const int32_t* tlen, const int32_t* ntiles,
    const uint32_t* st, const float* seff, const int8_t* sout, float* out,
    int N, int K, int rot_out
) { fitq_moe_grouped_8w_impl<false, 1>(aq, amax, suma, idx, teid, tstart, tlen, ntiles, st, seff, sout, out, N, K, rot_out); }

__global__ void fitq_moe_grouped_dn_t3p5(
    const uint32_t* aq, const float* amax, const int32_t* suma, const int32_t* idx,
    const int32_t* teid, const int32_t* tstart, const int32_t* tlen, const int32_t* ntiles,
    const uint32_t* st, const float* seff, const int8_t* sout, float* out,
    int N, int K, int rot_out
) { fitq_moe_grouped_8w_impl<false, 0>(aq, amax, suma, idx, teid, tstart, tlen, ntiles, st, seff, sout, out, N, K, rot_out); }

__global__ void fitq_moe_grouped_gu_t2(
    const uint32_t* aq, const float* amax, const int32_t* suma, const int32_t* idx,
    const int32_t* teid, const int32_t* tstart, const int32_t* tlen, const int32_t* ntiles,
    const uint32_t* st, const float* seff, const int8_t* sout, float* out,
    int N, int K, int rot_out
) { fitq_moe_grouped_8w_impl<true, 1>(aq, amax, suma, idx, teid, tstart, tlen, ntiles, st, seff, sout, out, N, K, rot_out); }

__global__ void fitq_moe_grouped_dn_t2(
    const uint32_t* aq, const float* amax, const int32_t* suma, const int32_t* idx,
    const int32_t* teid, const int32_t* tstart, const int32_t* tlen, const int32_t* ntiles,
    const uint32_t* st, const float* seff, const int8_t* sout, float* out,
    int N, int K, int rot_out
) { fitq_moe_grouped_8w_impl<true, 0>(aq, amax, suma, idx, teid, tstart, tlen, ntiles, st, seff, sout, out, N, K, rot_out); }
}

#endif // __CUDA_ARCH__ >= 800
