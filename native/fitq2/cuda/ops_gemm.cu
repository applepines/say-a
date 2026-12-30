// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Zero-cuBLAS Dense Linear (GEMV + Tiled/WMMA GEMM) for Drama 3 Backbone & Audio Tower.
// Works universally across sm_61..sm_120 (Pascal through Blackwell) with exact FP32 accumulation.

#include "say_a/ops.h"
#include "fp_helpers.cuh"

#if !defined(SAY_A_USE_HIP)
#include <mma.h>
#endif
#include <cstdint>
#include <type_traits>

namespace say_a::fitq2 {
namespace {

using gpu_detail::load_f32;
using gpu_detail::store_f32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += gpu_shfl_xor_32(v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
    v += gpu_shfl_xor_8(v, 4);
    v += gpu_shfl_xor_8(v, 2);
    v += gpu_shfl_xor_8(v, 1);
    return v;
}

// ===========================================================================
// Path A1: Small-N GEMV (M <= 4, N <= 64) — 1 full warp (32 threads) per (m, n)
// Ideal for shared_expert_gate (N=1), line_head (N=2), in_proj_a/b (N=32).
// ===========================================================================
template <typename InT, typename OutT>
__global__ void dense_gemv_small_n_kernel(
    const InT* __restrict__ X,
    const InT* __restrict__ W,
    const InT* __restrict__ bias,
    OutT* __restrict__ Y,
    int M, int N, int K
) {
    const int warp_id = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp_id >= M * N) return;
    const int m = warp_id / N;
    const int n = warp_id - m * N;

    const InT* x_row = X + static_cast<size_t>(m) * K;
    const InT* w_row = W + static_cast<size_t>(n) * K;

    float acc = 0.0f;
    if constexpr (sizeof(InT) == 2) {
        if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(x_row) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(w_row) & 15) == 0) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_row);
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            const int K8 = K >> 3;
            for (int k = lane; k < K8; k += 32) {
                uint4 a = xv[k];
                uint4 b = wv[k];
                const InT* ap = reinterpret_cast<const InT*>(&a);
                const InT* bp = reinterpret_cast<const InT*>(&b);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc = fmaf(load_f32(&ap[i]), load_f32(&bp[i]), acc);
                }
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                acc = fmaf(load_f32(&x_row[k]), load_f32(&w_row[k]), acc);
            }
        }
    } else {
        if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(x_row) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(w_row) & 15) == 0) {
            const float4* xv = reinterpret_cast<const float4*>(x_row);
            const float4* wv = reinterpret_cast<const float4*>(w_row);
            const int K4 = K >> 2;
            for (int k = lane; k < K4; k += 32) {
                float4 a = xv[k];
                float4 b = wv[k];
                acc = fmaf(a.x, b.x, acc);
                acc = fmaf(a.y, b.y, acc);
                acc = fmaf(a.z, b.z, acc);
                acc = fmaf(a.w, b.w, acc);
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                acc = fmaf(load_f32(&x_row[k]), load_f32(&w_row[k]), acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += load_f32(&bias[n]);
        store_f32(&Y[static_cast<size_t>(m) * N + n], acc);
    }
}

// ===========================================================================
// Path A2: General GEMV (M <= 4, N > 64) — 8-lane sub-warp per output row!
// Amortizes weight bandwidth across M=1..4; 16 output rows per 128-thread CTA.
// ===========================================================================
template <typename InT, typename OutT, int MAX_M>
__global__ void dense_gemv_subwarp8_kernel(
    const InT* __restrict__ X,
    const InT* __restrict__ W,
    const InT* __restrict__ bias,
    OutT* __restrict__ Y,
    int M, int N, int K
) {
    const int sub_id = threadIdx.x >> 3;  // 0..15
    const int lane = threadIdx.x & 7;     // 0..7
    const int n = static_cast<int>(blockIdx.x) * 16 + sub_id;
    if (n >= N) return;

    const InT* w_row = W + static_cast<size_t>(n) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if constexpr (sizeof(InT) == 2) {
        const bool vec8 = ((K & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(X) & 15) == 0);
        if (vec8) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            const int K8 = K >> 3;
            for (int k = lane; k < K8; k += 8) {
                uint4 wb = wv[k];
                const InT* bp = reinterpret_cast<const InT*>(&wb);
                float wf[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) wf[i] = load_f32(&bp[i]);

                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const uint4* xv = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
                        uint4 xa = xv[k];
                        const InT* ap = reinterpret_cast<const InT*>(&xa);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[m] = fmaf(load_f32(&ap[i]), wf[i], acc[m]);
                        }
                    }
                }
            }
        } else {
            for (int k = lane; k < K; k += 8) {
                float wf = load_f32(&w_row[k]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        acc[m] = fmaf(load_f32(&X[static_cast<size_t>(m) * K + k]), wf, acc[m]);
                    }
                }
            }
        }
    } else {
        const bool vec4 = ((K & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(X) & 15) == 0);
        if (vec4) {
            const float4* wv = reinterpret_cast<const float4*>(w_row);
            const int K4 = K >> 2;
            for (int k = lane; k < K4; k += 8) {
                float4 wb = wv[k];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4* xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);
                        float4 xa = xv[k];
                        acc[m] = fmaf(xa.x, wb.x, acc[m]);
                        acc[m] = fmaf(xa.y, wb.y, acc[m]);
                        acc[m] = fmaf(xa.z, wb.z, acc[m]);
                        acc[m] = fmaf(xa.w, wb.w, acc[m]);
                    }
                }
            }
        } else {
            for (int k = lane; k < K; k += 8) {
                float wf = load_f32(&w_row[k]);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        acc[m] = fmaf(load_f32(&X[static_cast<size_t>(m) * K + k]), wf, acc[m]);
                    }
                }
            }
        }
    }

    const float b_val = (bias != nullptr) ? load_f32(&bias[n]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = subwarp8_reduce_sum(acc[m]);
            if (lane == 0) {
                store_f32(&Y[static_cast<size_t>(m) * N + n], s + b_val);
            }
        }
    }
}

// ===========================================================================
// Path B1: Universal Shared-Memory Register-Blocked Tiled GEMM (M > 4)
// Tile: BM=64, BN=64, BK=16; 16x16 = 256 threads/CTA, 4x4 thread register tile.
// Supports arbitrary M, N, K and all dtypes (BF16/FP16/FP32) on sm_61..sm_120.
// ===========================================================================
template <typename InT, typename OutT>
__global__ void dense_gemm_tiled_kernel(
    const InT* __restrict__ X,
    const InT* __restrict__ W,
    const InT* __restrict__ bias,
    OutT* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;

    __shared__ float As[BK][BM + 1]; // [k][m]
    __shared__ float Bs[BK][BN + 1]; // [k][n]

    const int bm = static_cast<int>(blockIdx.y) * BM;
    const int bn = static_cast<int>(blockIdx.x) * BN;
    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx; // 0..255

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    // 256 threads load 64x16 = 1024 elements -> 4 elements per thread!
    const int load_row_base = tid >> 4;   // 0..15
    const int load_col = tid & 15;        // 0..15

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gk = k0 + load_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int rm = load_row_base + s * 16;
            const int gm = bm + rm;
            As[load_col][rm] = (gm < M && gk < K) ? load_f32(&X[static_cast<size_t>(gm) * K + gk]) : 0.0f;

            const int rn = load_row_base + s * 16;
            const int gn = bn + rn;
            Bs[load_col][rn] = (gn < N && gk < K) ? load_f32(&W[static_cast<size_t>(gn) * K + gk]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a_reg[4];
            float b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = As[k][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = Bs[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = bm + ty * 4 + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = bn + tx * 4 + j;
            if (gn >= N) continue;
            float val = acc[i][j];
            if (bias != nullptr) val += load_f32(&bias[gn]);
            store_f32(&Y[static_cast<size_t>(gm) * N + gn], val);
        }
    }
}

// ===========================================================================
// Path B2: Zero-cuBLAS Tensor Core WMMA GEMM (BF16 on sm_80+, FP16 on sm_75+)
// Computes Y[M, N] = X[M, K] @ W[N, K]^T with FP32 accumulator!
// Tile: BM=64, BN=64, BK=32; 4 warps (128 threads/CTA), each warp computes 32x32 (2x2 of 16x16).
// Requires (K % 16 == 0) and (N % 16 == 0); arbitrary M handled cleanly via shared mem staging.
// ===========================================================================
template <typename T>
__device__ __forceinline__ T zero_val() {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __float2bfloat16(0.0f);
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half(0.0f);
    } else {
        return static_cast<T>(0.0f);
    }
}

#if !defined(SAY_A_USE_HIP)
template <typename WmmaT, typename OutT>
__global__ void dense_gemm_wmma_kernel(
    const WmmaT* __restrict__ X,
    const WmmaT* __restrict__ W,
    const WmmaT* __restrict__ bias,
    OutT* __restrict__ Y,
    int M, int N, int K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr bool kSupported =
        (std::is_same_v<WmmaT, __half> && (__CUDA_ARCH__ >= 750)) ||
        (std::is_same_v<WmmaT, __nv_bfloat16> && (__CUDA_ARCH__ >= 800));
    if constexpr (kSupported) {
        using namespace nvcuda;
        constexpr int BM = 64;
        constexpr int BN = 64;
        constexpr int BK = 32;
        constexpr int S_PAD = 8; // 16-byte aligned padding to eliminate bank conflicts

        __shared__ __align__(32) WmmaT As[BM][BK + S_PAD]; // row-major [64][40]
        __shared__ __align__(32) WmmaT Bs[BN][BK + S_PAD]; // col-major for W^T (W[N, K] row-major!)
        __shared__ __align__(32) float Cs[BM][BN + 4];     // staging for clean boundary store + bias

        const int bm = static_cast<int>(blockIdx.y) * BM;
        const int bn = static_cast<int>(blockIdx.x) * BN;
        const int tid = threadIdx.x;   // 0..127
        const int wid = tid >> 5;      // 0..3
        const int wy = wid >> 1;       // 0..1 (32 rows per warp)
        const int wx = wid & 1;        // 0..1 (32 cols per warp)

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fill_fragment(c_frag[i][j], 0.0f);
            }
        }

        // 128 threads load 64x32 = 2048 elements = 16 elements/thread = 2 x uint4 (8 elems each)
        const int vec_row = tid >> 2;        // 0..31
        const int vec_col = (tid & 3) << 3;  // 0, 8, 16, 24

        const bool x_aligned = ((reinterpret_cast<uintptr_t>(X) & 15) == 0) && ((K & 7) == 0);
        const bool w_aligned = ((reinterpret_cast<uintptr_t>(W) & 15) == 0) && ((K & 7) == 0);

        for (int k0 = 0; k0 < K; k0 += BK) {
            // Load 2 rows of A and 2 rows of B per thread
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int r = vec_row + s * 32;
                const int gm = bm + r;
                const int gn = bn + r;
                const int gk = k0 + vec_col;

                if (gm < M && gk + 8 <= K && x_aligned) {
                    *reinterpret_cast<uint4*>(&As[r][vec_col]) =
                        *reinterpret_cast<const uint4*>(&X[static_cast<size_t>(gm) * K + gk]);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        As[r][vec_col + e] = (gm < M && gk + e < K)
                            ? X[static_cast<size_t>(gm) * K + gk + e]
                            : zero_val<WmmaT>();
                    }
                }

                if (gn < N && gk + 8 <= K && w_aligned) {
                    *reinterpret_cast<uint4*>(&Bs[r][vec_col]) =
                        *reinterpret_cast<const uint4*>(&W[static_cast<size_t>(gn) * K + gk]);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        Bs[r][vec_col + e] = (gn < N && gk + e < K)
                            ? W[static_cast<size_t>(gn) * K + gk + e]
                            : zero_val<WmmaT>();
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> a_frag[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> b_frag[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    wmma::load_matrix_sync(a_frag[i], &As[wy * 32 + i * 16][ks], BK + S_PAD);
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::load_matrix_sync(b_frag[j], &Bs[wx * 32 + j * 16][ks], BK + S_PAD);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
                    }
                }
            }
            __syncthreads();
        }

        // Store fragments to shared memory Cs, then coalesced write to Y with bounds & bias!
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::store_matrix_sync(&Cs[wy * 32 + i * 16][wx * 32 + j * 16], c_frag[i][j], BN + 4, wmma::mem_row_major);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < BM * BN; idx += 128) {
            const int r = idx >> 6; // / 64
            const int c = idx & 63;
            const int gm = bm + r;
            const int gn = bn + c;
            if (gm < M && gn < N) {
                float val = Cs[r][c];
                if (bias != nullptr) val += load_f32(&bias[gn]);
                store_f32(&Y[static_cast<size_t>(gm) * N + gn], val);
            }
        }
    }
#endif
}
#endif // !defined(SAY_A_USE_HIP)

template <typename InT, typename OutT>
cudaError_t launch_dense_typed(
    const void* x,
    const void* w,
    const void* bias,
    void* y,
    int M, int N, int K,
    cudaStream_t stream
) {
    const auto* xp = static_cast<const InT*>(x);
    const auto* wp = static_cast<const InT*>(w);
    const auto* bp = static_cast<const InT*>(bias);
    auto* yp = static_cast<OutT*>(y);

    if (M <= 4) {
        if (N <= 64) {
            const int total_warps = M * N;
            const int warps_per_cta = 4;
            const int blocks = (total_warps + warps_per_cta - 1) / warps_per_cta;
            dense_gemv_small_n_kernel<InT, OutT><<<blocks, warps_per_cta * 32, 0, stream>>>(
                xp, wp, bp, yp, M, N, K);
            return cudaGetLastError();
        }
        const int blocks = (N + 15) / 16;
        if (M == 1) {
            dense_gemv_subwarp8_kernel<InT, OutT, 1><<<blocks, 128, 0, stream>>>(xp, wp, bp, yp, M, N, K);
        } else if (M == 2) {
            dense_gemv_subwarp8_kernel<InT, OutT, 2><<<blocks, 128, 0, stream>>>(xp, wp, bp, yp, M, N, K);
        } else {
            dense_gemv_subwarp8_kernel<InT, OutT, 4><<<blocks, 128, 0, stream>>>(xp, wp, bp, yp, M, N, K);
        }
        return cudaGetLastError();
    }

    // Chunk along M whenever ceil(M/64) exceeds CUDA maxGridSize.y (65535) — 64-bit safe (P1-D)!
    constexpr size_t kMaxChunkM = 65535u * 64u;
    const uint64_t grid_x = (static_cast<uint64_t>(N) + 63u) / 64u;
    if (grid_x > 2147483647u) return cudaErrorInvalidConfiguration;

    bool use_wmma = false;
#if !defined(SAY_A_USE_HIP)
    if constexpr (std::is_same_v<InT, __half> || std::is_same_v<InT, __nv_bfloat16>) {
        if (M >= 16 && N >= 16 && (K % 16) == 0 && (N % 16) == 0) {
            int dev = 0;
            int cc_major = 0;
            int cc_minor = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
                const int cc = cc_major * 10 + cc_minor;
                use_wmma = (std::is_same_v<InT, __half> && cc >= 75) ||
                           (std::is_same_v<InT, __nv_bfloat16> && cc >= 80);
            }
        }
    }
#endif

    const size_t M_u = static_cast<size_t>(M);
    for (size_t m0 = 0; m0 < M_u; ) {
        const size_t rem = M_u - m0;
        const int mc = static_cast<int>(rem > kMaxChunkM ? kMaxChunkM : rem);
        const InT* xm = xp + m0 * static_cast<size_t>(K);
        OutT* ym = yp + m0 * static_cast<size_t>(N);
        dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>((static_cast<uint64_t>(mc) + 63u) / 64u));
#if !defined(SAY_A_USE_HIP)
        if (use_wmma) {
            if constexpr (std::is_same_v<InT, __half> || std::is_same_v<InT, __nv_bfloat16>) {
                dense_gemm_wmma_kernel<InT, OutT><<<grid, 128, 0, stream>>>(xm, wp, bp, ym, mc, N, K);
            }
        } else
#endif
        {
            (void)use_wmma;
            dim3 block(16, 16);
            dense_gemm_tiled_kernel<InT, OutT><<<grid, block, 0, stream>>>(xm, wp, bp, ym, mc, N, K);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        m0 += static_cast<size_t>(mc);
    }
    return cudaSuccess;
}

} // namespace

cudaError_t ops_dense_linear(
    const void* x,
    const void* w,
    const void* bias,
    void* y,
    int M,
    int N,
    int K,
    int dtype,
    int out_dtype,
    cudaStream_t stream
) {
    if (M == 0 || N == 0) return cudaSuccess;
    if (!x || !w || !y || M < 0 || N < 0 || K <= 0) return cudaErrorInvalidValue;

    if (dtype == DTYPE_BF16) {
        if (out_dtype == DTYPE_BF16) return launch_dense_typed<__nv_bfloat16, __nv_bfloat16>(x, w, bias, y, M, N, K, stream);
        if (out_dtype == DTYPE_FP16) return launch_dense_typed<__nv_bfloat16, __half>(x, w, bias, y, M, N, K, stream);
        if (out_dtype == DTYPE_FP32) return launch_dense_typed<__nv_bfloat16, float>(x, w, bias, y, M, N, K, stream);
    } else if (dtype == DTYPE_FP16) {
        if (out_dtype == DTYPE_BF16) return launch_dense_typed<__half, __nv_bfloat16>(x, w, bias, y, M, N, K, stream);
        if (out_dtype == DTYPE_FP16) return launch_dense_typed<__half, __half>(x, w, bias, y, M, N, K, stream);
        if (out_dtype == DTYPE_FP32) return launch_dense_typed<__half, float>(x, w, bias, y, M, N, K, stream);
    } else if (dtype == DTYPE_FP32) {
        if (out_dtype == DTYPE_BF16) return launch_dense_typed<float, __nv_bfloat16>(x, w, bias, y, M, N, K, stream);
        if (out_dtype == DTYPE_FP16) return launch_dense_typed<float, __half>(x, w, bias, y, M, N, K, stream);
        if (out_dtype == DTYPE_FP32) return launch_dense_typed<float, float>(x, w, bias, y, M, N, K, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace say_a::fitq2
