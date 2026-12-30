// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure CUDA/HIP C++ raw-pointer launchers backed by `native/fitq2/kernels/fitq2_cuda_kernels_core.cuh`.
// Zero PyTorch / zero C10 / zero dynamic gpuMalloc inside launches (100% Graph-safe).

#include "say_a/fitq2_kernels.h"
#include "fitq2_cuda_kernels_core.cuh"

#include <algorithm>
#include <cstring>
#include <limits>

namespace say_a::fitq2 {
namespace {

constexpr const char* kCodeNames[::fitq2::NUM_CODES] = {
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
};

constexpr size_t kMaxGridYZ = 65535u;
constexpr size_t kMaxGridX  = 2147483647u;

inline bool valid_float_dtype(int dt) noexcept {
    return dt == DTYPE_BF16 || dt == DTYPE_FP16 || dt == DTYPE_FP32;
}

inline size_t dtype_elem_bytes(int dt) noexcept {
    if (dt == DTYPE_BF16 || dt == DTYPE_FP16) return 2;
    if (dt == DTYPE_FP32) return 4;
    if (dt == DTYPE_RAW_U8) return 1;
    return 0;
}

inline bool valid_code(int c) noexcept {
    return c >= 0 && c < ::fitq2::NUM_CODES;
}

inline bool aligned_to(const void* p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return false;
    out = a * b;
    return true;
}

inline bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = (a0 <= std::numeric_limits<uintptr_t>::max() - a_bytes) ? (a0 + a_bytes) : std::numeric_limits<uintptr_t>::max();
    const uintptr_t b1 = (b0 <= std::numeric_limits<uintptr_t>::max() - b_bytes) ? (b0 + b_bytes) : std::numeric_limits<uintptr_t>::max();
    return (a0 < b1) && (b0 < a1);
}

inline int clamp_split_k(int split_k, int K) noexcept {
    const int n_blk = K >> 7;
    int sk = (split_k < 1) ? 1 : split_k;
    if (sk > n_blk) sk = n_blk;
    if (sk > static_cast<int>(kMaxGridYZ)) sk = static_cast<int>(kMaxGridYZ);
    return sk;
}

inline bool validate_splitk_scratch(
    int rows, int N, int sk, int out_dtype,
    const void* out_ptr, const float* scratch, size_t scratch_bytes
) noexcept {
    if (sk <= 1) return true;
    size_t req = 0, out_bytes = 0;
    if (!checked_mul_sz(static_cast<size_t>(sk), static_cast<size_t>(rows), req) ||
        !checked_mul_sz(req, static_cast<size_t>(N), req) ||
        !checked_mul_sz(req, sizeof(float), req)) {
        return false;
    }
    if (!checked_mul_sz(static_cast<size_t>(rows), static_cast<size_t>(N), out_bytes) ||
        !checked_mul_sz(out_bytes, dtype_elem_bytes(out_dtype), out_bytes)) {
        return false;
    }
    if (!scratch || scratch_bytes < req) return false;
    if (ranges_overlap(out_ptr, out_bytes, scratch, req)) return false;
    return true;
}

template <int IN_DTYPE>
inline void launch_int8row_sym_gemv_m(
    const void* x,
    const int8_t* w_s8,
    const float* w_scale,
    void* dst,
    int M,
    int N,
    int K,
    int sk,
    int out_dtype,
    cudaStream_t stream
) {
    const unsigned grid_n = static_cast<unsigned>((static_cast<size_t>(N) + 31u) >> 5);
    if (M <= 1) {
        dim3 grid(grid_n, static_cast<unsigned>(sk), 1u);
        fitq2_kernels::fitq2_int8row_sym_gemv_kernel<1, IN_DTYPE><<<grid, 256, 0, stream>>>(
            x, w_s8, w_scale, dst, M, N, K, sk, out_dtype);
    } else if (M == 2) {
        dim3 grid(grid_n, static_cast<unsigned>(sk), 1u);
        fitq2_kernels::fitq2_int8row_sym_gemv_kernel<2, IN_DTYPE><<<grid, 256, 0, stream>>>(
            x, w_s8, w_scale, dst, M, N, K, sk, out_dtype);
    } else if (M <= 4) {
        dim3 grid(grid_n, static_cast<unsigned>(sk), 1u);
        fitq2_kernels::fitq2_int8row_sym_gemv_kernel<4, IN_DTYPE><<<grid, 256, 0, stream>>>(
            x, w_s8, w_scale, dst, M, N, K, sk, out_dtype);
    } else {
        dim3 grid(grid_n, static_cast<unsigned>(sk), static_cast<unsigned>((static_cast<size_t>(M) + 7u) >> 3));
        fitq2_kernels::fitq2_int8row_sym_gemv_kernel<8, IN_DTYPE><<<grid, 256, 0, stream>>>(
            x, w_s8, w_scale, dst, M, N, K, sk, out_dtype);
    }
}

} // namespace

int fitq2_code_from_name(const char* name) noexcept {
    if (!name) return -1;
    for (int i = 0; i < ::fitq2::NUM_CODES; ++i) {
        if (std::strcmp(name, kCodeNames[i]) == 0) {
            return i;
        }
    }
    return -1;
}

const char* fitq2_code_name(int code_id) noexcept {
    return valid_code(code_id) ? kCodeNames[code_id] : nullptr;
}

int fitq2_code_words(int code_id) noexcept {
    return ::fitq2::code_words(code_id);
}

float fitq2_code_centre(int code_id) noexcept {
    return ::fitq2::code_centre(code_id);
}

size_t fitq2_splitk_scratch_bytes(int rows, int N, int K, int split_k) noexcept {
    if (rows <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return 0u;
    const int sk = clamp_split_k(split_k, K);
    if (sk <= 1) return 0u;
    size_t req = 0u;
    if (!checked_mul_sz(static_cast<size_t>(sk), static_cast<size_t>(rows), req) ||
        !checked_mul_sz(req, static_cast<size_t>(N), req) ||
        !checked_mul_sz(req, sizeof(float), req)) {
        return 0u;
    }
    return req;
}

cudaError_t fitq2_rot_a8_block128(
    const void* x,
    const int8_t* signs_in,
    const int64_t* eids,
    int8_t* a_q,
    float* a_scale,
    int32_t* a_sum,
    int M,
    int K,
    int in_dtype,
    int per_expert,
    cudaStream_t stream
) {
    if (!x || !signs_in || !a_q || !a_scale || !a_sum ||
        M < 0 || K <= 0 || (K % 128) != 0 || !valid_float_dtype(in_dtype) ||
        (per_expert != 0 && !eids)) {
        return cudaErrorInvalidValue;
    }
    if (M == 0) return cudaSuccess;

    size_t total_blks = 0u;
    if (!checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(K >> 7), total_blks)) {
        return cudaErrorInvalidValue;
    }
    const size_t grid = (total_blks + 3u) >> 2;
    if (grid > kMaxGridX || total_blks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return cudaErrorInvalidConfiguration;
    }
    fitq2_kernels::fitq2_rot_a8_block128_kernel<<<static_cast<unsigned>(grid), 128, 0, stream>>>(
        x, signs_in, eids, a_q, a_scale, a_sum, M, K, in_dtype, per_expert ? 1 : 0);
    return cudaGetLastError();
}

cudaError_t fitq2_rmsnorm_rot_a8_block128(
    const void* x,
    const void* weight,
    const int8_t* signs_in,
    void* y_opt,
    int8_t* a_q,
    float* a_scale,
    int32_t* a_sum,
    int M,
    int D,
    float eps,
    int add_one,
    int dtype,
    cudaStream_t stream
) {
    if (!x || !weight || !signs_in || !a_q || !a_scale || !a_sum ||
        M < 0 || D <= 0 || (D % 128) != 0 || !valid_float_dtype(dtype)) {
        return cudaErrorInvalidValue;
    }
    if (M == 0) return cudaSuccess;
    if (static_cast<size_t>(M) > kMaxGridX) {
        return cudaErrorInvalidConfiguration;
    }
    if (D <= 256) {
        fitq2_kernels::fitq2_rmsnorm_rot_a8_block128_kernel<4><<<static_cast<unsigned>(M), 128u, 0, stream>>>(
            x, weight, signs_in, y_opt, a_q, a_scale, a_sum, M, D, eps, add_one ? 1 : 0, dtype);
    } else {
        fitq2_kernels::fitq2_rmsnorm_rot_a8_block128_kernel<8><<<static_cast<unsigned>(M), 256u, 0, stream>>>(
            x, weight, signs_in, y_opt, a_q, a_scale, a_sum, M, D, eps, add_one ? 1 : 0, dtype);
    }
    return cudaGetLastError();
}

cudaError_t fitq2_silu_mul_rot_a8_block128(
    const void* gu,
    const int8_t* signs_in,
    const int64_t* eids,
    int8_t* a_q,
    float* a_scale,
    int32_t* a_sum,
    int P,
    int K,
    int in_dtype,
    int per_expert,
    cudaStream_t stream
) {
    if (!gu || !signs_in || !a_q || !a_scale || !a_sum ||
        P < 0 || K <= 0 || (K % 128) != 0 || !valid_float_dtype(in_dtype) ||
        (per_expert != 0 && !eids)) {
        return cudaErrorInvalidValue;
    }
    if (P == 0) return cudaSuccess;

    size_t total_blks = 0u;
    if (!checked_mul_sz(static_cast<size_t>(P), static_cast<size_t>(K >> 7), total_blks)) {
        return cudaErrorInvalidValue;
    }
    const size_t grid = (total_blks + 3u) >> 2;
    if (grid > kMaxGridX || total_blks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return cudaErrorInvalidConfiguration;
    }
    fitq2_kernels::fitq2_silu_mul_rot_a8_block128_kernel<<<static_cast<unsigned>(grid), 128, 0, stream>>>(
        gu, signs_in, eids, a_q, a_scale, a_sum, P, K, in_dtype, per_expert ? 1 : 0);
    return cudaGetLastError();
}

cudaError_t fitq2_unrot_out_128(
    const void* y_in,
    const int8_t* signs_out,
    const int64_t* eids,
    void* out,
    int M,
    int N,
    float scale,
    int in_dtype,
    int out_dtype,
    int per_expert,
    cudaStream_t stream
) {
    if (!y_in || !signs_out || !out ||
        M < 0 || N <= 0 || (N % 128) != 0 ||
        !valid_float_dtype(in_dtype) || !valid_float_dtype(out_dtype) ||
        (per_expert != 0 && !eids)) {
        return cudaErrorInvalidValue;
    }
    if (M == 0) return cudaSuccess;

    size_t total_blks = 0u;
    if (!checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(N >> 7), total_blks)) {
        return cudaErrorInvalidValue;
    }
    const size_t grid = (total_blks + 3u) >> 2;
    if (grid > kMaxGridX || total_blks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return cudaErrorInvalidConfiguration;
    }
    fitq2_kernels::fitq2_unrot_out_128_kernel<<<static_cast<unsigned>(grid), 128, 0, stream>>>(
        y_in, signs_out, eids, out, M, N, scale, in_dtype, out_dtype, per_expert ? 1 : 0);
    return cudaGetLastError();
}

cudaError_t fitq2_a8_dequant(
    const int8_t* a_q,
    const float* a_scale,
    void* out,
    size_t total_elems,
    int out_dtype,
    cudaStream_t stream
) {
    if (!a_q || !a_scale || !out || !valid_float_dtype(out_dtype)) {
        return cudaErrorInvalidValue;
    }
    if (total_elems == 0) return cudaSuccess;

    const size_t grid = (total_elems + 255u) >> 8;
    if (grid > kMaxGridX) return cudaErrorInvalidConfiguration;
    fitq2_kernels::fitq2_a8_dequant_kernel<<<static_cast<unsigned>(grid), 256, 0, stream>>>(
        a_q, a_scale, out, total_elems, out_dtype);
    return cudaGetLastError();
}

cudaError_t fitq2_linear_gemv(
    int code_id,
    const uint32_t* a_q32,
    const float* a_scale,
    const int32_t* a_sum,
    const uint32_t* streams,
    const float* s_row_unit,
    const int8_t* signs_out,
    void* out,
    int M,
    int N,
    int K,
    int split_k,
    int rot_out,
    int out_dtype,
    float* partials_scratch,
    size_t scratch_bytes,
    cudaStream_t stream
) {
    if (!valid_code(code_id) || !a_q32 || !a_scale || !a_sum || !streams || !s_row_unit || !out ||
        !aligned_to(a_q32, 16) ||
        M < 0 || N <= 0 || K <= 0 || (K % 128) != 0 || (N % 16) != 0 ||
        !valid_float_dtype(out_dtype) ||
        !(rot_out == 1 || (rot_out == 128 && (N % 128) == 0 && signs_out != nullptr))) {
        return cudaErrorInvalidValue;
    }
    if (M == 0) return cudaSuccess;

    const size_t grid_n = (static_cast<size_t>(N) + 127u) >> 7;
    const size_t grid_m = (static_cast<size_t>(M) + 3u) >> 2;
    if (grid_n > kMaxGridX || grid_m > kMaxGridYZ) return cudaErrorInvalidConfiguration;

    const int sk = clamp_split_k(split_k, K);
    if (!validate_splitk_scratch(M, N, sk, out_dtype, out, partials_scratch, scratch_bytes)) {
        return cudaErrorInvalidValue;
    }

    void* dst = (sk > 1) ? static_cast<void*>(partials_scratch) : out;
    FITQ2_DISPATCH_CODE(code_id, fitq2_kernels::launch_linear_gemv,
        a_q32, a_scale, a_sum, streams, s_row_unit, signs_out,
        dst, M, N, K, sk, rot_out, out_dtype, stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (sk > 1) {
        dim3 epi_grid(static_cast<unsigned>(grid_n), static_cast<unsigned>(grid_m), 1u);
        fitq2_kernels::fitq2_splitk_epilogue_kernel<<<epi_grid, 128, 0, stream>>>(
            partials_scratch, s_row_unit, signs_out, nullptr, out, M, N, sk, rot_out, out_dtype);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

cudaError_t fitq2_moe_gemv(
    int code_id,
    const uint32_t* a_q32,
    const float* a_scale,
    const int32_t* a_sum,
    const int64_t* eids,
    const uint32_t* streams,
    const float* s_row_unit,
    const int8_t* signs_out,
    void* out,
    int P,
    int N,
    int K,
    int tok_div,
    int split_k,
    int rot_out,
    int out_dtype,
    float* partials_scratch,
    size_t scratch_bytes,
    cudaStream_t stream
) {
    if (!valid_code(code_id) || !a_q32 || !a_scale || !a_sum || !eids || !streams || !s_row_unit || !out ||
        !aligned_to(a_q32, 16) ||
        P < 0 || N <= 0 || K <= 0 || (K % 128) != 0 || (N % 16) != 0 || tok_div <= 0 ||
        (tok_div > 1 && (P % tok_div) != 0) ||
        !valid_float_dtype(out_dtype) ||
        !(rot_out == 1 || (rot_out == 128 && (N % 128) == 0 && signs_out != nullptr))) {
        return cudaErrorInvalidValue;
    }
    if (P == 0) return cudaSuccess;

    const size_t grid_n = (static_cast<size_t>(N) + 127u) >> 7;
    if (grid_n > kMaxGridX) return cudaErrorInvalidConfiguration;

    const int sk = clamp_split_k(split_k, K);
    const int max_p_chunk = static_cast<int>((kMaxGridYZ / static_cast<size_t>(tok_div)) * static_cast<size_t>(tok_div));
    if (max_p_chunk <= 0) return cudaErrorInvalidConfiguration;
    const int chunk_cap = std::min(P, max_p_chunk);

    if (!validate_splitk_scratch(chunk_cap, N, sk, out_dtype, out, partials_scratch, scratch_bytes)) {
        return cudaErrorInvalidValue;
    }
    if (sk > 1) {
        size_t full_out_bytes = 0u;
        size_t req_scratch = fitq2_splitk_scratch_bytes(chunk_cap, N, K, sk);
        if (!checked_mul_sz(static_cast<size_t>(P), static_cast<size_t>(N), full_out_bytes) ||
            !checked_mul_sz(full_out_bytes, dtype_elem_bytes(out_dtype), full_out_bytes) ||
            ranges_overlap(out, full_out_bytes, partials_scratch, req_scratch)) {
            return cudaErrorInvalidValue;
        }
    }

    const size_t out_elem_b = dtype_elem_bytes(out_dtype);
    const size_t k_words = static_cast<size_t>(K >> 2);
    const size_t n_blk = static_cast<size_t>(K >> 7);

    // Chunk across complete token boundaries when P > 65535 (P1-06 & P1-10 fix!).
    const size_t P_u = static_cast<size_t>(P);
    for (size_t p0 = 0; p0 < P_u; ) {
        const size_t rem = P_u - p0;
        const int pc = static_cast<int>(rem > static_cast<size_t>(max_p_chunk) ? static_cast<size_t>(max_p_chunk) : rem);
        const size_t a0 = (tok_div > 1) ? (p0 / static_cast<size_t>(tok_div)) : p0;
        const uint32_t* aq_c = a_q32 + a0 * k_words;
        const float* sc_c    = a_scale + a0 * n_blk;
        const int32_t* su_c  = a_sum + a0 * n_blk;
        const int64_t* e_c   = eids + p0;
        void* out_c = static_cast<uint8_t*>(out) + p0 * static_cast<size_t>(N) * out_elem_b;
        void* dst = (sk > 1) ? static_cast<void*>(partials_scratch) : out_c;

        FITQ2_DISPATCH_CODE(code_id, fitq2_kernels::launch_moe_direct,
            aq_c, sc_c, su_c, e_c, streams, s_row_unit, signs_out,
            dst, pc, N, K, tok_div, sk, rot_out, out_dtype, stream);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        if (sk > 1) {
            dim3 epi_grid(static_cast<unsigned>(grid_n), static_cast<unsigned>((static_cast<size_t>(pc) + 3u) >> 2), 1u);
            fitq2_kernels::fitq2_splitk_epilogue_kernel<<<epi_grid, 128, 0, stream>>>(
                partials_scratch, s_row_unit, signs_out, e_c, out_c, pc, N, sk, rot_out, out_dtype);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        p0 += static_cast<size_t>(pc);
    }
    return cudaSuccess;
}

cudaError_t fitq2_moe_sort_tiles(
    const int64_t* eids_flat,
    int32_t* sorted_tok_idx,
    int32_t* sorted_pair_idx,
    int64_t* sorted_eid,
    int32_t* tile_eid,
    int32_t* tile_start,
    int32_t* tile_len,
    int32_t* num_tiles,
    int P,
    int E,
    int top_k,
    cudaStream_t stream
) {
    if (!eids_flat || !sorted_tok_idx || !sorted_pair_idx || !sorted_eid ||
        !tile_eid || !tile_start || !tile_len || !num_tiles ||
        P < 0 || E <= 0 || E > 512 || top_k <= 0) {
        return cudaErrorInvalidValue;
    }
    if (P == 0) {
        return cudaMemsetAsync(num_tiles, 0, sizeof(int32_t), stream);
    }
    fitq2_kernels::fitq2_moe_sort_tiles_kernel<<<1, 512, 0, stream>>>(
        eids_flat, sorted_tok_idx, sorted_pair_idx, sorted_eid,
        tile_eid, tile_start, tile_len, num_tiles, P, E, top_k);
    return cudaGetLastError();
}

cudaError_t fitq2_moe_grouped_gemv(
    int code_id,
    const uint32_t* a_q32,
    const float* a_scale,
    const int32_t* a_sum,
    const int32_t* idx,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_len,
    const int32_t* num_tiles,
    const uint32_t* streams,
    const float* s_row_unit,
    const int8_t* signs_out,
    void* out,
    int N,
    int K,
    int rot_out,
    int out_dtype,
    int use_tok_idx,
    int grid_y,
    cudaStream_t stream
) {
    if (!valid_code(code_id) || !a_q32 || !a_scale || !a_sum || !idx ||
        !tile_eid || !tile_start || !tile_len || !num_tiles ||
        !streams || !s_row_unit || !out ||
        !aligned_to(a_q32, 16) ||
        N <= 0 || K <= 0 || (K % 128) != 0 || (N % 16) != 0 ||
        grid_y <= 0 || static_cast<size_t>(grid_y) > kMaxGridYZ ||
        !valid_float_dtype(out_dtype) ||
        !(rot_out == 1 || (rot_out == 128 && (N % 128) == 0 && signs_out != nullptr))) {
        return cudaErrorInvalidValue;
    }

    FITQ2_DISPATCH_CODE(code_id, fitq2_kernels::launch_moe_grouped,
        a_q32, a_scale, a_sum, idx, tile_eid, tile_start, tile_len, num_tiles,
        streams, s_row_unit, signs_out, out, N, K, rot_out, out_dtype,
        use_tok_idx ? 1 : 0, grid_y, stream);
    return cudaGetLastError();
}

cudaError_t fitq2_moe_weighted_sum_add(
    const void* dn_out,
    const void* topk_w,
    const void* shared_out,
    void* out,
    int M,
    int top_k,
    int N,
    int dn_dtype,
    int w_dtype,
    int out_dtype,
    cudaStream_t stream
) {
    if (!dn_out || !topk_w || !out ||
        M < 0 || top_k <= 0 || N <= 0 ||
        !valid_float_dtype(dn_dtype) || !valid_float_dtype(w_dtype) || !valid_float_dtype(out_dtype)) {
        return cudaErrorInvalidValue;
    }
    size_t total = 0u;
    if (!checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(N), total)) {
        return cudaErrorInvalidValue;
    }
    if (total == 0) return cudaSuccess;

    const size_t grid = (total + 255u) >> 8;
    if (grid > kMaxGridX) return cudaErrorInvalidConfiguration;
    fitq2_kernels::fitq2_moe_weighted_sum_add_kernel<<<static_cast<unsigned>(grid), 256, 0, stream>>>(
        dn_out, topk_w, shared_out, out, M, top_k, N, dn_dtype, w_dtype, out_dtype);
    return cudaGetLastError();
}

cudaError_t fitq2_dequant_tiles(
    int code_id,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    void* out,
    int E,
    int N,
    int K,
    int out_dtype,
    cudaStream_t stream
) {
    if (!valid_code(code_id) || !streams || !out ||
        E <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0 ||
        !(valid_float_dtype(out_dtype) || out_dtype == DTYPE_RAW_U8) ||
        (out_dtype != DTYPE_RAW_U8 && !s_row) ||
        (out_dtype == DTYPE_RAW_U8 && !aligned_to(out, 4))) {
        return cudaErrorInvalidValue;
    }
    const size_t grid_n = (static_cast<size_t>(N) + 127u) >> 7;
    const size_t grid_k = static_cast<size_t>(K >> 4);
    if (grid_n > kMaxGridX || grid_k > kMaxGridYZ || static_cast<size_t>(E) > kMaxGridYZ) {
        return cudaErrorInvalidConfiguration;
    }

    FITQ2_DISPATCH_CODE(code_id, fitq2_kernels::launch_dequant_tiles,
        streams, s_row, unit, out, E, N, K, out_dtype, stream);
    return cudaGetLastError();
}

cudaError_t fitq2_plain8_gemv(
    const uint32_t* a_q32,
    const float* a_scale,
    const int32_t* a_sum,
    const uint8_t* u8_w,
    const float* s_row,
    const int8_t* signs_out,
    void* out,
    int M,
    int N,
    int K,
    int split_k,
    int rot_out,
    int out_dtype,
    float* partials_scratch,
    size_t scratch_bytes,
    cudaStream_t stream
) {
    if (!a_q32 || !a_scale || !a_sum || !u8_w || !s_row || !out ||
        !aligned_to(a_q32, 16) || !aligned_to(u8_w, 16) ||
        M < 0 || N <= 0 || K <= 0 || (K % 128) != 0 || (N % 16) != 0 ||
        !valid_float_dtype(out_dtype) ||
        !(rot_out == 1 || (rot_out == 128 && (N % 128) == 0 && signs_out != nullptr))) {
        return cudaErrorInvalidValue;
    }
    if (M == 0) return cudaSuccess;

    const size_t grid_n = (static_cast<size_t>(N) + 127u) >> 7;
    const size_t grid_m = (static_cast<size_t>(M) + 3u) >> 2;
    if (grid_n > kMaxGridX || grid_m > kMaxGridYZ) return cudaErrorInvalidConfiguration;

    const int sk = clamp_split_k(split_k, K);
    if (!validate_splitk_scratch(M, N, sk, out_dtype, out, partials_scratch, scratch_bytes)) {
        return cudaErrorInvalidValue;
    }

    void* dst = (sk > 1) ? static_cast<void*>(partials_scratch) : out;
    if (M <= 1) {
        dim3 grid(static_cast<unsigned>(grid_n), static_cast<unsigned>(sk), 1u);
        fitq2_kernels::fitq2_plain8_gemv_kernel<1><<<grid, 256, 0, stream>>>(
            a_q32, a_scale, a_sum, u8_w, s_row, signs_out, dst, M, N, K, sk, rot_out, out_dtype);
    } else if (M == 2) {
        dim3 grid(static_cast<unsigned>(grid_n), static_cast<unsigned>(sk), 1u);
        fitq2_kernels::fitq2_plain8_gemv_kernel<2><<<grid, 256, 0, stream>>>(
            a_q32, a_scale, a_sum, u8_w, s_row, signs_out, dst, M, N, K, sk, rot_out, out_dtype);
    } else {
        dim3 grid(static_cast<unsigned>(grid_n), static_cast<unsigned>(sk), static_cast<unsigned>(grid_m));
        fitq2_kernels::fitq2_plain8_gemv_kernel<4><<<grid, 256, 0, stream>>>(
            a_q32, a_scale, a_sum, u8_w, s_row, signs_out, dst, M, N, K, sk, rot_out, out_dtype);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (sk > 1) {
        dim3 epi_grid(static_cast<unsigned>(grid_n), static_cast<unsigned>(grid_m), 1u);
        fitq2_kernels::fitq2_splitk_epilogue_kernel<<<epi_grid, 128, 0, stream>>>(
            partials_scratch, s_row, signs_out, nullptr, out, M, N, sk, rot_out, out_dtype);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

cudaError_t fitq2_dequant_plain8(
    const uint8_t* u8_w,
    const float* s_row,
    void* out,
    int N,
    int K,
    int out_dtype,
    cudaStream_t stream
) {
    if (!u8_w || !s_row || !out || !aligned_to(u8_w, 16) ||
        N <= 0 || K <= 0 || (K % 16) != 0 || !valid_float_dtype(out_dtype)) {
        return cudaErrorInvalidValue;
    }
    size_t total = 0u;
    if (!checked_mul_sz(static_cast<size_t>(N), static_cast<size_t>(K >> 4), total)) {
        return cudaErrorInvalidValue;
    }
    const size_t grid = (total + 255u) >> 8;
    if (grid > kMaxGridX) return cudaErrorInvalidConfiguration;
    fitq2_kernels::fitq2_dequant_plain8_kernel<<<static_cast<unsigned>(grid), 256, 0, stream>>>(
        u8_w, s_row, out, N, K, out_dtype);
    return cudaGetLastError();
}

cudaError_t fitq2_int8row_sym_gemv(
    const void* x,
    const int8_t* w_s8,
    const float* w_scale,
    void* out,
    int M,
    int N,
    int K,
    int in_dtype,
    int split_k,
    int out_dtype,
    float* partials_scratch,
    size_t scratch_bytes,
    cudaStream_t stream
) {
    if (!x || !w_s8 || !w_scale || !out || !aligned_to(w_s8, 16) || !aligned_to(x, 16) ||
        M < 0 || N <= 0 || K <= 0 || (K % 128) != 0 ||
        !valid_float_dtype(in_dtype) || !valid_float_dtype(out_dtype)) {
        return cudaErrorInvalidValue;
    }
    if (M == 0) return cudaSuccess;

    const size_t grid_n = (static_cast<size_t>(N) + 31u) >> 5;
    const size_t grid_m = (static_cast<size_t>(M) + 7u) >> 3;
    if (grid_n > kMaxGridX || grid_m > kMaxGridYZ) return cudaErrorInvalidConfiguration;

    const int sk = clamp_split_k(split_k, K);
    if (!validate_splitk_scratch(M, N, sk, out_dtype, out, partials_scratch, scratch_bytes)) {
        return cudaErrorInvalidValue;
    }

    void* dst = (sk > 1) ? static_cast<void*>(partials_scratch) : out;
    if (in_dtype == DTYPE_BF16) {
        launch_int8row_sym_gemv_m<DTYPE_BF16>(x, w_s8, w_scale, dst, M, N, K, sk, out_dtype, stream);
    } else if (in_dtype == DTYPE_FP16) {
        launch_int8row_sym_gemv_m<DTYPE_FP16>(x, w_s8, w_scale, dst, M, N, K, sk, out_dtype, stream);
    } else {
        launch_int8row_sym_gemv_m<DTYPE_FP32>(x, w_s8, w_scale, dst, M, N, K, sk, out_dtype, stream);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (sk > 1) {
        size_t total = 0u;
        if (!checked_mul_sz(static_cast<size_t>(M), static_cast<size_t>(N), total)) {
            return cudaErrorInvalidValue;
        }
        const size_t rgrid = (total + 255u) >> 8;
        if (rgrid > kMaxGridX) return cudaErrorInvalidConfiguration;
        fitq2_kernels::fitq2_int8row_sym_splitk_reduce_kernel<<<static_cast<unsigned>(rgrid), 256, 0, stream>>>(
            partials_scratch, w_scale, out, M, N, sk, out_dtype);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

cudaError_t fitq2_dequant_int8row_sym(
    const int8_t* w_s8,
    const float* w_scale,
    void* out,
    int N,
    int K,
    int out_dtype,
    cudaStream_t stream
) {
    if (!w_s8 || !w_scale || !out || !aligned_to(w_s8, 16) ||
        N <= 0 || K <= 0 || (K % 16) != 0 || !valid_float_dtype(out_dtype)) {
        return cudaErrorInvalidValue;
    }
    size_t total = 0u;
    if (!checked_mul_sz(static_cast<size_t>(N), static_cast<size_t>(K >> 4), total)) {
        return cudaErrorInvalidValue;
    }
    const size_t grid = (total + 255u) >> 8;
    if (grid > kMaxGridX) return cudaErrorInvalidConfiguration;
    fitq2_kernels::fitq2_dequant_int8row_sym_kernel<<<static_cast<unsigned>(grid), 256, 0, stream>>>(
        w_s8, w_scale, out, N, K, out_dtype);
    return cudaGetLastError();
}

} // namespace say_a::fitq2
