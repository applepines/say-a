// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include "say_a/gpu_compat.h"
#include <cstddef>
#include <cstdint>

namespace say_a::fitq2 {

constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)

enum DtypeCode : int {
    DTYPE_BF16   = 0,
    DTYPE_FP16   = 1,
    DTYPE_FP32   = 2,
    DTYPE_RAW_U8 = 3, // Only valid for fitq2_dequant_tiles
};

int fitq2_code_from_name(const char* name) noexcept;
const char* fitq2_code_name(int code_id) noexcept;
int fitq2_code_words(int code_id) noexcept;
float fitq2_code_centre(int code_id) noexcept;

// Required scratch bytes for split-K GEMV launches (0 when effective split_k <= 1).
size_t fitq2_splitk_scratch_bytes(int rows, int N, int K, int split_k) noexcept;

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
    cudaStream_t stream = nullptr
);

// 1-pass fused RMSNorm + optional rounded output + Block-128 Hadamard rotation + A8 quantization.
// Rounds normalized values to `dtype` before sign-flip & FWHT-128 so output matches unfused
// `ops_rmsnorm` + `fitq2_rot_a8_block128` bit-exactly while eliminating 1 kernel launch & 1 HBM read
// (and 1 HBM write when `y_opt == nullptr`).
cudaError_t fitq2_rmsnorm_rot_a8_block128(
    const void* x,
    const void* weight,      // [D] in `dtype`
    const int8_t* signs_in,  // [D] int8
    void* y_opt,             // optional [M, D] in `dtype` (or nullptr to skip HBM write!)
    int8_t* a_q,             // [M, D] int8
    float* a_scale,          // [M, D/128] fp32
    int32_t* a_sum,          // [M, D/128] int32
    int M,
    int D,
    float eps,
    int add_one,             // 1 = ZeroCenteredRMSNorm (1 + w), 0 = ordinary RMSNorm (w)
    int dtype,
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

cudaError_t fitq2_a8_dequant(
    const int8_t* a_q,
    const float* a_scale,
    void* out,
    size_t total_elems,
    int out_dtype,
    cudaStream_t stream = nullptr
);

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
    size_t scratch_bytes = 0,
    cudaStream_t stream = nullptr
);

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
    size_t scratch_bytes = 0,
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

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
    cudaStream_t stream = nullptr
);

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
    size_t scratch_bytes = 0,
    cudaStream_t stream = nullptr
);

cudaError_t fitq2_dequant_plain8(
    const uint8_t* u8_w,
    const float* s_row,
    void* out,
    int N,
    int K,
    int out_dtype,
    cudaStream_t stream = nullptr
);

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
    size_t scratch_bytes = 0,
    cudaStream_t stream = nullptr
);

cudaError_t fitq2_dequant_int8row_sym(
    const int8_t* w_s8,
    const float* w_scale,
    void* out,
    int N,
    int K,
    int out_dtype,
    cudaStream_t stream = nullptr
);

} // namespace say_a::fitq2
