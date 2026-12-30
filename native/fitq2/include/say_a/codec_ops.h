// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure-CUDA Primitives for Drama 3 Modded-DAC Audio Codec (Zero cuDNN, Zero cuBLAS, Zero PyTorch).
// All tensors use time-major channels-last layout [T, C] so Conv1d/ConvTranspose1d/Transformer/RVQ
// share zero-transpose buffers and hit WMMA Tensor Cores via ops_dense_linear().
#pragma once

#include "say_a/fitq2_kernels.h"
#include "say_a/gpu_compat.h"
#include <cstddef>
#include <cstdint>

namespace say_a::fitq2 {

// Builds [M_slab, K_sz * C_in] im2col matrix for output steps [t_out_start .. t_out_start + M_slab - 1]
// from x [T_in, C_in] with optional left causal history hist [left_pad, C_in].
cudaError_t codec_im2col_1d(
    const void* x,
    const void* hist,   // [left_pad, C_in] or nullptr (zero-padded)
    void* col,          // [M_slab, K_sz * C_in]
    int T_in,
    int C_in,
    int K_sz,
    int stride,
    int dilation,
    int left_pad,
    int t_out_start,
    int M_slab,
    int dtype,
    cudaStream_t stream = nullptr
);

// Writes the last `hist_len` frames of concat(old_hist [hist_len, C], x [T_in, C]) into new_hist [hist_len, C].
// Handles both T_in >= hist_len and T_in < hist_len safely (new_hist must not alias old_hist when T_in < hist_len).
cudaError_t codec_update_hist_1d(
    const void* old_hist,
    const void* x,
    void* new_hist,
    int hist_len,
    int T_in,
    int C,
    int dtype,
    cudaStream_t stream = nullptr
);

// Overlap-add for DecoderBlock CausalConvTranspose1d(k = 2*s, stride = s):
// col: [T_in + 1, 2 * stride * C_out] (from x_in = [prev_x; x] @ W_t^T)
// bias: [C_out] (dtype, nullable)
// y:   [T_in * stride, C_out] (dtype)
cudaError_t codec_tconv_overlap_add(
    const void* col,
    const void* bias,
    void* y,
    int T_in,
    int stride,
    int C_out,
    int dtype,
    cudaStream_t stream = nullptr
);

// Causal depthwise Conv1d (groups == C, stride == 1, dilation == 1, left_pad == K_sz - 1).
// x: [T, C], hist: [K_sz - 1, C] (nullable), weight: [C, K_sz], bias: [C] (nullable), y: [T, C].
cudaError_t codec_dwconv1d_causal(
    const void* x,
    const void* hist,
    const void* weight,
    const void* bias,
    void* y,
    int T,
    int C,
    int K_sz,
    int dtype,
    cudaStream_t stream = nullptr
);

// Snake1d: y[t, c] = x + sin^2(a*x) / (a + 1e-9), ALWAYS computed in FP32 with FP32 alpha[C]!
// Supports in-place (y == x).
cudaError_t codec_snake1d(
    const void* x,
    const float* alpha_f32, // [C] FP32
    void* y,
    int T,
    int C,
    int dtype,
    cudaStream_t stream = nullptr
);

// LayerNorm(eps) over last dim C with FP32 weight[C] and bias[C] (ConvNeXt block).
// Supports in-place (y == x).
cudaError_t codec_layernorm_1d(
    const void* x,
    const float* weight_f32,
    const float* bias_f32,
    void* y,
    int T,
    int C,
    float eps,
    int dtype,
    cudaStream_t stream = nullptr
);

// Ordinary RMSNorm(eps) (NO +1) with FP32 weight[D] (CodecTransformer).
cudaError_t codec_rmsnorm_f32w(
    const void* x,
    const float* weight_f32,
    void* y,
    int T,
    int D,
    float eps,
    int dtype,
    cudaStream_t stream = nullptr
);

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), supports in-place.
cudaError_t codec_gelu_exact(
    const void* x,
    void* y,
    size_t n,
    int dtype,
    cudaStream_t stream = nullptr
);

// Residual + LayerScale / ConvNeXt gamma: out[t, c] = res[t, c] + x[t, c] * gamma_f32[c].
// Supports out == res.
cudaError_t codec_layerscale_res_add(
    const void* res,
    const void* x,
    const float* gamma_f32,
    void* out,
    int T,
    int C,
    int dtype,
    cudaStream_t stream = nullptr
);

// Final decoder activation: out_f32[i] = tanh(x[i]).
cudaError_t codec_tanh_f32(
    const void* x,
    float* out_f32,
    size_t n,
    int dtype,
    cudaStream_t stream = nullptr
);

// Split qkv[T, 3*H*D_h] -> Q, K, V [T, H, D_h] and apply BF16-rounded pairwise RoPE to Q and K
// at absolute positions `offset + t`.
cudaError_t codec_qkv_rope_split(
    const void* qkv,
    void* q_out,
    void* k_out,
    void* v_out,
    int T,
    int H,
    int D_h,
    int64_t offset,
    float rope_base,
    int dtype,
    cudaStream_t stream = nullptr
);

// Causal sliding-window multi-head attention (D_h == 64):
// Q: [T, H, 64], K_hist/V_hist: [hist_len, H, 64] (nullable when hist_len==0),
// K_new/V_new: [T, H, 64], Out: [T, H*64].
cudaError_t codec_sliding_window_attn(
    const void* q,
    const void* k_hist,
    const void* v_hist,
    const void* k_new,
    const void* v_new,
    void* out,
    int T,
    int H,
    int D_h,
    int hist_len,
    int valid_hist,
    int64_t offset,
    int window_size,
    int dtype,
    cudaStream_t stream = nullptr
);

// RVQ encode step (FP32): L2-normalize z_e[T, 8], cosine argmax against cb_norm[V, 8],
// write codes_out[T] (int32) and emb_out[T, 8] = cb_raw[codes_out[t]].
cudaError_t codec_rvq_encode_argmax(
    const float* z_e,
    const float* cb_norm,
    const float* cb_raw,
    int32_t* codes_out,
    float* emb_out,
    int T,
    int V,
    cudaStream_t stream = nullptr
);

// RVQ decode gather: emb_out[t, 0..7] = cb[clamp(codes[t], 0, V-1), 0..7].
cudaError_t codec_rvq_decode_gather(
    const int32_t* codes,
    const void* cb,
    void* emb_out,
    int T,
    int V,
    int dtype,
    cudaStream_t stream = nullptr
);

// In-place FP32 residual subtract: a[i] -= b[i].
cudaError_t codec_sub_f32_inplace(
    float* a,
    const float* b,
    size_t n,
    cudaStream_t stream = nullptr
);

// Cast/copy between FP32 and compute dtype (for RVQ decode sum -> decoder compute dtype).
cudaError_t codec_cast_buffer(
    const void* src,
    void* dst,
    size_t n,
    int src_dtype,
    int dst_dtype,
    cudaStream_t stream = nullptr
);

} // namespace say_a::fitq2
