// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure CUDA C++ Drama 3 Backbone & Audio Tower Math Primitives (Zero Triton, Zero cuBLAS, Zero PyTorch).
// Every launch uses caller-provided static buffers so decode steps are 100% CUDA-Graph capture safe.
#pragma once

#include "say_a/fitq2_kernels.h"
#include "say_a/gpu_compat.h"
#include <cstddef>
#include <cstdint>

namespace say_a::fitq2 {

// ---------------------------------------------------------------------------
// Dense GEMV / Tiled & WMMA GEMM (Zero cuBLAS — BF16 / FP16 / FP32 -> FP32 accum)
// Computes Y[M, N] = X[M, K] @ W[N, K]^T (optional bias[N]).
// Works universally across sm_61..sm_120 (uses tiled GEMM on sm_61; WMMA Tensor Cores on sm_80+ BF16 / sm_75+ FP16).
// ---------------------------------------------------------------------------
cudaError_t ops_dense_linear(
    const void* x,      // [M, K] (dtype)
    const void* w,      // [N, K] (dtype)
    const void* bias,   // [N] (dtype) or nullptr
    void* y,            // [M, N] (out_dtype)
    int M,
    int N,
    int K,
    int dtype,          // DTYPE_BF16 | DTYPE_FP16 | DTYPE_FP32
    int out_dtype,      // DTYPE_BF16 | DTYPE_FP16 | DTYPE_FP32
    cudaStream_t stream = nullptr
);

// ---------------------------------------------------------------------------
// Normalization & Elementwise Ops
// ---------------------------------------------------------------------------

// y[row, i] = x[row, i] * rsqrt(mean(x^2) + eps) * (add_one ? (1 + w[i]) : w[i])
// Works for [M, D] or [B*T*H, head_dim] (last dim D must be in [1, 8192]).
cudaError_t ops_rmsnorm(
    const void* x,
    const void* weight, // [D]
    void* y,
    int rows,
    int D,
    float eps,
    bool add_one,       // true = ZeroCenteredRMSNorm, false = ordinary RMSNorm
    int dtype,
    int out_dtype,
    cudaStream_t stream = nullptr
);

// Gated DeltaNet output RMSNorm: y = rmsnorm(x) * weight * silu(z) (ordinary weight, NO +1)
// x_f32 is FP32 [M_tok, H_v, D_v]; z starts at z_base + tok * z_tok_stride + hv * D_v.
// When z_tok_stride == 0, defaults to H_v * D_v (contiguous).
cudaError_t ops_gated_rmsnorm(
    const float* x_f32,
    const void* z,
    const void* weight, // [D_v]
    void* y,            // [M_tok, H_v, D_v]
    int M_tok,
    int H_v,
    int D_v,
    int z_tok_stride,   // 0 -> H_v * D_v; e.g. 12288 when slicing directly from fused qkvz
    float eps,
    int dtype,
    cudaStream_t stream = nullptr
);

// out[i] = a[i] + b[i] (supports in-place out == a or out == b)
cudaError_t ops_residual_add(
    const void* a,
    const void* b,
    void* out,
    size_t n,
    int dtype,
    cudaStream_t stream = nullptr
);

// y[m, i] = silu(gu[m, i]) * gu[m, K + i] (for Shared Expert & Tower SwiGLU FFN)
cudaError_t ops_silu_mul_split(
    const void* gu,     // [M, 2*K]
    void* y,            // [M, K]
    int M,
    int K,
    int dtype,
    cudaStream_t stream = nullptr
);

// y[m, i] = silu(g[m, i]) * u[m, i] (when gate and up are separate buffers)
cudaError_t ops_silu_mul_pair(
    const void* g,      // [M, K]
    const void* u,      // [M, K]
    void* y,            // [M, K]
    int M,
    int K,
    int dtype,
    cudaStream_t stream = nullptr
);

// y[m, i] = x[m, i] * sigmoid(gate[m]) where gate is [M] (Shared Expert scalar gate)
cudaError_t ops_mul_sigmoid_scalar_gate(
    const void* x,      // [M, D]
    const void* gate,   // [M, 1]
    void* y,            // [M, D]
    int M,
    int D,
    int dtype,
    cudaStream_t stream = nullptr
);

// out[m, h, d] = attn_out[m, h, d] * sigmoid(gate)
// If interleaved_qg: gate is at gate_src[m * stride + h * (2*D) + D + d] (Backbone).
// Else:              gate is at gate_src[m * stride + h * D + d]         (Audio Tower).
// If gate_row_stride == 0, uses (interleaved_qg ? 2*H*D : H*D).
cudaError_t ops_attn_output_gate(
    const void* attn_out, // [M, H*D]
    const void* gate_src, // [M, gate_row_stride]
    void* out,            // [M, H*D] (supports in-place out == attn_out)
    int M,
    int H,
    int D,
    int gate_row_stride,
    bool interleaved_qg,
    int dtype,
    cudaStream_t stream = nullptr
);

// ---------------------------------------------------------------------------
// Rotary Position Embeddings (RoPE) — dynamic GPU position safe for CUDA Graph
// ---------------------------------------------------------------------------

// Applies RoPE in-place on [B, T, H, D] tensor where positions are either:
//   - pos_ptr[b] + t (when pos_ptr != nullptr, CUDA-Graph safe!)
//   - start_pos + t  (when pos_ptr == nullptr)
// interleaved == false: Backbone split-half (0..half-1 paired with half..rot_dim-1).
// interleaved == true : Audio Tower pairwise (2i paired with 2i+1).
cudaError_t ops_apply_rope_bthd(
    void* x,                // [B, T, H, D] in-place
    const int64_t* pos_ptr, // [B] GPU positions or nullptr
    int64_t start_pos,
    int B,
    int T,
    int H,
    int D,
    int rot_dim,
    float rope_theta,
    bool interleaved,
    int dtype,
    cudaStream_t stream = nullptr
);

// ---------------------------------------------------------------------------
// Gated DeltaNet (30 Backbone Layers — Zero Triton!)
// ---------------------------------------------------------------------------

// Compute g[M, H_v] = -exp(A_log) * softplus(a + dt_bias), beta[M, H_v] = sigmoid(b) in FP32.
cudaError_t ops_deltanet_gates(
    const void* a_proj,    // [M, H_v] dtype
    const void* b_proj,    // [M, H_v] dtype
    const float* A_log,    // [H_v] fp32
    const float* dt_bias,  // [H_v] fp32
    float* g_out,          // [M, H_v] fp32
    float* beta_out,       // [M, H_v] fp32
    int M,
    int H_v,
    int dtype,
    cudaStream_t stream = nullptr
);

// Causal depthwise Conv1d (kernel=4) + SiLU for T=1 decode step (CUDA-Graph safe!).
// Updates conv_state [B, C, 3] in-place and writes qkv_out [B, C] (dtype).
cudaError_t ops_causal_conv1d_step_silu(
    const void* qkv_in,    // [B, row_stride] (row_stride >= C, e.g. 12288 for fused qkvz)
    int row_stride,
    const void* weight,    // [C, 4] dtype
    void* conv_state,      // [B, C, 3] dtype (updated in-place!)
    void* qkv_out,         // [B, C] dtype
    int B,
    int C,
    int dtype,
    cudaStream_t stream = nullptr
);

// Causal depthwise Conv1d (kernel=4) + SiLU for multi-token prefill [B, T, C].
// Updates conv_state [B, C, 3] in-place with the last 3 inputs.
cudaError_t ops_causal_conv1d_prefill_silu(
    const void* qkv_in,    // [B, T, row_stride]
    int row_stride,
    const void* weight,    // [C, 4] dtype
    void* conv_state,      // [B, C, 3] dtype (updated in-place!)
    void* qkv_out,         // [B, T, C] dtype
    int B,
    int T,
    int C,
    int dtype,
    cudaStream_t stream = nullptr
);

// Exact FP32 Gated DeltaNet recurrent kernel for T >= 1 (keeps S[128,128] in registers!).
// qkv_act: [B, T, 2*H_k*D_k + H_v*D_v] (dtype); g, beta: [B, T, H_v] fp32.
// Updates ssm_state [B, H_v, 128, 128] fp32 in-place, writes y_out [B, T, H_v, 128] fp32.
cudaError_t ops_deltanet_recurrent(
    const void* qkv_act,   // [B, T, conv_dim]
    const float* g,        // [B, T, H_v]
    const float* beta,     // [B, T, H_v]
    float* ssm_state,      // [B, H_v, 128, 128] fp32
    float* y_out,          // [B, T, H_v, 128] fp32
    int B,
    int T,
    int H_k,
    int H_v,
    int D_k,               // 128
    int D_v,               // 128
    int dtype,
    cudaStream_t stream = nullptr
);

// ---------------------------------------------------------------------------
// Full GQA Attention (10 Backbone Layers + 13 Audio Tower Layers — Zero Triton!)
// ---------------------------------------------------------------------------

// Fused Q/K/V split + ZeroCenteredRMSNorm(Q, K) + RoPE(Q, K) + KV cache scatter!
// Supports BOTH fused QKV buffer (pass q_src=qkv, k_src=qkv+k_off, v_src=qkv+v_off with row strides)
// AND separate Q/K/V projections!
// Works for BOTH Backbone (interleaved_qg=true, interleaved_rope=false) and
// Audio Tower (interleaved_qg=false, interleaved_rope=true).
cudaError_t ops_qkv_prep_rope_scatter(
    const void* q_src,      // [B*T, q_row_stride]
    int q_row_stride,
    const void* k_src,      // [B*T, k_row_stride]
    int k_row_stride,
    const void* v_src,      // [B*T, v_row_stride]
    int v_row_stride,
    const void* q_norm_w,   // [D] ZeroCenteredRMSNorm weight (or nullptr to skip)
    const void* k_norm_w,   // [D] ZeroCenteredRMSNorm weight (or nullptr to skip)
    void* q_out,            // [B, T, H_q, D] contiguous output
    void* k_cache,          // [B, H_kv, cap, D]
    void* v_cache,          // [B, H_kv, cap, D]
    const int64_t* pos_ptr, // [B] GPU position or nullptr
    int64_t start_pos,
    int B,
    int T,
    int H_q,
    int H_kv,
    int cap,
    int D,
    int rot_dim,
    float rope_theta,
    float norm_eps,
    bool interleaved_qg,    // true: Q_h is first half of [Q_h | gate_h] per head; false: contiguous Q
    bool interleaved_rope,  // false: split-half (Backbone); true: pairwise (Tower)
    int dtype,
    cudaStream_t stream = nullptr
);

// Zero-copy T=1 GQA decode attention (online softmax over 0..pos[b], CUDA-Graph safe!).
cudaError_t ops_gqa_decode_attn(
    const void* q,         // [B, H_q, D]
    const void* k_cache,   // [B, H_kv, cap, D]
    const void* v_cache,   // [B, H_kv, cap, D]
    const int64_t* pos_ptr,// [B] GPU position
    void* out,             // [B, H_q, D]
    int B,
    int H_q,
    int H_kv,
    int cap,
    int D,
    int dtype,
    cudaStream_t stream = nullptr
);

// Multi-token causal GQA prefill: if k != nullptr && v != nullptr, writes K/V [B, T, H_kv, D]
// into cache at start_pos first; then computes causal attention for Q [B, T, H_q, D]
// against cache [0 .. start_pos + T - 1].
cudaError_t ops_gqa_prefill_attn(
    const void* q,         // [B, T, H_q, D]
    const void* k,         // [B, T, H_kv, D] or nullptr (if already scattered)
    const void* v,         // [B, T, H_kv, D] or nullptr (if already scattered)
    void* k_cache,         // [B, H_kv, cap, D]
    void* v_cache,         // [B, H_kv, cap, D]
    void* out,             // [B, T, H_q, D]
    int B,
    int T,
    int start_pos,
    int H_q,
    int H_kv,
    int cap,
    int D,
    int dtype,
    cudaStream_t stream = nullptr
);

// ---------------------------------------------------------------------------
// MoE Router + Embeddings + Audio Tower Prep + GPU Top-K/Top-P Sampler
// ---------------------------------------------------------------------------

// Softmax(logits [M, E]) -> Top-K normalized weights [M, top_k] (dtype) + int64 expert IDs [M, top_k].
cudaError_t ops_moe_router_topk(
    const void* logits,    // [M, E] (dtype, E <= 1024)
    void* topk_w,          // [M, top_k] (dtype)
    int64_t* topk_ids,     // [M, top_k] int64
    int M,
    int E,
    int top_k,
    int dtype,
    cudaStream_t stream = nullptr
);

// Dequantize selected rows of int8row embedding table [V, D] (u8 + fp16 scale) on GPU.
cudaError_t ops_embed_int8row_lookup(
    const int64_t* ids,    // [M]
    const uint8_t* u8_tbl, // [V, D]
    const uint16_t* sc_f16,// [V] fp16
    void* out,             // [M, D]
    int M,
    int V,
    int D,
    int out_dtype,
    cudaStream_t stream = nullptr
);

// Lookup exact BF16/FP16/FP32 embedding table [V, D] (for 16 MiB GPU decode cache & Tower embeddings).
cudaError_t ops_embed_lookup(
    const int64_t* ids,    // [M]
    const void* tbl,       // [V, D] dtype
    void* out,             // [M, D] dtype
    int M,
    int V,
    int D,
    int dtype,
    cudaStream_t stream = nullptr
);

// Drama 3 Backbone embedding combiner:
// If frames[m, 0] in [sem_start, sem_end]:
//   out[m] = (text_emb[m] + sum_{cb=1..k_bb} cb_tbl[cb*cb_vocab + clamp(frames[m, 1+cb])]) / sqrt(1 + k_bb)
// Else: out[m] = text_emb[m].
cudaError_t ops_tower_embed_backbone(
    const int64_t* frames, // [M, frame_cols] (frame_cols = 1 + num_codebooks)
    const void* text_emb,  // [M, D]
    const void* cb_tbl,    // [num_codebooks * cb_vocab, D]
    void* out,             // [M, D] (may alias text_emb)
    int M,
    int D,
    int frame_cols,
    int cb_vocab,
    int k_bb,
    int64_t sem_start,
    int64_t sem_end,
    int dtype,
    cudaStream_t stream = nullptr
);

// Drama 3 Audio Tower unseen residual codebook sum (cb = 1+k_bb .. num_codebooks-1):
// Zero when prev_frames[m, 0] is not semantic.
cudaError_t ops_tower_unseen_embed(
    const int64_t* prev_frames, // [M, frame_cols]
    const void* cb_tbl,         // [num_codebooks * cb_vocab, D]
    void* out,                  // [M, D]
    int M,
    int D,
    int frame_cols,
    int num_codebooks,
    int cb_vocab,
    int k_bb,
    int64_t sem_start,
    int64_t sem_end,
    int dtype,
    cudaStream_t stream = nullptr
);

// Fused Audio Tower layer input prep:
//   e = is_sem ? emb_tbl[clamp(codes[m], 0, V-1)] : 0;
//   if (extra_emb) e += extra_emb[m];
//   out_eh[m, 0..D-1]   = ZeroCenteredRMSNorm(e, enorm_w)
//   out_eh[m, D..2*D-1] = ZeroCenteredRMSNorm(hidden[m], hnorm_w)
cudaError_t ops_tower_prep_eh(
    const int64_t* codes,    // [M]
    const int64_t* main_tok, // [M] (used to check sem_start <= tok <= sem_end)
    const void* emb_tbl,     // [V, D]
    const void* extra_emb,   // [M, D] or nullptr
    const void* hidden,      // [M, D]
    const void* enorm_w,     // [D]
    const void* hnorm_w,     // [D]
    void* out_eh,            // [M, 2*D]
    int M,
    int V,
    int D,
    int64_t sem_start,
    int64_t sem_end,
    float eps,
    int dtype,
    cudaStream_t stream = nullptr
);

// 1-CTA GPU Top-K / Top-P categorical sampler (binary-search nucleus + Philox Gumbel-max, CUDA-Graph safe!).
cudaError_t ops_sample_top_k_top_p(
    const void* logits,    // [B, V] dtype (V <= 8192)
    int64_t* out_idx,      // [B] int64
    const int32_t* step_ptr,// [1] GPU step counter (or nullptr -> step = 0)
    const int32_t* seed_ptr,// [1] GPU seed (or nullptr to use seed_base)
    int32_t seed_base,
    int32_t salt,
    int B,
    int V,
    float temperature,
    int top_k,
    float top_p,
    int dtype,
    cudaStream_t stream = nullptr
);

// ---------------------------------------------------------------------------
// Single-CUDA-Graph Decode Step Control Kernels (Zero Host Syncs!)
// ---------------------------------------------------------------------------

// RAS selection + Tower KV pos/seqlen advance + clean_frame[:, 0..1] init.
cudaError_t ops_ras_select_and_init_step(
    const int64_t* draw_cand,    // [B] candidate index
    const int64_t* retry_cand,   // [B] candidate index
    const int64_t* candidates,   // [V_cand] candidate index -> token_id
    const int64_t* history,      // [B, ras_window]
    int64_t* main_cand_out,      // [B] selected candidate index
    int64_t* main_tok_out,       // [B] selected token_id
    int64_t* c0_out,             // [B] clamp(main_tok - sem_start, 0, cb_vocab-1)
    int64_t* clean_frame,        // [B, frame_cols] writes col 0 = main_tok, col 1 = is_sem ? c0 : 0
    int64_t* tower_pos,          // [B]
    int64_t* tower_seqlen,       // [B]
    int B,
    int V_cand,
    int ras_window,
    int frame_cols,
    int cb_vocab,
    int64_t sem_start,
    int64_t sem_end,
    int64_t max_cap_idx,
    cudaStream_t stream = nullptr
);

// Commit residual codebook `cb_col` (2..frame_cols-1): zero if main_tok is not semantic.
cudaError_t ops_tower_commit_code(
    const int64_t* sampled_code, // [B]
    const int64_t* main_tok,     // [B]
    int64_t* clean_frame,        // [B, frame_cols]
    int B,
    int frame_cols,
    int cb_col,                  // 2..frame_cols-1
    int64_t sem_start,
    int64_t sem_end,
    cudaStream_t stream = nullptr
);

// Store clean_frame -> taken[step_gpu], update done_mask, shift history, copy prev_frame,
// and advance Backbone KV pos/seqlen.
cudaError_t ops_decode_commit_frame(
    const int64_t* clean_frame,  // [B, frame_cols]
    const int32_t* step_ptr,     // [1]
    int64_t* taken,              // [max_steps, B, frame_cols]
    uint8_t* done_mask,          // [B]
    int64_t* history,            // [B, ras_window]
    int64_t* prev_frame,         // [B, frame_cols]
    int64_t* bb_pos,             // [B]
    int64_t* bb_seqlen,          // [B]
    int B,
    int frame_cols,
    int ras_window,
    int max_steps,
    int64_t eos_id,
    int64_t max_cap_idx,
    cudaStream_t stream = nullptr
);

// Increment GPU step counter (*step_ptr += 1).
cudaError_t ops_step_increment(
    int32_t* step_ptr,
    cudaStream_t stream = nullptr
);

} // namespace say_a::fitq2
