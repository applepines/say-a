// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure C++20/CUDA FITQ 2.0 Drama 3 Model Structures & Streaming Low-RAM Loader.
#pragma once

#include "say_a/config.h"
#include "say_a/cuda_utils.h"
#include "say_a/fitq2_kernels.h"
#include "say_a/manifest.h"
#include "say_a/planner.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace say_a::fitq2 {

enum class LinearKind {
    None = 0,
    Plain8,
    Packed,
    Int8RowSym,
    Exact,
};

// Static GPU scratch buffer used by Fitq2LinearOp (zero allocations inside decode/CUDA Graph!).
struct LinearScratch {
    DeviceBuffer a_q;         // [max_M, max_K] int8
    DeviceBuffer a_scale;     // [max_M, max_K/128] fp32
    DeviceBuffer a_sum;       // [max_M, max_K/128] int32
    DeviceBuffer splitk;      // split-K partials scratch
    DeviceBuffer x_hat;       // prefill a8_dequant [max_M, max_K] compute_dtype
    DeviceBuffer w_deq;       // prefill chunked weight dequant [chunk_N, max_K] compute_dtype
    DeviceBuffer w_stage;     // reusable GPU staging slot for CPU-offloaded Tower/Core linear weights
    PinnedBuffer h_w_stage[2]; // double-buffered pinned host DMA buffers (ONLY when w_stage_bytes > 0)
    cudaEvent_t h_w_ev[2] = {nullptr, nullptr};
    bool h_w_inflight[2] = {false, false};
    int h_w_cur = 0;
    int stage_device_idx = -1;
    DeviceBuffer y_tilde;     // prefill unrotated output [max_M, max_N] compute_dtype

    LinearScratch() = default;
    ~LinearScratch();
    LinearScratch(const LinearScratch&) = delete;
    LinearScratch& operator=(const LinearScratch&) = delete;

    void ensure_allocated(const WorkspaceLayout& layout, uint64_t pinned_cap_bytes = 0, int device_idx = -1);
    cudaError_t stage_host_weight(const void* src, size_t nbytes, bool is_pinned, cudaStream_t stream);
};

struct Fitq2LinearOp {
    LinearKind kind = LinearKind::None;
    int N = 0;
    int K = 0;
    int code_id = -1;
    int rot_in = 1;
    int rot_out = 1;
    float unit = 1.0f;
    bool offloaded = false;  // true = weight matrix lives in CPU host memory & streams into scratch.w_stage

    DeviceBuffer weight_buf; // u8 [N,K] | streams [K/16,N/16,W] | w_s8 [N,K] | exact [N,K] (empty when offloaded)
    PinnedBuffer cpu_weight_pinned;        // direct zero-memcpy pinned CPU backing when within pinned offload budget
    std::vector<uint8_t> cpu_weight_bytes; // pageable CPU backing fallback when pinned budget is exhausted
    DeviceBuffer s_row;      // [N] fp32 (Plain8, Packed, Int8RowSym scale)
    DeviceBuffer s_row_unit; // [N] fp32 (Packed only: s_row * unit)
    std::shared_ptr<DeviceBuffer> signs_in; // shared [K] int8
    DeviceBuffer signs_out;  // [N] int8

    bool valid() const noexcept { return kind != LinearKind::None; }
    const void* cpu_weight_data() const noexcept {
        return cpu_weight_pinned.data() ? cpu_weight_pinned.data() : cpu_weight_bytes.data();
    }
    size_t cpu_weight_nbytes() const noexcept {
        return cpu_weight_pinned.data() ? cpu_weight_pinned.size() : cpu_weight_bytes.size();
    }
    bool cpu_weight_is_pinned() const noexcept { return cpu_weight_pinned.data() != nullptr; }

    cudaError_t forward(
        const void* x,
        void* y,
        int M,
        int dtype,
        LinearScratch& scratch,
        cudaStream_t stream = nullptr
    ) const;

    // Fast path when caller already computed rotated A8 for `x` with matching `signs_in`!
    cudaError_t forward_from_a8(
        const int8_t* a_q,
        const float* a_scale,
        const int32_t* a_sum,
        void* y,
        int M,
        int dtype,
        LinearScratch& scratch,
        cudaStream_t stream = nullptr
    ) const;
};

struct DeltaNetLayerWeights {
    bool fused_qkvz = false;
    Fitq2LinearOp combined_qkvz;
    Fitq2LinearOp in_proj_qkv;
    Fitq2LinearOp in_proj_z;
    Fitq2LinearOp out_proj;
    DeviceBuffer in_proj_a;    // [H_v, H] compute_dtype
    DeviceBuffer in_proj_b;    // [H_v, H] compute_dtype
    DeviceBuffer conv1d_w;     // [conv_dim, 4] compute_dtype
    DeviceBuffer A_log;        // [H_v] fp32
    DeviceBuffer dt_bias;      // [H_v] fp32
    DeviceBuffer norm_w;       // [D_v] compute_dtype (ordinary RMSNorm, NO +1)
};

struct FullAttnLayerWeights {
    bool fused_qkv = false;
    Fitq2LinearOp combined_qkv;
    Fitq2LinearOp q_proj;
    Fitq2LinearOp k_proj;
    Fitq2LinearOp v_proj;
    Fitq2LinearOp o_proj;
    DeviceBuffer q_norm_w;     // [D] compute_dtype (ZeroCentered)
    DeviceBuffer k_norm_w;     // [D] compute_dtype (ZeroCentered)
};

struct MoELayerWeights {
    int num_experts = 256;
    int top_k = 8;
    int hidden = 2048;
    int inter = 512;
    int gu_code_id = -1;
    int dn_code_id = -1;
    int gu_rot_out = 128;
    int dn_rot_out = 128;
    bool gu_per_expert_in = false;
    bool dn_per_expert_in = false;
    bool fused_sh_gu = false;
    bool sh_reuses_moe_a8 = false;
    bool resident = true;
    int lru_slots = 0;
    size_t gu_words_per_exp = 0;
    size_t dn_words_per_exp = 0;

    DeviceBuffer gate_w;       // [E, H] compute_dtype
    DeviceBuffer sgate_w;      // [1, H] compute_dtype

    Fitq2LinearOp sh_gu;       // fused [2*I, H] when fused_sh_gu
    Fitq2LinearOp sh_g;        // [I, H] when !fused_sh_gu
    Fitq2LinearOp sh_u;        // [I, H] when !fused_sh_gu
    Fitq2LinearOp sh_dn;       // [H, I]

    DeviceBuffer gu_streams;   // [E, H/16, (2*I)/16, W_gu] uint32 (empty when !resident)
    DeviceBuffer gu_sru;       // [E, 2*I] fp32 (empty when !resident)
    DeviceBuffer gu_so;        // [E, 2*I] int8 (empty when !resident)
    std::shared_ptr<DeviceBuffer> gu_si; // [H] or [E, H] int8

    DeviceBuffer dn_streams;   // [E, I/16, H/16, W_dn] uint32 (empty when !resident)
    DeviceBuffer dn_sru;       // [E, H] fp32 (empty when !resident)
    DeviceBuffer dn_so;        // [E, H] int8 (empty when !resident)
    DeviceBuffer dn_si;        // [E, I] or [I] int8 (empty when !resident && dn_per_expert_in)

    // Pageable CPU backing arrays populated ONLY when !resident (zero pinned RAM bloat!)
    std::vector<uint32_t> cpu_gu_streams;
    std::vector<float> cpu_gu_sru;
    std::vector<int8_t> cpu_gu_so;
    std::vector<uint32_t> cpu_dn_streams;
    std::vector<float> cpu_dn_sru;
    std::vector<int8_t> cpu_dn_so;
    std::vector<int8_t> cpu_dn_si;
};

struct BackboneLayerWeights {
    int layer_idx = 0;
    bool is_linear_attn = false;
    DeviceBuffer input_ln_w;
    DeviceBuffer post_attn_ln_w;
    DeltaNetLayerWeights lin;
    FullAttnLayerWeights attn;
    MoELayerWeights moe;
};

struct TowerLayerWeights {
    DeviceBuffer embedding;       // [vocab_size, dim] compute_dtype
    DeviceBuffer enorm_w;         // [dim]
    DeviceBuffer hnorm_w;         // [dim]
    Fitq2LinearOp eh_proj;        // [dim, 2*dim]
    DeviceBuffer attn_norm_w;     // [dim]
    Fitq2LinearOp wqkv;           // [q_w + 2*kv_dim, dim]
    Fitq2LinearOp wo;             // [dim, q_dim]
    DeviceBuffer q_norm_w;        // [head_dim]
    DeviceBuffer k_norm_w;        // [head_dim]
    DeviceBuffer ffn_norm_w;      // [dim]
    Fitq2LinearOp w13;            // [2*inter, dim]
    Fitq2LinearOp w2;             // [dim, inter]
    DeviceBuffer final_ln_w;      // [dim]
};

struct AudioTowerWeights {
    DeviceBuffer codebook_embeddings;          // [num_codebooks * vocab_size, dim]
    std::vector<TowerLayerWeights> shared;     // 4 shared layers
    std::vector<TowerLayerWeights> residual;   // 9 residual layers
    std::vector<DeviceBuffer> heads;           // 9 x [vocab_size, dim] compute_dtype
};

struct Drama3Model {
    Drama3Config cfg;
    ExecutionPlan plan;
    int dtype = DTYPE_BF16;

    // Embeddings: either CPU int8row (+ 16 MiB GPU decode candidate table) or GPU int8row/exact
    bool embed_on_cpu = true;
    int embed_vocab = 0;
    int embed_dim = 0;
    std::vector<uint8_t> cpu_embed_u8;
    std::vector<uint16_t> cpu_embed_sc_f16;
    DeviceBuffer gpu_embed_u8;
    DeviceBuffer gpu_embed_sc_f16;
    DeviceBuffer gpu_embed_exact;

    // Decode candidate table: [EOS, sem_start..sem_end, LINE_HEAD_IDS(198, 252196)] (4,099 rows)
    std::vector<int64_t> candidates_cpu;
    DeviceBuffer d_candidates;         // [V_cand] int64
    DeviceBuffer d_cand_emb_tbl;       // [V_cand, H] compute_dtype (~16.01 MiB!)

    DeviceBuffer final_norm_w;         // [H] compute_dtype
    DeviceBuffer audio_head_w;         // [1 + cb_vocab, H] compute_dtype (4097 x 2048)
    DeviceBuffer audio_line_head_w;    // [1 + cb_vocab + 2, H] compute_dtype (4099 x 2048)

    std::vector<BackboneLayerWeights> layers;
    AudioTowerWeights tower;

    // Lookup arbitrary token IDs on CPU/GPU -> output device buffer [M, H] in `dtype` (for prefill)
    cudaError_t embed_tokens_to_gpu(
        const int64_t* ids_host,
        int M,
        void* d_out,
        cudaStream_t stream = nullptr
    ) const;
};

using LoadProgressFn = std::function<void(int done_layers, int total_layers, const std::string& stage)>;

// Streaming low-RAM loader for any FITQ 2.0 Drama 3 checkpoint (slim or full, plain8 or packed).
std::unique_ptr<Drama3Model> load_drama3_model(
    const std::filesystem::path& ckpt_dir,
    const PlanRequest& plan_req = {},
    LoadProgressFn progress = nullptr
);

} // namespace say_a::fitq2
