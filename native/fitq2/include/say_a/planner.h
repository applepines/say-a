// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// 100% Data-Driven FITQ 2.0 Execution Planner (ZERO hardcoded model-name or GPU-name branches).
// All decisions derive strictly from config.json, fitq_manifest.json, and live hardware probes.
#pragma once

#include "say_a/config.h"
#include "say_a/cuda_utils.h"
#include "say_a/fitq2_kernels.h"
#include "say_a/manifest.h"

#include <cstdint>
#include <string>
#include <vector>

namespace say_a::fitq2 {

struct PlanRequest {
    int device_index = -1;       // -1 = auto-select best eligible CUDA GPU
    int requested_dtype = -1;    // -1 = auto (BF16 on sm_80+, FP16 on sm_61/sm_75); else DTYPE_BF16 | DTYPE_FP16
    int max_seq_len = 0;         // 0 = auto (4096 when 100% resident with VRAM headroom, else 2048); >0 = explicit
    int prefill_chunk = 64;      // TDR-safe prefill chunk size
    bool allow_cpu_embed = true; // Keep 252k embed_tokens in CPU RAM + 16 MiB GPU decode candidate cache
    bool allow_fusion = true;    // Auto-fuse compatible vertical projections (qkvz, qkv, sh_gu)
    uint64_t vram_reserve_bytes = 512ull * 1024ull * 1024ull; // Headroom for WDDM / OS / runtime
    uint64_t vram_budget_override = 0; // Optional hard VRAM cap (e.g. for 4 GiB / 8 GiB testing)
    uint64_t extra_reclaimable_vram_bytes = 0; // Caller-held VRAM to be freed before actual load (pre-flight only)
};

struct LayerPlan {
    int layer_idx = 0;
    bool is_linear_attn = false;
    bool fuse_qkv_or_qkvz = false;
    bool fuse_shared_gu = false;
    bool shared_reuses_moe_a8 = false;
    bool core_offloaded = false; // true = stream Core Fitq2LinearOp weights from CPU RAM (Tier 3 low-VRAM)
    bool moe_resident = true;    // false = dynamic per-layer LRU offload (M4)
    int moe_lru_slots = 0;       // active GPU LRU slots when !moe_resident
    uint64_t core_bytes = 0;
    uint64_t core_offload_bytes = 0; // bytes saved on GPU when core_offloaded == true
    uint64_t core_max_op_bytes = 0;  // largest single Fitq2LinearOp weight in this layer
    uint64_t moe_full_bytes = 0;
};

struct WorkspaceLayout {
    int prefill_chunk = 64;
    int max_proj_N = 0;
    int max_proj_K = 0;
    size_t splitk_bytes = 0;
    size_t w_deq_bytes = 0;
    size_t w_stage_bytes = 0; // Reusable GPU staging slot ONLY when Tower/Core linear offload is active
    size_t y_tilde_bytes = 0;
    uint64_t total_bytes = 0;
};

struct ExecutionPlan {
    int device_index = 0;
    GpuInfo gpu;
    HostMemoryInfo host_mem;

    int compute_dtype = DTYPE_BF16; // DTYPE_BF16 | DTYPE_FP16
    int max_seq_len = 2048;
    int prefill_chunk = 64;
    int num_experts = 256;
    bool embed_on_cpu = true;
    bool allow_fusion = true;
    bool has_slim_heads = false;
    bool gpu_shared_detected = false;
    uint64_t gpu_other_used_bytes = 0;
    bool moe_shared_pool = false; // Shared 2-bank ping-pong MoE GPU pool across all 40 layers (~17 MiB)
    WorkspaceLayout workspace;

    uint64_t available_vram_bytes = 0;
    uint64_t embed_vram_bytes = 0;
    uint64_t non_moe_vram_bytes = 0;
    uint64_t moe_vram_bytes = 0;
    uint64_t kv_state_vram_bytes = 0;
    uint64_t workspace_vram_bytes = 0;
    uint64_t estimated_peak_vram_bytes = 0;
    uint64_t min_vram_bytes = 0;           // Minimum feasible VRAM budget at maximum CPU offload
    uint64_t full_resident_vram_bytes = 0; // VRAM budget needed for 100% GPU-resident execution
    uint64_t pinned_staging_cap_bytes = 0;
    uint64_t pinned_offload_budget_bytes = 0;

    int resident_moe_layers = 0;
    int offloaded_moe_layers = 0;
    int total_tower_layers = 0;
    int offloaded_tower_layers = 0;
    int offloaded_core_layers = 0;
    uint64_t max_offloaded_linear_bytes = 0;
    std::vector<bool> tower_layer_offloaded; // [0..shared-1] shared, [shared..total-1] residual
    std::vector<LayerPlan> layers;

    bool any_linear_offloaded() const noexcept {
        return offloaded_tower_layers > 0 || offloaded_core_layers > 0;
    }

    std::string summary() const;
};

// Pure metadata compatibility check for vertical projection fusion (works for plain8 & packed!).
bool can_fuse_manifest_linears(
    const Fitq2Checkpoint& ckpt,
    const std::vector<std::string>& names
) noexcept;

// Single-source-of-truth workspace VRAM layout consumed identically by planner, loader, and engine (P1-A).
WorkspaceLayout compute_workspace_layout(
    const Drama3Config& cfg,
    int prefill_chunk,
    size_t w_stage_bytes = 0,
    bool need_w_deq = true
) noexcept;

ExecutionPlan plan_execution(
    const Drama3Config& cfg,
    const Fitq2Checkpoint& ckpt,
    const PlanRequest& req = {}
);

} // namespace say_a::fitq2
