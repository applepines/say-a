// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure C++20/CUDA Drama 3 FITQ 2.0 Inference Engine:
//   - Chunked TDR-safe Prefill (40L Backbone + 13L Audio Tower)
//   - Zero-Allocation Single-CUDA-Graph Decode Step + RAS + 16 MiB Candidate Cache
//   - Official Teacher-Forced KL Evaluation Mode
#pragma once

#include "say_a/cuda_utils.h"
#include "say_a/gpu_compat.h"
#include "say_a/model.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace say_a::fitq2 {

constexpr int kMaxRasWindow = 64;

struct DecodeOptions {
    float temperature = 0.8f;
    int top_k = 30;
    float top_p = 0.8f;
    float ras_temperature = 1.0f;
    int ras_top_k = 30;
    float ras_top_p = 0.95f;
    int ras_window = 16;
    int max_new_frames = 1024;
    int32_t seed = 42;
    bool include_line_head = false;
    bool use_cuda_graph = true;
};

struct GenerateResult {
    int num_frames = 0;
    int frame_cols = 11;
    std::vector<int64_t> frames; // [num_frames, frame_cols] row-major (col 0=main tok, 1..10=c0..c9)
    bool hit_eos = false;
    bool used_cuda_graph = false;
    bool prefix_cache_hit = false;
    double prefill_ms = 0.0;
    double graph_capture_ms = 0.0;
    double decode_ms = 0.0;
    double ms_per_frame = 0.0;
    double realtime_x = 0.0; // Drama 3 native frame rate = 44100 / 2048 = 21.5332 Hz (46.44 ms/frame)
    uint64_t lru_hits = 0;
    uint64_t lru_misses = 0;
    uint64_t lru_bytes_h2d = 0;
    int vram_budget_events = 0;
};

struct TeacherEvalResult {
    int num_gen = 0;
    std::vector<float> c0_logits;   // [num_gen, 4097] fp32
    std::vector<float> tw_logits;   // [num_gen, 9, 4096] fp32
    std::vector<float> hidden_gen;  // [num_gen, 2048] fp32
};

class Drama3Engine {
public:
    explicit Drama3Engine(std::shared_ptr<const Drama3Model> model);
    ~Drama3Engine();

    Drama3Engine(const Drama3Engine&) = delete;
    Drama3Engine& operator=(const Drama3Engine&) = delete;

    // Resets all KV caches, DeltaNet states, and step counters to zero.
    void reset_caches();

    // Optional streaming callback invoked every poll stride (8 frames) with newly generated rows
    // `[num_new_frames, frame_cols]` (trimmed before EOS). Return false to cancel generation cleanly.
    using FrameCallback = std::function<bool(const int64_t* new_frames, int num_new_frames, int frame_cols, double elapsed_decode_ms)>;

    // Runs full chunked prefill + Single-CUDA-Graph decode generating up to opts.max_new_frames.
    // prompt_frames: [prompt_len, 11] int64 row-major.
    // Optional `sys_prefix_len` (>0 and < prompt_len) enables bit-exact chunk-aligned Host-RAM
    // prefix snapshot caching (zero GPU VRAM).
    // Threading contract: Drama3Engine is NOT thread-safe; callers must serialize generate(),
    // eval_teacher_forced(), reset_caches(), and clear_prefix_cache() externally (e.g. FifoGenGate).
    GenerateResult generate(
        const int64_t* prompt_frames,
        int prompt_len,
        const DecodeOptions& opts = {},
        FrameCallback on_frames = nullptr,
        int sys_prefix_len = 0
    );

    // Clears all cached reference system-prefix snapshots (frees Host RAM immediately).
    void clear_prefix_cache() noexcept;
    size_t prefix_cache_entries() const noexcept { return prefix_cache_entries_atomic_.load(std::memory_order_relaxed); }
    size_t prefix_cache_bytes() const noexcept { return prefix_cache_bytes_atomic_.load(std::memory_order_relaxed); }
    size_t prefix_cache_max_bytes() const noexcept { return prefix_cache_max_bytes_; }

    // Teacher-forced evaluation over full_seq [total_len, 11] with prompt_len prefix.
    // Produces c0_logits, tw_logits, hidden_gen for the `total_len - prompt_len` target steps.
    TeacherEvalResult eval_teacher_forced(
        const int64_t* full_frames,
        int total_len,
        int prompt_len
    );

    const Drama3Model& model() const noexcept { return *model_; }

private:
    struct GraphSignature {
        bool valid = false;
        float temperature = 0.0f;
        int top_k = 0;
        float top_p = 0.0f;
        float ras_temperature = 0.0f;
        int ras_top_k = 0;
        float ras_top_p = 0.0f;
        int ras_window = 0;
        int max_steps = 0;
        bool include_line_head = false;

        bool matches(const DecodeOptions& o, int cap_steps) const noexcept {
            return valid && temperature == o.temperature && top_k == o.top_k && top_p == o.top_p &&
                   ras_temperature == o.ras_temperature && ras_top_k == o.ras_top_k &&
                   ras_top_p == o.ras_top_p && ras_window == o.ras_window &&
                   max_steps == cap_steps && include_line_head == o.include_line_head;
        }
    };

    void destroy_graph() noexcept;
    void allocate_caches_and_workspace();
    void reset_caches_async(cudaStream_t stream);

    struct PrefixSnapshot {
        uint64_t hash1 = 0;
        uint64_t hash2 = 0;
        int prefix_len = 0;
        int frame_cols = 0;
        std::vector<int64_t> prefix_frames;
        std::vector<uint8_t> dn_conv_blob;
        std::vector<uint8_t> dn_ssm_blob;
        std::vector<uint8_t> bb_kv_blob;
        std::vector<uint8_t> tw_kv_blob;
        std::vector<uint8_t> carry_h_blob;
        size_t total_bytes = 0;
        uint64_t last_used_tick = 0;
    };

    PrefixSnapshot* find_prefix_snapshot(
        const int64_t* prompt_frames, int prefix_len, int frame_cols,
        uint64_t h1, uint64_t h2) noexcept;
    void restore_prefix_snapshot(const PrefixSnapshot& snap, void* d_carry_h, cudaStream_t stream);
    void save_prefix_snapshot(
        const int64_t* prompt_frames, int prefix_len, int frame_cols,
        uint64_t h1, uint64_t h2, const void* d_carry_h, cudaStream_t stream);
    void run_prefill_range(
        const int64_t* prompt_frames,
        int begin_pos,
        int end_pos,
        void* d_carry_h,
        bool& has_carry,
        std::vector<int64_t>& ids_chunk,
        std::vector<int64_t>& codes_all_host,
        std::vector<int64_t>& mtok_chunk,
        cudaStream_t stream
    );

    // Runs backbone layers on d_x [M, H] (in-place ping-pong into d_x) for positions [start_pos..start_pos+M-1]
    // When is_decode == true, M == 1 and GPU d_bb_pos is used (CUDA-Graph safe!).
    void run_backbone_layers(void* d_x, int M, int start_pos, bool is_decode, cudaStream_t stream);

    void run_deltanet_block(const BackboneLayerWeights& layer, int cache_slot,
                            const void* d_h, void* d_out, int M, bool is_decode,
                            bool have_qkvz_a8, cudaStream_t stream);
    void run_fullattn_block(const BackboneLayerWeights& layer, int cache_slot,
                            const void* d_h, void* d_out, int M, int start_pos, bool is_decode,
                            bool have_qkv_a8, cudaStream_t stream);
    void run_moe_shared_expert(const BackboneLayerWeights& layer, const void* d_h, int M,
                               bool have_shared_a8, LinearScratch& scratch, cudaStream_t stream);
    void run_moe_block(const BackboneLayerWeights& layer, const void* d_h, void* d_out, int M,
                       bool have_moe_x_a8, cudaStream_t stream);
    void run_moe_offloaded(const BackboneLayerWeights& layer, void* d_out, int M, cudaStream_t stream);

    // Split-CUDA-Graph + async copy_stream_ overlap primitives for offloaded M=1 decode
    void enqueue_decode_prefix_before_backbone(const DecodeOptions& opts, int max_steps, cudaStream_t stream);
    bool enqueue_backbone_layer_attn_and_postln(int li, cudaStream_t stream);
    void enqueue_moe_pre_offload_m1(const BackboneLayerWeights& layer, const void* d_h,
                                    bool have_moe_x_a8, cudaStream_t stream);
    void host_prepare_moe_offload_m1(const BackboneLayerWeights& layer, cudaStream_t compute_stream);
    void enqueue_moe_post_offload_m1(const BackboneLayerWeights& layer, void* d_out, cudaStream_t stream);
    bool capture_split_offload_graphs(const DecodeOptions& opts, int max_steps, cudaStream_t stream);
    void run_decode_step_offloaded(const DecodeOptions& opts, int max_steps, bool use_split_graph, cudaStream_t stream);

    void run_tower_layer(const TowerLayerWeights& layer, int cache_slot,
                         const int64_t* d_codes, const int64_t* d_main_tok,
                         const void* d_extra_emb, const void* d_hidden, void* d_out,
                         int M, int start_pos, bool is_decode, cudaStream_t stream);

    // Captures or runs ONE complete T=1 decode step on `stream` (100% static GPU buffers!).
    void enqueue_decode_step(const DecodeOptions& opts, int max_steps, cudaStream_t stream);

    std::shared_ptr<const Drama3Model> model_;
    CudaStream stream_;
    CudaStream aux_stream_;   // Parallel GPU DAG stream (DeltaNet a/b gates + Resident Shared Expert)
    CudaStream copy_stream_;  // Dedicated async H2D DMA stream overlapping Shared Expert under MoE offload
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    cudaEvent_t ev_topk_ready_ = nullptr;
    cudaEvent_t ev_h2d_done_ = nullptr;
    int dtype_ = DTYPE_BF16;
    int max_seq_len_ = 2048;
    int prefill_chunk_ = 64;
    int max_taken_steps_ = 2048;

    // Backbone caches
    std::vector<int> layer_cache_slot_;        // layer_idx -> index in dn_* or kv_*
    std::vector<DeviceBuffer> dn_conv_states_; // [30] x [conv_dim, 3] compute_dtype
    std::vector<DeviceBuffer> dn_ssm_states_;  // [30] x [32, 128, 128] fp32
    std::vector<DeviceBuffer> bb_k_caches_;    // [10] x [H_kv, cap, D] compute_dtype
    std::vector<DeviceBuffer> bb_v_caches_;    // [10] x [H_kv, cap, D] compute_dtype
    DeviceBuffer d_bb_pos_;                    // [1] int64
    DeviceBuffer d_bb_seqlen_;                 // [1] int64

    // Audio Tower caches (13 layers)
    std::vector<DeviceBuffer> tw_k_caches_;    // [13] x [n_local_heads, cap, D]
    std::vector<DeviceBuffer> tw_v_caches_;    // [13] x [n_local_heads, cap, D]
    DeviceBuffer d_tw_pos_;                    // [1] int64
    DeviceBuffer d_tw_seqlen_;                 // [1] int64

    // Static decode state (100% GPU-resident for Single CUDA Graph!)
    DeviceBuffer d_step_;        // [1] int32
    DeviceBuffer d_seed_;        // [1] int32
    DeviceBuffer d_hidden_;      // [1, H] compute_dtype
    DeviceBuffer d_prev_frame_;  // [1, 11] int64
    DeviceBuffer d_clean_frame_; // [1, 11] int64
    DeviceBuffer d_history_;     // [1, kMaxRasWindow] int64
    DeviceBuffer d_taken_;       // [max_taken_steps_, 11] int64
    DeviceBuffer d_done_mask_;   // [1] uint8
    PinnedBuffer h_done_pinned_; // [1] uint8 for low-latency async polling

    // Decode scratch scalars/vectors
    DeviceBuffer d_logits_main_; // [1, 4099] compute_dtype
    DeviceBuffer d_logits_cb_;   // [1, 4096] compute_dtype
    DeviceBuffer d_draw_cand_;   // [1] int64
    DeviceBuffer d_retry_cand_;  // [1] int64
    DeviceBuffer d_main_cand_;   // [1] int64
    DeviceBuffer d_main_tok_;    // [1] int64
    DeviceBuffer d_c0_;          // [1] int64
    DeviceBuffer d_cb_sampled_;  // [1] int64
    DeviceBuffer d_text_emb_;    // [max_chunk, H] compute_dtype
    DeviceBuffer d_x_buf_;       // [max_chunk, H] compute_dtype
    DeviceBuffer d_h_buf_;       // [max_chunk, H] compute_dtype
    DeviceBuffer d_block_out_;   // [max_chunk, H] compute_dtype
    DeviceBuffer d_carry_h_;     // [1, H] compute_dtype (prefill chunk-boundary carry)

    // Attention / DeltaNet / Tower / MoE reusable workspace
    LinearScratch lin_scratch_;
    LinearScratch sh_lin_scratch_; // Tiny M=1 scratch (<128 KiB) for concurrent Shared Expert on aux_stream_
    DeviceBuffer d_qkvz_;        // [max_chunk, 12288] compute_dtype (shared for qkvz, qkv, wqkv, w13!)
    DeviceBuffer d_z_sep_;       // [max_chunk, 4096] compute_dtype
    DeviceBuffer d_k_sep_;       // [max_chunk, 512] compute_dtype
    DeviceBuffer d_v_sep_;       // [max_chunk, 512] compute_dtype
    DeviceBuffer d_q_prepped_;   // [max_chunk, 4096] compute_dtype
    DeviceBuffer d_attn_raw_;    // [max_chunk, 4096] compute_dtype
    DeviceBuffer d_a_proj_;      // [max_chunk, 32] compute_dtype
    DeviceBuffer d_b_proj_;      // [max_chunk, 32] compute_dtype
    DeviceBuffer d_dn_g_;        // [max_chunk, 32] fp32
    DeviceBuffer d_dn_beta_;     // [max_chunk, 32] fp32
    DeviceBuffer d_qkv_act_;     // [max_chunk, 8192] compute_dtype
    DeviceBuffer d_dn_y_f32_;    // [max_chunk, 4096] fp32
    DeviceBuffer d_dn_ynorm_;    // [max_chunk, 4096] compute_dtype

    // MoE workspace
    DeviceBuffer d_router_logits_; // [max_chunk, E]
    DeviceBuffer d_topk_w_;        // [max_chunk * top_k]
    DeviceBuffer d_topk_ids_;      // [max_chunk * top_k] int64
    DeviceBuffer d_sh_gu_;         // [max_chunk, 2*I] (and Tower FFN mid [max_chunk, 6144])
    DeviceBuffer d_sh_mid_;        // [max_chunk, 6144]
    DeviceBuffer d_sh_out_;        // [max_chunk, H]
    DeviceBuffer d_sh_gate_;       // [max_chunk, 1]
    DeviceBuffer d_moe_x_aq_;      // [max_chunk, H] int8
    DeviceBuffer d_moe_x_sc_;      // [max_chunk, H/128] fp32
    DeviceBuffer d_moe_x_sum_;     // [max_chunk, H/128] int32
    DeviceBuffer d_moe_gu_out_;    // [max_chunk * top_k, 2*I]
    DeviceBuffer d_moe_mid_aq_;    // [max_chunk * top_k, I] int8
    DeviceBuffer d_moe_mid_sc_;    // [max_chunk * top_k, I/128] fp32
    DeviceBuffer d_moe_mid_sum_;   // [max_chunk * top_k, I/128] int32
    DeviceBuffer d_moe_dn_out_;    // [max_chunk * top_k, H]
    DeviceBuffer d_sort_tok_;      // [max_chunk * top_k] int32
    DeviceBuffer d_sort_pair_;     // [max_chunk * top_k] int32
    DeviceBuffer d_sort_eid_;      // [max_chunk * top_k] int64
    DeviceBuffer d_tile_eid_;      // [E + max_chunk * top_k] int32
    DeviceBuffer d_tile_start_;    // [E + max_chunk * top_k] int32
    DeviceBuffer d_tile_len_;      // [E + max_chunk * top_k] int32
    DeviceBuffer d_num_tiles_;     // [1] int32

    // Tower scratch
    DeviceBuffer d_tw_unseen_;     // [max_chunk, H]
    DeviceBuffer d_tw_h_cur_;      // [max_chunk, H]
    DeviceBuffer d_tw_h_nxt_;      // [max_chunk, H]
    DeviceBuffer d_tw_eh_cat_;     // [max_chunk, 2*H]
    DeviceBuffer d_tw_frames_tmp_; // [max_chunk, 11] int64 (prefill chunk frames)
    DeviceBuffer d_tw_prev_tmp_;   // [max_chunk, 11] int64
    DeviceBuffer d_tw_codes_all_;  // [num_codebooks * max_chunk] int64 (single-stream safe!)
    DeviceBuffer d_tw_mtok_tmp_;   // [max_chunk] int64

    // Single CUDA Graph (resident) & Split-CUDA-Graph (offloaded MoE) handles
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    struct SplitOffloadGraph {
        bool eager_prefix = false; // true when Audio Tower has offloaded layers; backbone stays 100% graphed!
        std::vector<int> offloaded_layers;
        std::vector<cudaGraph_t> pre_graphs;
        std::vector<cudaGraphExec_t> pre_execs;
        std::vector<cudaGraph_t> shared_graphs;
        std::vector<cudaGraphExec_t> shared_execs;
        cudaGraph_t tail_graph = nullptr;
        cudaGraphExec_t tail_exec = nullptr;
    } split_graph_;
    GraphSignature graph_sig_;

    // M4: Dynamic per-layer GPU LRU cache for offloaded MoE layers + bounded pinned staging
    struct LayerMoeLruCache {
        bool active = false;
        int num_slots = 0;
        int num_experts = 0;
        uint64_t clock = 0;
        std::vector<int> exp_to_slot;
        std::vector<int> slot_to_exp;
        std::vector<uint64_t> slot_tick;
        std::vector<uint8_t> pinned_slot;

        DeviceBuffer gu_streams;
        DeviceBuffer gu_sru;
        DeviceBuffer gu_so;
        DeviceBuffer dn_streams;
        DeviceBuffer dn_sru;
        DeviceBuffer dn_so;
        DeviceBuffer dn_si;
    };
    std::vector<LayerMoeLruCache> moe_lru_;
    PinnedBuffer h_topk_pinned_;
    PinnedBuffer h_slot_ids_pinned_;
    DeviceBuffer d_slot_ids_;
    PinnedBuffer h_moe_stage_;
    std::vector<uint8_t> h_moe_stage_fallback_; // fallback if pinned_cap == 0

    // Pre-allocated host scratch for zero-allocation LRU + Expert-Wave Prefill
    std::vector<uint8_t> lru_seen_;
    std::vector<int> lru_needed_;
    std::vector<int> lru_miss_list_;
    std::vector<int> wave_head_;
    std::vector<int> wave_next_;
    std::vector<int> wave_counts_;
    std::vector<int> wave_hits_;
    std::vector<int> wave_miss_list_;
    PinnedBuffer h_wave_meta_; // packed pinned metadata for Expert-Wave Prefill (~20 KiB)

    uint64_t lru_hits_ = 0;
    uint64_t lru_misses_ = 0;
    uint64_t lru_bytes_h2d_ = 0;
    std::unique_ptr<VramBudgetWatcher> budget_watcher_;

    // Host-RAM LRU cache for bit-exact reference system-prefix snapshots (zero GPU VRAM!)
    static constexpr size_t kPrefixCacheMaxEntries = 4;
    std::vector<PrefixSnapshot> prefix_cache_;
    uint64_t prefix_cache_clock_ = 0;
    size_t prefix_cache_bytes_ = 0;
    size_t prefix_cache_max_bytes_ = 0;
    std::atomic<size_t> prefix_cache_bytes_atomic_{0};
    std::atomic<size_t> prefix_cache_entries_atomic_{0};
};

} // namespace say_a::fitq2
