// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace say_a::fitq2 {

struct TowerConfig {
    int dim = 2048;
    int n_head = 16;
    int n_local_heads = 2;
    int head_dim = 256;
    int intermediate_size = 6144;
    int n_layer = 4;
    int shared_enrichment_layers = 4;
    int num_codebooks = 10;
    int vocab_size = 4096;
    float norm_eps = 1e-6f;
    float rope_base = 10000000.0f;
    float rotary_percent = 0.25f;
    bool rotary_interleaved = true;
    bool attention_output_gate = true;
    int vq_backbone_codebooks = 1;

    int rot_dim() const noexcept { return static_cast<int>(head_dim * rotary_percent); }
    int total_layers() const noexcept { return shared_enrichment_layers + (num_codebooks - 1); }
    int q_dim() const noexcept { return n_head * head_dim; }
    int kv_dim() const noexcept { return n_local_heads * head_dim; }
};

struct TextConfig {
    int hidden_size = 2048;
    int vocab_size = 252288;
    int num_hidden_layers = 40;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;
    bool rotary_interleaved = false;
    bool attn_output_gate = true;
    bool use_qk_norm = true;
    int linear_conv_kernel_dim = 4;
    int linear_key_head_dim = 128;
    int linear_num_key_heads = 16;
    int linear_value_head_dim = 128;
    int linear_num_value_heads = 32;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    std::vector<std::string> layer_types; // "linear_attention" | "full_attention"

    int rot_dim() const noexcept { return static_cast<int>(head_dim * partial_rotary_factor); }
    int linear_key_dim() const noexcept { return linear_num_key_heads * linear_key_head_dim; }
    int linear_val_dim() const noexcept { return linear_num_value_heads * linear_value_head_dim; }
    int linear_conv_dim() const noexcept { return 2 * linear_key_dim() + linear_val_dim(); }
    int conv_dim() const noexcept { return linear_conv_dim(); }
    int val_dim() const noexcept { return linear_val_dim(); }
    int q_dim() const noexcept { return num_attention_heads * head_dim; }
    int kv_dim() const noexcept { return num_key_value_heads * head_dim; }
};

struct Drama3Config {
    TextConfig text;
    TowerConfig tower;
    int32_t eos_token_id = 248046;
    int32_t pad_token_id = 248044;
    int32_t semantic_start_token_id = 248099;
    int32_t semantic_end_token_id = 252194;
    std::string speech_template_version = "reference-bracket-v1";

    static Drama3Config load_from_file(const std::filesystem::path& config_json_path);
};

} // namespace say_a::fitq2
