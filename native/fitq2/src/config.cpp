// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/config.h"
#include "say_a/safetensors.h"
#include "yyjson.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace say_a::fitq2 {
namespace {

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

int get_int_or(yyjson_val* obj, const char* key, int fallback) {
    yyjson_val* v = yyjson_obj_get(obj, key);
    if (!v || yyjson_is_null(v)) return fallback;
    if (yyjson_is_sint(v)) {
        const int64_t s = yyjson_get_sint(v);
        if (s < std::numeric_limits<int>::min() || s > std::numeric_limits<int>::max()) {
            throw std::runtime_error(std::string("config.json: integer out of range for ") + key);
        }
        return static_cast<int>(s);
    }
    if (yyjson_is_uint(v)) {
        const uint64_t u = yyjson_get_uint(v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(std::string("config.json: unsigned integer out of range for ") + key);
        }
        return static_cast<int>(u);
    }
    throw std::runtime_error(std::string("config.json: expected integer for ") + key);
}

float get_float_or(yyjson_val* obj, const char* key, float fallback) {
    yyjson_val* v = yyjson_obj_get(obj, key);
    if (!v || yyjson_is_null(v)) return fallback;
    if (yyjson_is_num(v)) return static_cast<float>(yyjson_get_num(v));
    throw std::runtime_error(std::string("config.json: expected number for ") + key);
}

bool get_bool_or(yyjson_val* obj, const char* key, bool fallback) {
    yyjson_val* v = yyjson_obj_get(obj, key);
    if (!v || yyjson_is_null(v)) return fallback;
    if (yyjson_is_bool(v)) return yyjson_get_bool(v);
    throw std::runtime_error(std::string("config.json: expected bool for ") + key);
}

std::string get_str_or(yyjson_val* obj, const char* key, const char* fallback) {
    yyjson_val* v = yyjson_obj_get(obj, key);
    if (!v || yyjson_is_null(v)) return fallback;
    if (yyjson_is_str(v)) return std::string(yyjson_get_str(v), yyjson_get_len(v));
    throw std::runtime_error(std::string("config.json: expected string for ") + key);
}

} // namespace

Drama3Config Drama3Config::load_from_file(const std::filesystem::path& config_json_path) {
    const std::filesystem::path norm = normalize_win32_long_path(config_json_path);
    std::ifstream ifs(norm, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open config.json: " + path_to_utf8(config_json_path));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || sz > 16 * 1024 * 1024) {
        throw std::runtime_error("Invalid config.json size: " + path_to_utf8(config_json_path));
    }
    std::string raw(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(raw.data(), sz)) {
        throw std::runtime_error("Failed reading config.json");
    }

    JsonDoc doc{yyjson_read(raw.data(), raw.size(), 0), &yyjson_doc_free};
    if (!doc) throw std::runtime_error("Invalid JSON in config.json");
    yyjson_val* root = yyjson_doc_get_root(doc.get());
    if (!yyjson_is_obj(root)) throw std::runtime_error("config.json root must be an object");

    yyjson_val* tc = yyjson_obj_get(root, "text_config");
    yyjson_val* ac = yyjson_obj_get(root, "audio_decoder_config");
    if (!yyjson_is_obj(tc) || !yyjson_is_obj(ac)) {
        throw std::runtime_error("config.json missing text_config or audio_decoder_config");
    }

    Drama3Config cfg;
    cfg.eos_token_id = get_int_or(root, "eos_token_id", 248046);
    cfg.pad_token_id = get_int_or(root, "pad_token_id", 248044);
    cfg.semantic_start_token_id = get_int_or(root, "semantic_start_token_id", 248099);
    cfg.semantic_end_token_id = get_int_or(root, "semantic_end_token_id", 252194);
    cfg.speech_template_version = get_str_or(root, "speech_template_version", "reference-bracket-v1");

    yyjson_val* rp = yyjson_obj_get(tc, "rope_parameters");
    cfg.text.hidden_size = get_int_or(tc, "hidden_size", 2048);
    cfg.text.vocab_size = get_int_or(tc, "vocab_size", 252288);
    cfg.text.num_hidden_layers = get_int_or(tc, "num_hidden_layers", 40);
    cfg.text.num_attention_heads = get_int_or(tc, "num_attention_heads", 16);
    cfg.text.num_key_value_heads = get_int_or(tc, "num_key_value_heads", 2);
    cfg.text.head_dim = get_int_or(tc, "head_dim", 256);
    cfg.text.rms_norm_eps = get_float_or(tc, "rms_norm_eps", 1e-6f);
    cfg.text.rope_theta = yyjson_is_obj(rp)
        ? get_float_or(rp, "rope_theta", get_float_or(tc, "rope_theta", 10000000.0f))
        : get_float_or(tc, "rope_theta", 10000000.0f);
    cfg.text.partial_rotary_factor = yyjson_is_obj(rp)
        ? get_float_or(rp, "partial_rotary_factor", 0.25f)
        : get_float_or(tc, "partial_rotary_factor", 0.25f);
    cfg.text.rotary_interleaved = get_bool_or(tc, "rotary_interleaved", false);
    cfg.text.attn_output_gate = get_bool_or(tc, "attn_output_gate", true);
    cfg.text.use_qk_norm = get_bool_or(tc, "use_qk_norm", true);
    cfg.text.linear_conv_kernel_dim = get_int_or(tc, "linear_conv_kernel_dim", 4);
    cfg.text.linear_key_head_dim = get_int_or(tc, "linear_key_head_dim", 128);
    cfg.text.linear_num_key_heads = get_int_or(tc, "linear_num_key_heads", 16);
    cfg.text.linear_value_head_dim = get_int_or(tc, "linear_value_head_dim", 128);
    cfg.text.linear_num_value_heads = get_int_or(tc, "linear_num_value_heads", 32);
    cfg.text.num_experts = get_int_or(tc, "num_experts", 256);
    cfg.text.num_experts_per_tok = get_int_or(tc, "num_experts_per_tok", 8);
    cfg.text.moe_intermediate_size = get_int_or(tc, "moe_intermediate_size", 512);
    cfg.text.shared_expert_intermediate_size = get_int_or(tc, "shared_expert_intermediate_size", 512);

    // P0-B: Validate num_hidden_layers BEFORE constructing fallback layer_types!
    if (cfg.text.num_hidden_layers <= 0 || cfg.text.num_hidden_layers > 256) {
        throw std::runtime_error("config.json validation failed: text.num_hidden_layers out of range [1, 256]");
    }

    yyjson_val* lt = yyjson_obj_get(tc, "layer_types");
    if (yyjson_is_arr(lt)) {
        cfg.text.layer_types.reserve(yyjson_arr_size(lt));
        yyjson_arr_iter it = yyjson_arr_iter_with(lt);
        while (yyjson_arr_iter_has_next(&it)) {
            yyjson_val* v = yyjson_arr_iter_next(&it);
            if (!yyjson_is_str(v)) throw std::runtime_error("config.json: layer_types must be strings");
            cfg.text.layer_types.emplace_back(yyjson_get_str(v), yyjson_get_len(v));
        }
    } else {
        cfg.text.layer_types.clear();
        for (int i = 0; i < cfg.text.num_hidden_layers; ++i) {
            cfg.text.layer_types.emplace_back(((i + 1) % 4 == 0) ? "full_attention" : "linear_attention");
        }
    }
    if (static_cast<int>(cfg.text.layer_types.size()) != cfg.text.num_hidden_layers) {
        throw std::runtime_error("config.json: layer_types length != num_hidden_layers");
    }

    cfg.tower.dim = get_int_or(ac, "dim", 2048);
    cfg.tower.n_head = get_int_or(ac, "n_head", 16);
    cfg.tower.n_local_heads = get_int_or(ac, "n_local_heads", 2);
    cfg.tower.head_dim = get_int_or(ac, "head_dim", 256);
    cfg.tower.intermediate_size = get_int_or(ac, "intermediate_size", 6144);
    cfg.tower.n_layer = get_int_or(ac, "n_layer", 4);
    cfg.tower.shared_enrichment_layers = get_int_or(ac, "shared_enrichment_layers", 4);
    cfg.tower.num_codebooks = get_int_or(ac, "num_codebooks", 10);
    cfg.tower.vocab_size = get_int_or(ac, "vocab_size", 4096);
    cfg.tower.norm_eps = get_float_or(ac, "norm_eps", 1e-6f);
    cfg.tower.rope_base = get_float_or(ac, "rope_base", 10000000.0f);
    cfg.tower.rotary_percent = get_float_or(ac, "rotary_percent", 0.25f);
    cfg.tower.rotary_interleaved = get_bool_or(ac, "rotary_interleaved", true);
    cfg.tower.attention_output_gate = get_bool_or(ac, "attention_output_gate", true);
    cfg.tower.vq_backbone_codebooks = get_int_or(ac, "vq_backbone_codebooks", 1);

    // P0-05: Centralized configuration validation matching implemented CUDA kernel contracts
    auto require = [](bool cond, const char* msg) {
        if (!cond) throw std::runtime_error(std::string("config.json validation failed: ") + msg);
    };
    require(cfg.text.hidden_size > 0 && (cfg.text.hidden_size % 128) == 0 && cfg.text.hidden_size <= 8192,
            "text.hidden_size must be positive multiple of 128 (<= 8192)");
    require(cfg.text.vocab_size > 0, "text.vocab_size must be positive");
    require(cfg.text.num_hidden_layers > 0 && cfg.text.num_hidden_layers <= 256,
            "text.num_hidden_layers out of range");
    require(cfg.text.num_attention_heads > 0 && cfg.text.num_attention_heads <= 256 &&
            cfg.text.num_key_value_heads > 0 && cfg.text.num_key_value_heads <= cfg.text.num_attention_heads &&
            (cfg.text.num_attention_heads % cfg.text.num_key_value_heads) == 0,
            "text attention head counts invalid");
    require(cfg.text.head_dim > 0 && (cfg.text.head_dim % 2) == 0 && cfg.text.head_dim <= 512,
            "text.head_dim must be even and in [2, 512]");
    require(static_cast<int64_t>(cfg.text.num_attention_heads) * cfg.text.head_dim <= 65536,
            "text q_dim exceeds supported ceiling (65536)");
    require(cfg.text.linear_conv_kernel_dim == 4, "text.linear_conv_kernel_dim must be 4");
    require(cfg.text.linear_key_head_dim == 128 && cfg.text.linear_value_head_dim == 128,
            "text.linear_key/value_head_dim must be 128");
    require(cfg.text.linear_num_key_heads > 0 && cfg.text.linear_num_key_heads <= 128 &&
            cfg.text.linear_num_value_heads > 0 && cfg.text.linear_num_value_heads <= 256 &&
            (cfg.text.linear_num_value_heads % cfg.text.linear_num_key_heads) == 0,
            "text linear attention head counts invalid");
    require(cfg.text.num_experts >= 1 && cfg.text.num_experts <= 512,
            "text.num_experts must be in [1, 512]");
    require(cfg.text.num_experts_per_tok >= 1 && cfg.text.num_experts_per_tok <= cfg.text.num_experts &&
            cfg.text.num_experts_per_tok <= 64,
            "text.num_experts_per_tok out of range");
    require(cfg.text.moe_intermediate_size > 0 && (cfg.text.moe_intermediate_size % 128) == 0 &&
            cfg.text.moe_intermediate_size <= 32768,
            "text.moe_intermediate_size must be positive multiple of 128 (<= 32768)");
    require(cfg.text.shared_expert_intermediate_size == cfg.text.moe_intermediate_size,
            "text.shared_expert_intermediate_size must match moe_intermediate_size");
    for (const auto& t : cfg.text.layer_types) {
        require(t == "linear_attention" || t == "full_attention", "unknown layer_types entry");
    }

    require(cfg.tower.dim == cfg.text.hidden_size, "tower.dim must equal text.hidden_size");
    require(cfg.tower.n_head > 0 && cfg.tower.n_head <= 256 &&
            cfg.tower.n_local_heads > 0 && cfg.tower.n_local_heads <= cfg.tower.n_head &&
            (cfg.tower.n_head % cfg.tower.n_local_heads) == 0,
            "tower attention head counts invalid");
    require(cfg.tower.head_dim > 0 && (cfg.tower.head_dim % 2) == 0 && cfg.tower.head_dim <= 512,
            "tower.head_dim must be even and in [2, 512]");
    require(static_cast<int64_t>(cfg.tower.n_head) * cfg.tower.head_dim <= 65536,
            "tower q_dim exceeds supported ceiling (65536)");
    require(cfg.tower.intermediate_size > 0 && (cfg.tower.intermediate_size % 128) == 0 &&
            cfg.tower.intermediate_size <= 32768,
            "tower.intermediate_size must be positive multiple of 128 (<= 32768)");
    require(cfg.tower.shared_enrichment_layers >= 0 && cfg.tower.shared_enrichment_layers <= 64,
            "tower.shared_enrichment_layers out of range");
    require(cfg.tower.num_codebooks >= 2 && cfg.tower.num_codebooks <= 32,
            "tower.num_codebooks must be in [2, 32]");
    // 1 (EOS) + vocab_size + 2 (line_head) <= 8192 GPU sampler ceiling!
    require(cfg.tower.vocab_size > 0 && cfg.tower.vocab_size <= 8189,
            "tower.vocab_size must be in [1, 8189]");
    require(cfg.tower.vq_backbone_codebooks >= 0 && cfg.tower.vq_backbone_codebooks < cfg.tower.num_codebooks,
            "tower.vq_backbone_codebooks out of range");
    require(cfg.semantic_start_token_id >= 0 && cfg.semantic_end_token_id >= cfg.semantic_start_token_id &&
            static_cast<int64_t>(cfg.semantic_end_token_id) - static_cast<int64_t>(cfg.semantic_start_token_id) + 1 ==
                static_cast<int64_t>(cfg.tower.vocab_size),
            "semantic token range must match tower.vocab_size");
    require(cfg.eos_token_id >= 0 && cfg.eos_token_id < cfg.text.vocab_size, "eos_token_id out of range");
    require(cfg.semantic_end_token_id < cfg.text.vocab_size, "semantic_end_token_id out of range");
    require(std::isfinite(cfg.text.rms_norm_eps) && cfg.text.rms_norm_eps > 0.0f &&
            std::isfinite(cfg.tower.norm_eps) && cfg.tower.norm_eps > 0.0f,
            "norm_eps must be positive finite");

    return cfg;
}

} // namespace say_a::fitq2
