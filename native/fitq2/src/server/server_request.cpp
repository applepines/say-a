// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace say_a::fitq2::server_internal {

std::string json_get_str(yyjson_val* obj, const char* key) {
    yyjson_val* v = obj ? yyjson_obj_get(obj, key) : nullptr;
    return (v && yyjson_is_str(v)) ? std::string(yyjson_get_str(v), yyjson_get_len(v)) : std::string();
}

double json_get_num(yyjson_val* obj, const char* key, double def) {
    yyjson_val* v = obj ? yyjson_obj_get(obj, key) : nullptr;
    if (!v || yyjson_is_null(v)) return def;
    if (!yyjson_is_num(v)) {
        throw std::invalid_argument(std::string("field '") + key + "' must be numeric");
    }
    const double d = yyjson_get_num(v);
    if (!std::isfinite(d)) {
        throw std::invalid_argument(std::string("field '") + key + "' must be finite");
    }
    return d;
}

int64_t parse_seed_json(yyjson_val* obj, const char* key, int64_t def) {
    yyjson_val* v = obj ? yyjson_obj_get(obj, key) : nullptr;
    if (!v || yyjson_is_null(v)) return def;
    if (yyjson_is_sint(v)) {
        const int64_t sv = yyjson_get_sint(v);
        if (sv < server_limits::kSeedMin || sv > server_limits::kSeedMax) {
            throw std::invalid_argument("seed must be an integer in [-1, 2147483647]");
        }
        return sv;
    }
    if (yyjson_is_uint(v)) {
        const uint64_t uv = yyjson_get_uint(v);
        if (uv > static_cast<uint64_t>(server_limits::kSeedMax)) {
            throw std::invalid_argument("seed must be an integer in [-1, 2147483647]");
        }
        return static_cast<int64_t>(uv);
    }
    if (yyjson_is_real(v)) {
        const double dv = yyjson_get_real(v);
        if (!std::isfinite(dv) || std::floor(dv) != dv ||
            dv < static_cast<double>(server_limits::kSeedMin) ||
            dv > static_cast<double>(server_limits::kSeedMax)) {
            throw std::invalid_argument("seed must be an integer in [-1, 2147483647]");
        }
        return static_cast<int64_t>(dv);
    }
    throw std::invalid_argument("seed must be an integer in [-1, 2147483647]");
}

std::vector<RefInputSpec> parse_ref_inputs(yyjson_val* root) {
    auto validate_ref_item = [](const RefInputSpec& r, const std::string& label) {
        const int src_count = (!r.preset.empty() ? 1 : 0) +
                              (!r.pcm16_b64.empty() ? 1 : 0) +
                              (!r.wav_b64.empty() ? 1 : 0);
        if (src_count == 0) {
            throw std::invalid_argument(label + " requires preset, wav_b64, pcm16_b64, or audio");
        }
        if (src_count > 1) {
            throw std::invalid_argument(
                label + " must specify only one audio source (preset, wav_b64/audio, or pcm16_b64)");
        }
        if (r.text.size() > server_limits::kMaxRefTextBytes) {
            throw std::invalid_argument(
                label + ".text exceeds maximum length (" +
                std::to_string(server_limits::kMaxRefTextBytes) + " UTF-8 bytes)");
        }
        if (!std::isfinite(r.start_sec) || !std::isfinite(r.end_sec) ||
            r.start_sec < 0.0 || r.end_sec < 0.0 ||
            (r.end_sec > 0.0 && r.end_sec <= r.start_sec)) {
            throw std::invalid_argument(label + " has invalid trim range");
        }
    };

    std::vector<RefInputSpec> out;
    yyjson_val* arr = yyjson_obj_get(root, "references");
    if (arr != nullptr && !yyjson_is_null(arr)) {
        if (!yyjson_is_arr(arr)) {
            throw std::invalid_argument("'references' must be an array");
        }
        if (yyjson_arr_size(arr) > server_limits::kMaxTotalRefs) {
            throw std::invalid_argument(
                "at most " + std::to_string(server_limits::kMaxTotalRefs) +
                " total reference entries are supported (max " +
                std::to_string(server_limits::kMaxRefs) + " per speaker)");
        }
        size_t idx = 0, max_n = 0;
        yyjson_val* item = nullptr;
        yyjson_arr_foreach(arr, idx, max_n, item) {
            if (!yyjson_is_obj(item)) {
                throw std::invalid_argument("references[" + std::to_string(idx) + "] must be an object");
            }
            RefInputSpec r;
            r.preset = json_get_str(item, "preset");
            r.pcm16_b64 = json_get_str(item, "pcm16_b64");
            r.wav_b64 = json_get_str(item, "wav_b64");
            if (r.wav_b64.empty()) r.wav_b64 = json_get_str(item, "audio_base64");
            if (r.wav_b64.empty()) r.wav_b64 = json_get_str(item, "audio");
            r.text = json_get_str(item, "text");
            if (r.text.empty()) r.text = json_get_str(item, "transcript");
            yyjson_val* npt_v = yyjson_obj_get(item, "no_preset_transcript");
            if (npt_v && yyjson_is_bool(npt_v)) {
                r.no_preset_transcript = yyjson_get_bool(npt_v);
            }
            r.start_sec = json_get_num(item, "start_sec", json_get_num(item, "trim_start", 0.0));
            r.end_sec = json_get_num(item, "end_sec", json_get_num(item, "trim_end", 0.0));
            yyjson_val* spk_v = yyjson_obj_get(item, "speaker_id");
            if (!spk_v || yyjson_is_null(spk_v)) spk_v = yyjson_obj_get(item, "slot");
            if (spk_v && !yyjson_is_null(spk_v)) {
                if (!yyjson_is_num(spk_v)) {
                    throw std::invalid_argument("references[" + std::to_string(idx) + "].speaker_id must be an integer");
                }
                const double dv = yyjson_get_num(spk_v);
                if (!std::isfinite(dv) || std::floor(dv) != dv || dv < -1.0 || dv > static_cast<double>(kMaxSpeakerId)) {
                    throw std::invalid_argument(
                        "references[" + std::to_string(idx) + "].speaker_id must be in [-1, " +
                        std::to_string(kMaxSpeakerId) + "]");
                }
                r.speaker_id = static_cast<int>(dv);
            }
            validate_ref_item(r, "references[" + std::to_string(idx) + "]");
            out.push_back(std::move(r));
        }
    }
    if (out.empty()) {
        RefInputSpec r;
        r.preset = json_get_str(root, "ref_preset");
        r.pcm16_b64 = json_get_str(root, "ref_pcm16_b64");
        r.wav_b64 = json_get_str(root, "ref_wav_b64");
        r.text = json_get_str(root, "ref_text");
        r.start_sec = json_get_num(root, "ref_start_sec", 0.0);
        r.end_sec = json_get_num(root, "ref_end_sec", 0.0);
        if (!r.preset.empty() || !r.pcm16_b64.empty() || !r.wav_b64.empty()) {
            validate_ref_item(r, "ref_*");
            out.push_back(std::move(r));
        }
    }
    return out;
}

SamplingOptions parse_sampling_options(yyjson_val* obj, const SamplingOptions& defaults) {
    SamplingOptions s = defaults;
    s.temperature = static_cast<float>(std::clamp(
        json_get_num(obj, "temperature", static_cast<double>(defaults.temperature)),
        static_cast<double>(server_limits::kMinTemperature),
        static_cast<double>(server_limits::kMaxTemperature)));
    s.top_k = static_cast<int>(std::clamp(
        json_get_num(obj, "top_k", static_cast<double>(defaults.top_k)),
        static_cast<double>(server_limits::kMinTopK),
        static_cast<double>(server_limits::kMaxTopK)));
    s.top_p = static_cast<float>(std::clamp(
        json_get_num(obj, "top_p", static_cast<double>(defaults.top_p)),
        static_cast<double>(server_limits::kMinTopP),
        static_cast<double>(server_limits::kMaxTopP)));
    s.seed_raw = parse_seed_json(obj, "seed", defaults.seed_raw);
    const double raw_mf = json_get_num(obj, "max_frames", static_cast<double>(defaults.max_frames));
    if (raw_mf < 0.0) {
        throw std::invalid_argument("field 'max_frames' must be >= 0 (0 = auto)");
    }
    if (raw_mf == 0.0) {
        s.max_frames = 0; // Auto per-turn frame limit
    } else {
        s.max_frames = static_cast<int>(std::clamp(
            raw_mf,
            static_cast<double>(server_limits::kMinMaxFrames),
            static_cast<double>(server_limits::kMaxMaxFrames)));
    }
    return s;
}

SynthesisSpec parse_synthesis_spec(const HttpRequest& req, bool allow_openai_fields) {
    yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
    if (!doc) throw std::invalid_argument("invalid JSON");
    struct DocGuard {
        yyjson_doc* d;
        ~DocGuard() { yyjson_doc_free(d); }
    } dg{doc};

    yyjson_val* root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::invalid_argument("request body must be a JSON object");
    }

    SynthesisSpec spec;
    spec.req_model = json_get_str(root, "model");
    if (spec.req_model.empty()) {
        auto mit = req.headers.find("model");
        if (mit != req.headers.end()) spec.req_model = mit->second;
    }

    spec.text = json_get_str(root, "text");
    if (spec.text.empty() && allow_openai_fields) {
        spec.text = json_get_str(root, "input");
    }
    if (spec.text.empty() || spec.text.size() > server_limits::kMaxTextBytes) {
        throw std::invalid_argument(
            "text must be 1.." + std::to_string(server_limits::kMaxTextBytes) + " bytes");
    }

    spec.format = to_lower_ascii(json_get_str(root, "format"));
    if (spec.format.empty() && allow_openai_fields) {
        spec.format = to_lower_ascii(json_get_str(root, "response_format"));
    }
    if (spec.format.empty()) spec.format = "wav";
    if (spec.format != "wav" && spec.format != "pcm") {
        throw std::invalid_argument("native server supports format 'wav' or 'pcm'");
    }

    spec.refs = parse_ref_inputs(root);
    if (spec.refs.empty() && allow_openai_fields) {
        const std::string voice = json_get_str(root, "voice");
        if (!voice.empty() && to_lower_ascii(voice) != "alloy" && to_lower_ascii(voice) != "default") {
            RefInputSpec rv;
            rv.preset = voice;
            spec.refs.push_back(std::move(rv));
        }
    }
    spec.sampling = parse_sampling_options(root);
    return spec;
}

BatchSpec parse_batch_spec(const HttpRequest& req) {
    yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
    if (!doc) throw std::invalid_argument("invalid JSON");
    struct DocGuard {
        yyjson_doc* d;
        ~DocGuard() { yyjson_doc_free(d); }
    } dg{doc};

    yyjson_val* root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::invalid_argument("request body must be a JSON object");
    }

    BatchSpec spec;
    spec.req_model = json_get_str(root, "model");
    if (spec.req_model.empty()) {
        auto mit = req.headers.find("model");
        if (mit != req.headers.end()) spec.req_model = mit->second;
    }

    spec.format = to_lower_ascii(json_get_str(root, "format"));
    if (spec.format.empty()) spec.format = to_lower_ascii(json_get_str(root, "response_format"));
    if (spec.format.empty()) spec.format = "wav";
    if (spec.format != "wav" && spec.format != "pcm") {
        throw std::invalid_argument("native /v1/tts/batch supports format 'wav' or 'pcm'");
    }

    SamplingOptions batch_defaults = parse_sampling_options(root);
    spec.shared_refs = parse_ref_inputs(root);

    yyjson_val* arr = yyjson_obj_get(root, "items");
    if (!arr || !yyjson_is_arr(arr)) {
        throw std::invalid_argument(
            "missing 'items' array (1.." + std::to_string(server_limits::kMaxBatchItems) + " entries)");
    }
    const size_t n_items = yyjson_arr_size(arr);
    if (n_items == 0 || n_items > server_limits::kMaxBatchItems) {
        throw std::invalid_argument(
            "'items' length must be between 1 and " + std::to_string(server_limits::kMaxBatchItems));
    }

    spec.items.reserve(n_items);
    size_t idx_i = 0, max_i = 0;
    yyjson_val* elem = nullptr;
    yyjson_arr_foreach(arr, idx_i, max_i, elem) {
        BatchItemSpec bi{};
        if (yyjson_is_str(elem)) {
            bi.text = std::string(yyjson_get_str(elem), yyjson_get_len(elem));
            bi.sampling = batch_defaults;
        } else if (yyjson_is_obj(elem)) {
            bi.text = json_get_str(elem, "text");
            if (bi.text.empty()) bi.text = json_get_str(elem, "input");
            bi.sampling = parse_sampling_options(elem, batch_defaults);
            if (yyjson_obj_get(elem, "references") != nullptr ||
                yyjson_obj_get(elem, "ref_preset") != nullptr ||
                yyjson_obj_get(elem, "ref_wav_b64") != nullptr ||
                yyjson_obj_get(elem, "ref_pcm16_b64") != nullptr) {
                bi.has_custom_refs = true;
                bi.refs = parse_ref_inputs(elem);
            }
        } else {
            throw std::invalid_argument("item " + std::to_string(idx_i) + " must be a string or object");
        }
        if (bi.text.empty() || bi.text.size() > server_limits::kMaxTextBytes) {
            throw std::invalid_argument(
                "item " + std::to_string(idx_i) + " text must be 1.." +
                std::to_string(server_limits::kMaxTextBytes) + " bytes");
        }
        spec.items.push_back(std::move(bi));
    }
    return spec;
}

} // namespace say_a::fitq2::server_internal
