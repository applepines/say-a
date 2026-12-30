// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace say_a::fitq2::server_internal {

int32_t resolve_seed(int64_t seed_raw) {
    if (seed_raw < 0) {
        std::random_device rd;
        return static_cast<int32_t>(rd() & 0x7FFFFFFFu);
    }
    return static_cast<int32_t>(seed_raw & 0x7FFFFFFFu);
}

int compute_turn_max_frames(std::string_view turn_text, int request_max_frames, bool multi_turn) {
    const int cap = (request_max_frames > 0) ? request_max_frames : server_limits::kMaxMaxFrames;
    if (!multi_turn && request_max_frames > 0) {
        return request_max_frames;
    }
    size_t content_bytes = 0;
    const size_t n = turn_text.size();
    for (size_t i = 0; i < n; ) {
        if (turn_text[i] == '[') {
            const size_t cl = turn_text.find(']', i + 1);
            if (cl != std::string_view::npos &&
                turn_text.substr(i + 1, cl - (i + 1)).find('\n') == std::string_view::npos) {
                i = cl + 1;
                continue;
            }
        }
        if (turn_text[i] == '<' && i + 1 < n && turn_text[i + 1] == '|') {
            const size_t cl = turn_text.find("|>", i + 2);
            if (cl != std::string_view::npos) {
                i = cl + 2;
                continue;
            }
        }
        if (static_cast<unsigned char>(turn_text[i]) > ' ') ++content_bytes;
        ++i;
    }
    const int est = static_cast<int>(content_bytes * 4u + 220u);
    const int lo = std::min(256, cap);
    return std::clamp(est, lo, cap);
}

void apply_edge_fade_pcm16(std::vector<int16_t>& pcm, bool fade_in, bool fade_out, int fade_samples) {
    if (pcm.empty() || fade_samples <= 1) return;
    const size_t n = pcm.size();
    const size_t fl = std::min<size_t>(n / 2u, static_cast<size_t>(fade_samples));
    if (fl == 0) return;
    if (fade_in) {
        for (size_t i = 0; i < fl; ++i) {
            const float g = static_cast<float>(i) / static_cast<float>(fl);
            pcm[i] = static_cast<int16_t>(std::lrintf(static_cast<float>(pcm[i]) * g));
        }
    }
    if (fade_out) {
        for (size_t i = 0; i < fl; ++i) {
            const float g = static_cast<float>(i) / static_cast<float>(fl);
            const size_t idx = n - 1u - i;
            pcm[idx] = static_cast<int16_t>(std::lrintf(static_cast<float>(pcm[idx]) * g));
        }
    }
}

DecodeOptions make_decode_options(
    const ServerRuntime* rt,
    int prompt_rows,
    const SamplingOptions& s,
    int32_t seed
) {
    const int avail_ctx = rt->model->plan.max_seq_len - prompt_rows - 8;
    if (avail_ctx < server_limits::kMinMaxFrames) {
        throw std::invalid_argument(
            "prompt exceeds KV context window (" + std::to_string(prompt_rows) + "/" +
            std::to_string(rt->model->plan.max_seq_len) + " rows); shorten reference audio or script");
    }
    const int desired = (s.max_frames > 0) ? s.max_frames : server_limits::kMaxMaxFrames;
    DecodeOptions dec_opts;
    dec_opts.temperature = s.temperature;
    dec_opts.top_k = s.top_k;
    dec_opts.top_p = s.top_p;
    dec_opts.seed = seed;
    dec_opts.max_new_frames = std::min(desired, avail_ctx);
    dec_opts.use_cuda_graph = rt->opts.use_cuda_graph;
    return dec_opts;
}

PromptFrames prepare_turn_prompt(
    const ServerRuntime* rt,
    const DialogueTake& tk,
    const std::vector<ReferenceTurn>& all_refs,
    bool is_structured,
    const std::unordered_map<int, HistoryTurn>& auto_spk_history,
    bool& out_has_refs
) {
    const std::vector<ReferenceTurn> take_refs =
        select_refs_for_speaker(all_refs, tk.speaker_id, is_structured);
    if (take_refs.size() > server_limits::kMaxRefs) {
        throw std::invalid_argument(
            "speaker " + std::to_string(tk.speaker_id) + " exceeds maximum " +
            std::to_string(server_limits::kMaxRefs) + " references");
    }
    out_has_refs = !take_refs.empty();

    std::vector<HistoryTurn> take_hist;
    if (is_structured && !out_has_refs) {
        auto hit = auto_spk_history.find(tk.speaker_id);
        if (hit != auto_spk_history.end()) {
            take_hist.push_back(hit->second);
        }
    }

    std::string effective_text = (!is_structured && out_has_refs)
                                     ? format_ref_text_as_speaker_0(tk.text)
                                     : tk.text;

    PromptFrames prompt = build_drama3_prompt(rt->tok, rt->cfg, effective_text, take_refs, take_hist);
    if (!take_hist.empty() && prompt.rows > rt->model->plan.max_seq_len - 512) {
        take_hist.clear();
        prompt = build_drama3_prompt(rt->tok, rt->cfg, effective_text, take_refs);
    }
    if (prompt.rows >= rt->model->plan.max_seq_len - server_limits::kMinMaxFrames - 8) {
        throw std::invalid_argument(
            "speaker " + std::to_string(tk.speaker_id) + " prompt exceeds KV context window (" +
            std::to_string(prompt.rows) + "/" + std::to_string(rt->model->plan.max_seq_len) +
            " rows); shorten or trim reference audio clips");
    }
    return prompt;
}

void commit_auto_speaker_history(
    std::unordered_map<int, HistoryTurn>& auto_spk_history,
    int speaker_id,
    const std::string& text,
    const GenerateResult& gen,
    int sem_frames
) {
    if (sem_frames <= 0 || gen.num_frames <= 0) return;
    if (auto_spk_history.find(speaker_id) != auto_spk_history.end()) return;
    constexpr int kMaxHistRows = 300;
    const int keep_rows = std::min(gen.num_frames, kMaxHistRows);
    HistoryTurn ht;
    ht.text = text;
    ht.rows = keep_rows;
    ht.frames.assign(
        gen.frames.begin(),
        gen.frames.begin() + static_cast<size_t>(keep_rows) * static_cast<size_t>(gen.frame_cols));
    auto_spk_history.emplace(speaker_id, std::move(ht));
}

bool acquire_model_lease(
    SockFd fd,
    const HttpRequest& req,
    ServerRuntime* rt,
    const std::string& req_model,
    std::chrono::seconds wait_timeout,
    FifoGenGate::Lease& out_lease,
    ModelCatalogEntry& out_target
) {
    auto canon_path = [](const std::filesystem::path& p) {
        std::error_code ec;
        const auto c = std::filesystem::weakly_canonical(p, ec);
        return ec ? p : c;
    };
    std::string model_err;
    const bool non_empty_req = !trim_ascii(req_model).empty();
    bool pre_used_generic = true;
    std::filesystem::path pinned_pre_canon;
    if (non_empty_req) {
        discover_model_catalog(rt);
        ModelCatalogEntry pre_entry;
        const int chk = resolve_model_entry(rt, req_model, pre_entry, model_err, &pre_used_generic);
        if (chk < 0) {
            const int status = (chk == -2) ? 400 : 404;
            const char* reason = (chk == -2) ? "Bad Request" : "Not Found";
            log_http_event(req.method, req.path, status, 0.0, model_err);
            const std::string body = "{\"error\":\"" + json_escape(model_err) +
                                     "\",\"available_models\":" + build_available_models_json(rt) + "}";
            send_http_response(fd, status, reason, "application/json", body.data(), body.size());
            return false;
        }
        if (!pre_used_generic) {
            pinned_pre_canon = canon_path(pre_entry.path);
        }
    }

    out_lease = rt->gen_gate.acquire(wait_timeout, fd);
    if (!out_lease.acquired()) {
        send_gate_error(fd, out_lease, &req);
        return false;
    }

    if (non_empty_req) {
        discover_model_catalog(rt);
    }
    bool post_used_generic = false;
    const int res = resolve_model_entry(rt, req_model, out_target, model_err, &post_used_generic);
    if (res < 0) {
        const int status = (res == -2) ? 400 : 404;
        const char* reason = (res == -2) ? "Bad Request" : "Not Found";
        log_http_event(req.method, req.path, status, out_lease.wait_ms, model_err);
        const std::string body = "{\"error\":\"" + json_escape(model_err) +
                                 "\",\"available_models\":" + build_available_models_json(rt) + "}";
        send_http_response(fd, status, reason, "application/json", body.data(), body.size());
        return false;
    }
    // Reject stale explicit selection (including exact checkpoint names that happen to equal a generic alias) if target changed while queued (P0-2).
    if (!pre_used_generic && (post_used_generic || canon_path(out_target.path) != pinned_pre_canon)) {
        model_err = "model '" + req_model + "' is no longer available (target changed while queued)";
        log_http_event(req.method, req.path, 404, out_lease.wait_ms, model_err);
        const std::string body = "{\"error\":\"" + json_escape(model_err) +
                                 "\",\"available_models\":" + build_available_models_json(rt) + "}";
        send_http_response(fd, 404, "Not Found", "application/json", body.data(), body.size());
        return false;
    }
    return true;
}

SynthesisOutcome synthesize_one(
    ServerRuntime* rt,
    SockFd fd,
    const std::string& text,
    const std::vector<ReferenceTurn>& ref_turns,
    const SamplingOptions& sampling,
    uint64_t req_id,
    SynthesisBudget* budget
) {
    SynthesisOutcome out;
    out.seed = resolve_seed(sampling.seed_raw);

    SynthesisBudget local_budget;
    SynthesisBudget& b = budget ? *budget : local_budget;
    if (b.max_takes == 0 || b.max_frames < server_limits::kMinMaxFrames) {
        throw std::invalid_argument("request exceeded maximum cumulative synthesis budget");
    }

    const ScriptPlan plan = plan_dialogue_takes(text, 700, b.max_takes);
    const size_t n_takes = plan.takes.size();
    out.planned_takes = n_takes;
    const bool multi_turn = (n_takes > 1);
    const size_t pcm_byte_limit = std::min<size_t>(b.max_pcm_bytes, server_limits::kMaxSingleAudioBytes);
    constexpr size_t kBytesPerCodecFrame = static_cast<size_t>(kCodecHopLength) * sizeof(int16_t);

    std::unordered_map<int, HistoryTurn> auto_spk_history;
    bool all_hit_eos = true;
    bool used_graph_any = false;
    bool cancelled = false;

    auto is_cancelled_now = [&]() -> bool {
        return is_request_cancelled(rt, req_id) || is_socket_disconnected(fd);
    };

    for (size_t ti = 0; ti < n_takes; ++ti) {
        if (is_cancelled_now()) {
            cancelled = true;
            break;
        }
        if (b.max_takes == 0 || b.max_frames < server_limits::kMinMaxFrames) {
            all_hit_eos = false;
            break;
        }
        const size_t cur_pcm_bytes = out.pcm16.size() * sizeof(int16_t);
        const size_t pause_bytes =
            (!out.pcm16.empty() ? static_cast<size_t>(kInterTurnPauseSamples) * sizeof(int16_t) : 0u);
        if (cur_pcm_bytes + pause_bytes >= pcm_byte_limit) {
            throw std::invalid_argument("request exceeded maximum cumulative audio output budget");
        }
        // Constrain upfront generation frames strictly by remaining PCM byte capacity (P0-04).
        const size_t rem_pcm_bytes = pcm_byte_limit - cur_pcm_bytes - pause_bytes;
        const int max_frames_by_pcm = static_cast<int>(std::min<size_t>(
            rem_pcm_bytes / kBytesPerCodecFrame,
            static_cast<size_t>(server_limits::kMaxMaxFrames)));
        if (max_frames_by_pcm < server_limits::kMinMaxFrames) {
            throw std::invalid_argument("request exceeded maximum cumulative audio output budget");
        }

        const DialogueTake& tk = plan.takes[ti];
        bool has_refs = false;
        PromptFrames prompt = prepare_turn_prompt(
            rt, tk, ref_turns, plan.is_structured, auto_spk_history, has_refs);

        SamplingOptions turn_sampling = sampling;
        const int turn_cap = compute_turn_max_frames(tk.text, sampling.max_frames, multi_turn);
        turn_sampling.max_frames = std::min({turn_cap, b.max_frames, max_frames_by_pcm});
        const int32_t turn_seed = static_cast<int32_t>(
            (static_cast<uint32_t>(out.seed) + static_cast<uint32_t>(ti)) & 0x7FFFFFFFu);
        DecodeOptions dec_opts = make_decode_options(rt, prompt.rows, turn_sampling, turn_seed);

        b.max_takes -= 1;
        out.num_takes += 1;

        GenerateResult gen = rt->engine->generate(
            prompt.data.data(), prompt.rows, dec_opts,
            [&](const int64_t*, int, int, double) -> bool {
                if (is_cancelled_now()) {
                    cancelled = true;
                    return false;
                }
                return true;
            },
            prompt.sys_prefix_len);

        out.num_frames += gen.num_frames;
        b.max_frames = std::max(0, b.max_frames - gen.num_frames);
        out.prefill_ms += gen.prefill_ms;
        out.decode_ms += gen.decode_ms;
        all_hit_eos = all_hit_eos && gen.hit_eos;
        used_graph_any = used_graph_any || gen.used_cuda_graph;
        if (cancelled || is_cancelled_now()) {
            cancelled = true;
            break;
        }

        EncodedCodes sem = Drama3Codec::extract_semantic_codes(
            gen.frames.data(), gen.num_frames, gen.frame_cols,
            rt->cfg.semantic_start_token_id, rt->cfg.semantic_end_token_id, rt->cfg.tower.num_codebooks);
        out.sem_frames += sem.num_frames;
        if (sem.num_frames == 0) {
            out.empty_takes += 1;
            all_hit_eos = false;
            if (!multi_turn) {
                throw std::runtime_error("Model generated 0 semantic audio frames");
            }
            continue;
        }
        out.completed_takes += 1;
        // Commit auto-voice history ONLY after confirming valid semantic audio (P1-09).
        if (plan.is_structured && !has_refs) {
            commit_auto_speaker_history(auto_spk_history, tk.speaker_id, tk.text, gen, sem.num_frames);
        }

        const size_t est_turn_bytes = static_cast<size_t>(sem.num_frames) * kBytesPerCodecFrame;
        if (cur_pcm_bytes + pause_bytes + est_turn_bytes > pcm_byte_limit) {
            throw std::invalid_argument("request exceeded maximum cumulative audio output budget");
        }

        if (is_cancelled_now()) {
            cancelled = true;
            break;
        }

        DecodedAudio audio = rt->dec_codec.decode_codes(
            sem.codes.data(), sem.num_codebooks, sem.num_frames, rt->opts.dac_chunk_frames);
        refresh_dac_snapshot(rt);
        if (is_cancelled_now()) {
            cancelled = true;
            break;
        }

        std::vector<int16_t> turn_pcm(audio.samples.size());
        for (size_t i = 0; i < audio.samples.size(); ++i) {
            float v = std::clamp(audio.samples[i], -1.0f, 1.0f);
            turn_pcm[i] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
        }
        if (multi_turn) {
            apply_edge_fade_pcm16(turn_pcm, /*fade_in=*/(ti > 0), /*fade_out=*/(ti + 1 < n_takes));
        }
        if (!out.pcm16.empty() && !turn_pcm.empty()) {
            out.pcm16.insert(out.pcm16.end(), static_cast<size_t>(kInterTurnPauseSamples), int16_t{0});
        }
        out.pcm16.insert(out.pcm16.end(), turn_pcm.begin(), turn_pcm.end());
    }

    if (cancelled) {
        out.cancelled = true;
        out.hit_eos = false;
        out.used_cuda_graph = used_graph_any;
        return out;
    }

    if (out.sem_frames == 0 || out.pcm16.empty()) {
        throw std::runtime_error("Model generated 0 semantic audio frames");
    }

    out.hit_eos = all_hit_eos;
    out.used_cuda_graph = used_graph_any;
    if (out.num_frames > 0 && out.decode_ms > 1e-6) {
        const double ms_per_frame = out.decode_ms / static_cast<double>(out.num_frames);
        out.decode_rtx = kCodecFrameMs / std::max(ms_per_frame, 1e-6);
    }
    out.audio_sec = static_cast<double>(out.pcm16.size()) / static_cast<double>(kCodecSampleRate);
    return out;
}

} // namespace say_a::fitq2::server_internal
