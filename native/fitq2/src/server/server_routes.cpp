// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace say_a::fitq2::server_internal {
namespace {

void handle_model_switch(SockFd fd, const HttpRequest& req, ServerRuntime* rt) {
    const auto t0 = Clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
    if (!doc) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), "invalid JSON");
        const std::string body = "{\"error\":\"invalid JSON\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }
    yyjson_val* root = yyjson_doc_get_root(doc);
    std::string req_model = json_get_str(root, "model");
    yyjson_doc_free(doc);
    if (trim_ascii(req_model).empty()) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), "missing 'model' field");
        const std::string body = "{\"error\":\"missing 'model' field\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }

    auto canon_path = [](const std::filesystem::path& p) {
        std::error_code ec;
        const auto c = std::filesystem::weakly_canonical(p, ec);
        return ec ? p : c;
    };
    std::string err;
    discover_model_catalog(rt);
    ModelCatalogEntry pre_target;
    bool pre_used_generic = true;
    int res = resolve_model_entry(rt, req_model, pre_target, err, &pre_used_generic);
    if (res < 0) {
        const int status = (res == -2) ? 400 : 404;
        const char* reason = (res == -2) ? "Bad Request" : "Not Found";
        log_http_event(req.method, req.path, status, elapsed_ms(), err);
        const std::string body = "{\"error\":\"" + json_escape(err) +
                                 "\",\"available_models\":" + build_available_models_json(rt) + "}";
        send_http_response(fd, status, reason, "application/json", body.data(), body.size());
        return;
    }
    const std::filesystem::path pinned_pre_canon = pre_used_generic ? std::filesystem::path{} : canon_path(pre_target.path);

    FifoGenGate::Lease lease = rt->gen_gate.acquire(std::chrono::seconds(120), fd);
    if (!lease.acquired()) {
        send_gate_error(fd, lease, &req);
        return;
    }
    discover_model_catalog(rt);
    ModelCatalogEntry target;
    bool post_used_generic = false;
    res = resolve_model_entry(rt, req_model, target, err, &post_used_generic);
    if (res < 0) {
        const int status = (res == -2) ? 400 : 404;
        const char* reason = (res == -2) ? "Bad Request" : "Not Found";
        log_http_event(req.method, req.path, status, elapsed_ms(), err);
        const std::string body = "{\"error\":\"" + json_escape(err) +
                                 "\",\"available_models\":" + build_available_models_json(rt) + "}";
        send_http_response(fd, status, reason, "application/json", body.data(), body.size());
        return;
    }
    if (!pre_used_generic && (post_used_generic || canon_path(target.path) != pinned_pre_canon)) {
        err = "model '" + req_model + "' is no longer available (target changed while queued)";
        log_http_event(req.method, req.path, 404, elapsed_ms(), err);
        const std::string body = "{\"error\":\"" + json_escape(err) +
                                 "\",\"available_models\":" + build_available_models_json(rt) + "}";
        send_http_response(fd, 404, "Not Found", "application/json", body.data(), body.size());
        return;
    }
    try {
        const bool switched = load_or_switch_model_locked(rt, target);
        size_t free_b = 0, total_b = 0;
        {
            CudaDeviceGuard cg(rt->device_idx);
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        RuntimeInfoSnapshot snap;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            snap = rt->info;
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"ok\":true,\"switched\":" << (switched ? "true" : "false")
            << ",\"model\":\"" << json_escape(snap.model) << "\""
            << ",\"dtype\":\"" << json_escape(snap.dtype) << "\""
            << ",\"plan\":\"" << json_escape(snap.plan) << "\""
            << ",\"vram_used_gib\":" << (static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0))
            << ",\"vram_total_gib\":" << (static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0))
            << "}";
        const std::string body = oss.str();
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        log_http_event(req.method, req.path, 200, elapsed_ms(),
                       "model=" + snap.model + " switched=" + (switched ? "true" : "false"));
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
    } catch (const std::exception& ex) {
        log_http_event(req.method, req.path, 500, elapsed_ms(), ex.what());
        const std::string body = "{\"error\":\"failed to switch model (check server logs)\"}";
        send_http_response(fd, 500, "Internal Server Error", "application/json", body.data(), body.size());
    }
}

void handle_device_switch(SockFd fd, const HttpRequest& req, ServerRuntime* rt) {
    const auto t0 = Clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
    if (!doc) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), "invalid JSON");
        const std::string body = "{\"error\":\"invalid JSON\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }
    yyjson_val* root = yyjson_doc_get_root(doc);
    yyjson_val* dev_val = (root && yyjson_is_obj(root)) ? yyjson_obj_get(root, "device") : nullptr;
    int target_dev = -1;
    bool valid_dev = false;
    if (dev_val && yyjson_is_sint(dev_val)) {
        const int64_t v = yyjson_get_sint(dev_val);
        if (v >= 0 && v <= 1024) {
            target_dev = static_cast<int>(v);
            valid_dev = true;
        }
    } else if (dev_val && yyjson_is_uint(dev_val)) {
        const uint64_t v = yyjson_get_uint(dev_val);
        if (v <= 1024u) {
            target_dev = static_cast<int>(v);
            valid_dev = true;
        }
    }
    yyjson_doc_free(doc);
    if (!valid_dev) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), "missing or invalid 'device' integer");
        const std::string body = "{\"error\":\"missing or invalid non-negative integer 'device'\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }

    const GpuInfo* matched_gpu = nullptr;
    for (const auto& g : rt->gpus) {
        if (g.index == target_dev) {
            matched_gpu = &g;
            break;
        }
    }
    if (!matched_gpu) {
        const std::string err = "GPU device index out of range: " + std::to_string(target_dev);
        log_http_event(req.method, req.path, 400, elapsed_ms(), err);
        const std::string body = "{\"error\":\"" + json_escape(err) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }
    if (!matched_gpu->is_supported()) {
        const std::string err = "GPU " + std::to_string(target_dev) + " (" + matched_gpu->name + ") is not supported";
        log_http_event(req.method, req.path, 400, elapsed_ms(), err);
        const std::string body = "{\"error\":\"" + json_escape(err) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }

    FifoGenGate::Lease lease = rt->gen_gate.acquire(std::chrono::seconds(120), fd);
    if (!lease.acquired()) {
        send_gate_error(fd, lease, &req);
        return;
    }
    try {
        const bool switched = switch_gpu_device_locked(rt, target_dev);
        RuntimeInfoSnapshot snap;
        int cur_dev = 0;
        std::string cur_gpu;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            snap = rt->info;
            cur_dev = rt->device_idx;
            cur_gpu = rt->gpu_name;
        }
        size_t free_b = 0, total_b = 0;
        {
            CudaDeviceGuard cg(cur_dev);
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"ok\":true,\"switched\":" << (switched ? "true" : "false")
            << ",\"device_index\":" << cur_dev
            << ",\"gpu\":\"" << json_escape(cur_gpu) << "\""
            << ",\"model\":\"" << json_escape(snap.model) << "\""
            << ",\"dtype\":\"" << json_escape(snap.dtype) << "\""
            << ",\"plan\":\"" << json_escape(snap.plan) << "\""
            << ",\"dac\":\"" << json_escape(snap.dac) << "\""
            << ",\"vram_used_gib\":" << (static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0))
            << ",\"vram_total_gib\":" << (static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0))
            << "}";
        const std::string body = oss.str();
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        log_http_event(req.method, req.path, 200, elapsed_ms(),
                       "gpu=" + std::to_string(cur_dev) + " (" + cur_gpu + ") switched=" + (switched ? "true" : "false"));
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
    } catch (const std::exception& ex) {
        log_http_event(req.method, req.path, 500, elapsed_ms(), ex.what());
        const std::string msg = ex.what();
        if (msg.find("Insufficient VRAM") != std::string::npos) {
            const std::string body = "{\"error\":\"" + json_escape(msg) + "\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        } else {
            const std::string body = "{\"error\":\"failed to switch GPU (check server logs / free VRAM)\"}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", body.data(), body.size());
        }
    }
}

void handle_vram_cap_reload(SockFd fd, const HttpRequest& req, ServerRuntime* rt) {
    const auto t0 = Clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
    if (!doc) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), "invalid JSON");
        const std::string body = "{\"error\":\"invalid JSON\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }
    yyjson_val* root = yyjson_doc_get_root(doc);
    uint64_t target_cap_mib = 0;
    bool force_reload = true;
    std::string parse_err;
    const bool valid = parse_vram_cap_request_mib(root, target_cap_mib, force_reload, parse_err);
    yyjson_doc_free(doc);
    if (!valid) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), parse_err);
        const std::string body = "{\"error\":\"" + json_escape(parse_err) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }

    FifoGenGate::Lease lease = rt->gen_gate.acquire(std::chrono::seconds(120), fd);
    if (!lease.acquired()) {
        send_gate_error(fd, lease, &req);
        return;
    }
    try {
        const uint64_t target_cap_bytes = target_cap_mib << 20;
        const bool reloaded = update_vram_cap_and_reload_locked(rt, target_cap_bytes, force_reload);
        RuntimeInfoSnapshot snap;
        int cur_dev = 0;
        std::string cur_gpu;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            snap = rt->info;
            cur_dev = rt->device_idx;
            cur_gpu = rt->gpu_name;
        }
        const GpuInfo live_gpu = probe_gpu_memory(cur_dev, /*allow_cuda_ctx_init=*/false);
        size_t free_b = 0, total_b = 0, proc_vram_b = 0;
        if (live_gpu.cuda_mem_valid) {
            free_b = live_gpu.free_bytes;
            total_b = live_gpu.total_bytes;
            proc_vram_b = live_gpu.process_vram_bytes;
        } else {
            CudaDeviceGuard cg(cur_dev);
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        if (proc_vram_b == 0 && snap.loaded && snap.vram_est_mib > 0) {
            const uint64_t est_b = snap.vram_est_mib << 20;
            proc_vram_b = static_cast<size_t>(std::min<uint64_t>(est_b, total_b > free_b ? (total_b - free_b) : est_b));
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"ok\":true,\"reloaded\":" << (reloaded ? "true" : "false")
            << ",\"vram_cap_mib\":" << snap.vram_cap_mib
            << ",\"vram_cap_gib\":" << (static_cast<double>(snap.vram_cap_mib) / 1024.0)
            << ",\"vram_min_mib\":" << snap.vram_min_mib
            << ",\"vram_full_mib\":" << snap.vram_full_mib
            << ",\"vram_est_mib\":" << snap.vram_est_mib
            << ",\"device_index\":" << cur_dev
            << ",\"gpu\":\"" << json_escape(cur_gpu) << "\""
            << ",\"model\":\"" << json_escape(snap.model) << "\""
            << ",\"dtype\":\"" << json_escape(snap.dtype) << "\""
            << ",\"plan\":\"" << json_escape(snap.plan) << "\""
            << ",\"dac\":\"" << json_escape(snap.dac) << "\""
            << ",\"max_seq_len\":" << snap.max_seq_len
            << ",\"vram_used_gib\":" << (static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0))
            << ",\"vram_total_gib\":" << (static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0))
            << ",\"process_vram_gib\":" << (static_cast<double>(proc_vram_b) / (1024.0 * 1024.0 * 1024.0))
            << "}";
        const std::string body = oss.str();
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        log_http_event(req.method, req.path, 200, elapsed_ms(),
                       "vram_cap_mib=" + std::to_string(snap.vram_cap_mib) +
                       " reloaded=" + (reloaded ? "true" : "false"));
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, elapsed_ms(), ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
    } catch (const std::exception& ex) {
        log_http_event(req.method, req.path, 500, elapsed_ms(), ex.what());
        const std::string msg = ex.what();
        if (msg.find("Insufficient VRAM") != std::string::npos) {
            const std::string body = "{\"error\":\"" + json_escape(msg) + "\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        } else {
            const std::string body = "{\"error\":\"failed to reload model with VRAM limit (check server logs)\"}";
            send_http_response(fd, 500, "Internal Server Error", "application/json", body.data(), body.size());
        }
    }
}

void handle_tts_single(SockFd fd, const HttpRequest& req, ServerRuntime* rt) {
    SynthesisSpec spec;
    try {
        spec = parse_synthesis_spec(req, /*allow_openai_fields=*/true);
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, 0.0, ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }

    FifoGenGate::Lease lease;
    ModelCatalogEntry target_model;
    if (!acquire_model_lease(
            fd, req, rt, spec.req_model,
            std::chrono::seconds(server_limits::kQueueWaitTimeoutSec),
            lease, target_model)) {
        return;
    }
    ActiveRequestGuard req_guard(rt);

    try {
        const bool model_switched = load_or_switch_model_locked(rt, target_model);
        std::string active_model_name;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            active_model_name = rt->info.model;
        }

        // Validate script structure BEFORE expensive reference encoding (P0-04 / P1-68).
        const ScriptPlan pre_plan = plan_dialogue_takes(spec.text, 700, server_limits::kMaxTakesPerRequest);
        bool ref_cancelled = false;
        const std::vector<ReferenceTurn> ref_turns =
            encode_ref_inputs(spec.refs, rt, &pre_plan, req_guard.id, fd, &ref_cancelled);
        if (ref_cancelled || is_request_cancelled(rt, req_guard.id)) {
            log_http_event(req.method, req.path, 499, 0.0, "model=" + active_model_name + " cancelled");
            const std::string body = "{\"error\":\"synthesis cancelled\"}";
            send_http_response(fd, 499, "Client Closed Request", "application/json", body.data(), body.size());
            return;
        }
        const SynthesisOutcome out = synthesize_one(rt, fd, spec.text, ref_turns, spec.sampling, req_guard.id);
        if (out.cancelled) {
            log_http_event(req.method, req.path, 499, out.prefill_ms + out.decode_ms,
                           "model=" + active_model_name + " cancelled");
            const std::string body = "{\"error\":\"synthesis cancelled\"}";
            send_http_response(fd, 499, "Client Closed Request", "application/json", body.data(), body.size());
            return;
        }

        std::ostringstream xh;
        xh << std::fixed << std::setprecision(2)
           << "X-SayA-Model: " << sanitize_header_value(active_model_name) << "\r\n"
           << "X-SayA-Model-Switched: " << (model_switched ? "true" : "false") << "\r\n"
           << "X-SayA-Queue-Wait-Ms: " << lease.wait_ms << "\r\n"
           << "X-SayA-Audio-Sec: " << out.audio_sec << "\r\n"
           << "X-SayA-Decode-RTx: " << out.decode_rtx << "\r\n"
           << "X-SayA-Prefill-Ms: " << out.prefill_ms << "\r\n"
           << "X-SayA-Hit-EOS: " << (out.hit_eos ? "true" : "false") << "\r\n"
           << "X-SayA-Seed: " << out.seed << "\r\n";

        if (spec.format == "pcm") {
            send_http_response(fd, 200, "OK", "audio/pcm",
                               out.pcm16.data(), out.pcm16.size() * sizeof(int16_t), xh.str());
        } else {
            std::vector<uint8_t> wav = build_wav_bytes_pcm16(out.pcm16, kCodecSampleRate);
            send_http_response(fd, 200, "OK", "audio/wav", wav.data(), wav.size(), xh.str());
        }
        std::ostringstream ldet;
        ldet << std::fixed << std::setprecision(2)
             << "model=" << active_model_name << " audio=" << out.audio_sec
             << "s rtx=" << out.decode_rtx << "x hit_eos=" << (out.hit_eos ? "true" : "false")
             << " wait_ms=" << lease.wait_ms;
        log_http_event(req.method, req.path, 200, out.prefill_ms + out.decode_ms, ldet.str());
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, 0.0, ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
    } catch (const std::exception& ex) {
        log_http_event(req.method, req.path, 500, 0.0, ex.what());
        const std::string body = "{\"error\":\"internal synthesis error (check server logs)\"}";
        send_http_response(fd, 500, "Internal Server Error", "application/json", body.data(), body.size());
    }
}

void handle_tts_batch(SockFd fd, const HttpRequest& req, ServerRuntime* rt) {
    BatchSpec spec;
    try {
        spec = parse_batch_spec(req);
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, 0.0, ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
        return;
    }

    FifoGenGate::Lease lease;
    ModelCatalogEntry target_model;
    if (!acquire_model_lease(
            fd, req, rt, spec.req_model,
            std::chrono::seconds(server_limits::kQueueWaitTimeoutSec),
            lease, target_model)) {
        return;
    }
    ActiveRequestGuard req_guard(rt);

    try {
        const auto t_batch0 = Clock::now();
        const bool model_switched = load_or_switch_model_locked(rt, target_model);
        std::string active_model_name;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            active_model_name = rt->info.model;
        }
        bool need_shared_refs = false;
        for (const auto& bi : spec.items) {
            if (!bi.has_custom_refs) {
                need_shared_refs = true;
                break;
            }
        }
        bool shared_ref_cancelled = false;
        const std::vector<ReferenceTurn> shared_ref_turns =
            need_shared_refs ? encode_ref_inputs(spec.shared_refs, rt, nullptr, req_guard.id, fd, &shared_ref_cancelled)
                             : std::vector<ReferenceTurn>{};

        size_t total_raw_audio_bytes = 0;
        SynthesisBudget batch_budget;
        batch_budget.max_pcm_bytes = server_limits::kMaxBatchAudioBytes;
        batch_budget.max_takes = server_limits::kMaxTakesPerRequest;
        batch_budget.max_frames = server_limits::kMaxTotalFramesPerRequest;
        bool budget_exhausted = false;
        std::string res_items;
        res_items.reserve(64 * 1024);
        res_items.push_back('[');
        double total_audio_s = 0.0;
        size_t succeeded = 0;
        size_t incomplete = 0;

        for (size_t i = 0; i < spec.items.size(); ++i) {
            if (i > 0) res_items.push_back(',');
            const auto& bi = spec.items[i];
            if (is_request_cancelled(rt, req_guard.id) || is_socket_disconnected(fd)) {
                res_items += "{\"index\":" + std::to_string(i) + ",\"ok\":false,\"status\":\"cancelled\",\"error\":\"cancelled\"}";
                continue;
            }
            if (budget_exhausted || batch_budget.max_takes == 0 ||
                batch_budget.max_frames < server_limits::kMinMaxFrames) {
                budget_exhausted = true;
                res_items += "{\"index\":" + std::to_string(i) +
                             ",\"ok\":false,\"status\":\"failed\",\"error\":\"batch cumulative synthesis budget exceeded\"}";
                continue;
            }
            try {
                const ScriptPlan item_plan = plan_dialogue_takes(bi.text, 700, batch_budget.max_takes);
                std::vector<ReferenceTurn> item_ref_turns;
                bool item_ref_cancelled = false;
                const std::vector<ReferenceTurn>& use_refs =
                    bi.has_custom_refs
                        ? (item_ref_turns = encode_ref_inputs(bi.refs, rt, &item_plan, req_guard.id, fd, &item_ref_cancelled))
                        : shared_ref_turns;
                if (item_ref_cancelled || shared_ref_cancelled) {
                    res_items += "{\"index\":" + std::to_string(i) + ",\"ok\":false,\"status\":\"cancelled\",\"error\":\"cancelled\"}";
                    continue;
                }

                const size_t rem_budget =
                    (total_raw_audio_bytes < server_limits::kMaxBatchAudioBytes)
                        ? (server_limits::kMaxBatchAudioBytes - total_raw_audio_bytes)
                        : 0u;
                const size_t wav_hdr_ov = (spec.format == "pcm") ? 0u : 44u;
                if (rem_budget <= wav_hdr_ov) {
                    budget_exhausted = true;
                    res_items += "{\"index\":" + std::to_string(i) +
                                 ",\"ok\":false,\"status\":\"failed\",\"error\":\"batch cumulative audio output budget exceeded\"}";
                    continue;
                }
                batch_budget.max_pcm_bytes = rem_budget - wav_hdr_ov;
                const SynthesisOutcome out = synthesize_one(
                    rt, fd, bi.text, use_refs, bi.sampling, req_guard.id, &batch_budget);
                if (out.cancelled) {
                    res_items += "{\"index\":" + std::to_string(i) + ",\"ok\":false,\"status\":\"cancelled\",\"error\":\"cancelled\"}";
                    continue;
                }
                const size_t item_raw_bytes = (spec.format == "pcm")
                                                  ? (out.pcm16.size() * sizeof(int16_t))
                                                  : (44u + out.pcm16.size() * sizeof(int16_t));
                if (total_raw_audio_bytes + item_raw_bytes > server_limits::kMaxBatchAudioBytes) {
                    budget_exhausted = true;
                    res_items += "{\"index\":" + std::to_string(i) +
                                 ",\"ok\":false,\"status\":\"failed\",\"error\":\"batch cumulative audio output budget exceeded\"}";
                    continue;
                }
                total_raw_audio_bytes += item_raw_bytes;
                total_audio_s += out.audio_sec;
                const char* item_status = out.hit_eos ? "succeeded" : "incomplete";
                if (out.hit_eos) succeeded++;
                else incomplete++;

                std::string audio_b64;
                if (spec.format == "pcm") {
                    audio_b64 = base64_encode(out.pcm16.data(), out.pcm16.size() * sizeof(int16_t));
                } else {
                    std::vector<uint8_t> wav = build_wav_bytes_pcm16(out.pcm16, kCodecSampleRate);
                    audio_b64 = base64_encode(wav.data(), wav.size());
                }
                std::ostringstream entry;
                entry << std::fixed << std::setprecision(2)
                      << "{\"index\":" << i
                      << ",\"ok\":" << (out.hit_eos ? "true" : "false")
                      << ",\"status\":\"" << item_status << "\""
                      << ",\"hit_eos\":" << (out.hit_eos ? "true" : "false")
                      << ",\"format\":\"" << spec.format << "\""
                      << ",\"sample_rate\":" << kCodecSampleRate
                      << ",\"audio_sec\":" << out.audio_sec
                      << ",\"decode_rtx\":" << out.decode_rtx
                      << ",\"seed\":" << out.seed
                      << ",\"audio_base64\":\"";
                res_items += entry.str();
                res_items += audio_b64;
                res_items += "\"}";
            } catch (const std::invalid_argument& item_bad) {
                log_http_event(req.method, req.path, 400, 0.0,
                               "item[" + std::to_string(i) + "] " + item_bad.what());
                res_items += "{\"index\":" + std::to_string(i) + ",\"ok\":false,\"status\":\"failed\",\"error\":\"" +
                             json_escape(item_bad.what()) + "\"}";
            } catch (const std::exception& item_ex) {
                log_http_event(req.method, req.path, 500, 0.0,
                               "item[" + std::to_string(i) + "] " + item_ex.what());
                res_items += "{\"index\":" + std::to_string(i) + ",\"ok\":false,\"status\":\"failed\",\"error\":\"synthesis failed\"}";
            }
        }
        res_items.push_back(']');
        const double total_elapsed_s = std::chrono::duration<double>(Clock::now() - t_batch0).count();

        std::ostringstream hdr_part;
        hdr_part << std::fixed << std::setprecision(2)
                 << "{\"model\":\"" << json_escape(active_model_name) << "\""
                 << ",\"model_switched\":" << (model_switched ? "true" : "false")
                 << ",\"execution_mode\":\"sequential_gpu_b1_shared_ref\""
                 << ",\"queue_wait_ms\":" << lease.wait_ms
                 << ",\"count\":" << spec.items.size()
                 << ",\"succeeded\":" << succeeded
                 << ",\"incomplete\":" << incomplete
                 << ",\"total_audio_sec\":" << total_audio_s
                 << ",\"total_elapsed_sec\":" << total_elapsed_s
                 << ",\"results\":";
        std::string body;
        const std::string pfx = hdr_part.str();
        body.reserve(pfx.size() + res_items.size() + 1);
        body += pfx;
        body += res_items;
        body.push_back('}');

        std::ostringstream xh;
        xh << std::fixed << std::setprecision(2)
           << "X-SayA-Model: " << sanitize_header_value(active_model_name) << "\r\n"
           << "X-SayA-Model-Switched: " << (model_switched ? "true" : "false") << "\r\n"
           << "X-SayA-Queue-Wait-Ms: " << lease.wait_ms << "\r\n";
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size(), xh.str());
        std::ostringstream ldet;
        ldet << std::fixed << std::setprecision(2)
             << "model=" << active_model_name << " ok=" << succeeded << "/" << spec.items.size()
             << " incomplete=" << incomplete << " audio=" << total_audio_s << "s wait_ms=" << lease.wait_ms;
        log_http_event(req.method, req.path, 200, total_elapsed_s * 1000.0, ldet.str());
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, 0.0, ex.what());
        const std::string body = "{\"error\":\"" + json_escape(ex.what()) + "\"}";
        send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
    } catch (const std::exception& ex) {
        log_http_event(req.method, req.path, 500, 0.0, ex.what());
        const std::string body = "{\"error\":\"internal batch synthesis error (check server logs)\"}";
        send_http_response(fd, 500, "Internal Server Error", "application/json", body.data(), body.size());
    }
}

} // namespace

bool parse_vram_cap_request_mib(
    yyjson_val* root,
    uint64_t& out_cap_mib,
    bool& out_reload,
    std::string& err_out
) {
    out_cap_mib = 0;
    out_reload = true;
    err_out.clear();
    if (!root || !yyjson_is_obj(root)) {
        err_out = "request body must be a JSON object";
        return false;
    }

    yyjson_val* rel_v = yyjson_obj_get(root, "reload");
    if (rel_v != nullptr) {
        if (!yyjson_is_bool(rel_v)) {
            err_out = "'reload' must be a boolean";
            return false;
        }
        out_reload = yyjson_get_bool(rel_v);
    }

    yyjson_val* mib_v = yyjson_obj_get(root, "vram_cap_mib");
    yyjson_val* gib_v = yyjson_obj_get(root, "vram_cap_gib");
    if (mib_v != nullptr && gib_v != nullptr) {
        err_out = "specify either 'vram_cap_mib' or 'vram_cap_gib', not both";
        return false;
    }
    if (mib_v == nullptr && gib_v == nullptr) {
        err_out = "missing 'vram_cap_mib' or 'vram_cap_gib'";
        return false;
    }

    constexpr uint64_t kMinCapMib = 1024u;
    constexpr uint64_t kMaxCapMib = 1024u * 1024u; // 1024 GiB
    if (mib_v != nullptr) {
        if (yyjson_is_null(mib_v)) {
            out_cap_mib = 0;
            return true;
        }
        if (yyjson_is_uint(mib_v)) {
            const uint64_t v = yyjson_get_uint(mib_v);
            if (v == 0 || (v >= kMinCapMib && v <= kMaxCapMib)) {
                out_cap_mib = v;
                return true;
            }
        } else if (yyjson_is_sint(mib_v)) {
            const int64_t v = yyjson_get_sint(mib_v);
            if (v == 0 || (v >= static_cast<int64_t>(kMinCapMib) && v <= static_cast<int64_t>(kMaxCapMib))) {
                out_cap_mib = static_cast<uint64_t>(v);
                return true;
            }
        }
        err_out = "'vram_cap_mib' must be 0 (auto) or an integer in [1024, 1048576]";
        return false;
    }

    if (yyjson_is_null(gib_v)) {
        out_cap_mib = 0;
        return true;
    }
    if (!yyjson_is_num(gib_v)) {
        err_out = "'vram_cap_gib' must be 0 (auto) or a number in [1.0, 1024.0]";
        return false;
    }
    const double g = yyjson_get_num(gib_v);
    if (!std::isfinite(g) || g < 0.0 || g > 1024.0) {
        err_out = "'vram_cap_gib' must be 0 (auto) or a number in [1.0, 1024.0]";
        return false;
    }
    if (g == 0.0) {
        out_cap_mib = 0;
        return true;
    }
    if (g < 1.0) {
        err_out = "'vram_cap_gib' must be 0 (auto) or >= 1.0 GiB";
        return false;
    }
    out_cap_mib = std::clamp<uint64_t>(static_cast<uint64_t>(std::llround(g * 1024.0)), kMinCapMib, kMaxCapMib);
    return true;
}

void handle_http_client(SockFd fd, ServerRuntime* rt) {
    struct ConnCountGuard {
        ServerRuntime* r;
        ~ConnCountGuard() {
            r->active_conns.fetch_sub(1, std::memory_order_relaxed);
        }
    } cg{rt};

    (void)set_socket_timeouts(fd, 15, 30);

    // Phase 1: Read headers ONLY before enforcing auth / CSRF / Content-Type (P1-01).
    const auto t_http0 = Clock::now();
    auto ms_since = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t_http0).count();
    };
    HttpRequest req;
    HttpBodyState body_state;
    if (!read_http_headers(fd, req, body_state)) return;

    bool wl_enabled = false;
    std::vector<IpAllowRule> wl_rules;
    {
        std::lock_guard<std::mutex> wlk(rt->ip_allowlist_mutex);
        wl_enabled = rt->ip_whitelist_enabled;
        if (wl_enabled) wl_rules = rt->ip_allowlist;
    }
    if (wl_enabled) {
        // Keep CLI --cloudflare-tunnel / --trust-proxy strictly fail-closed.
        // For UI-managed tunnels without --cloudflare-tunnel/--trust-proxy, direct loopback requests
        // without proxy headers still resolve to 127.0.0.1 so local Console management isn't locked out (P1-3).
        const bool ui_tunnel_local =
            !rt->opts.cloudflare_tunnel &&
            !rt->opts.trust_proxy &&
            is_direct_loopback_request(fd, req.headers);
        const bool trust_cf_now =
            rt->opts.cloudflare_tunnel ||
            (!ui_tunnel_local && rt->tunnel_active_flag.load(std::memory_order_relaxed));
        const std::string client_ip = resolve_client_ip(
            fd, req.headers, trust_cf_now, rt->opts.trust_proxy);
        const bool proxied = trust_cf_now || rt->opts.trust_proxy;
        // Server's own IPs are auto-allowed (loopback only on genuine unproxied local connections).
        const bool self_allowed =
            !client_ip.empty() &&
            (!proxied || !is_loopback_ip_address(client_ip)) &&
            is_ip_allowed(rt->server_self_ip_rules, client_ip);
        if (!self_allowed && !is_ip_allowed(wl_rules, client_ip)) {
            log_http_event(req.method, req.path, 403, ms_since(),
                           "ip blocked (" + (client_ip.empty() ? "unknown" : client_ip) + ")");
            const std::string body = "{\"error\":\"forbidden\"}";
            send_http_response(fd, 403, "Forbidden", "application/json", body.data(), body.size());
            return;
        }
    }

    if (req.method == "GET" && req.path == "/favicon.ico") {
        send_http_response(fd, 204, "No Content", "image/x-icon", nullptr, 0);
        return;
    }

    // Dispatch public bodyless /health BEFORE Phase 2 body reader to prevent unauthenticated allocation DoS (P1-18).
    if (req.method == "GET" && req.path == "/health") {
        if (body_state.is_chunked || body_state.content_length > 0) {
            log_http_event(req.method, req.path, 400, ms_since(), "health check must not carry a request body");
            const std::string body = "{\"error\":\"GET /health does not accept a request body\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
            return;
        }
        bool loaded = false;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            loaded = rt->info.loaded;
        }
        if (loaded) {
            const std::string body = "{\"status\":\"ok\",\"loaded\":true}";
            send_http_response(fd, 200, "OK", "application/json", body.data(), body.size());
        } else {
            const std::string body = "{\"status\":\"degraded\",\"loaded\":false}";
            send_http_response(fd, 503, "Service Unavailable", "application/json", body.data(), body.size());
        }
        return;
    }

    const bool is_login_post = (req.method == "POST" && req.path == "/api/login");
    req.is_loopback = is_direct_loopback_request(fd, req.headers);
    // Capture request-level authentication identity & credential generation at admission (P0-05).
    // Only GET /health (already handled above) and POST /api/login bypass authentication (P1-18).
    if (!is_login_post) {
        if (!check_request_auth_gen(rt, req.headers, req.authenticated, req.auth_generation)) {
            const bool is_browser_page =
                req.method == "GET" &&
                (req.path == "/" || req.path == "/index.html" || req.path == "/docs" || req.path == "/docs/");
            auto acc_it = req.headers.find("accept");
            const bool wants_html = is_browser_page && acc_it != req.headers.end() &&
                                    to_lower_ascii(acc_it->second).find("text/html") != std::string::npos;
            if (wants_html) {
                const std::string& html = get_login_html();
                send_http_response(fd, 401, "Unauthorized", "text/html; charset=utf-8", html.data(), html.size());
                return;
            }
            log_http_event(req.method, req.path, 401, ms_since(), "unauthorized");
            const std::string body = "{\"error\":\"unauthorized\"}";
            send_http_response(fd, 401, "Unauthorized", "application/json",
                               body.data(), body.size(), "WWW-Authenticate: Bearer realm=\"Say-A\"\r\n");
            return;
        }
    }

    // Reject non-GET /health BEFORE Phase 2 body reader (P1-18).
    if (req.path == "/health") {
        log_http_event(req.method, req.path, 405, ms_since(), "method not allowed on /health");
        const std::string body = "{\"error\":\"method not allowed\"}";
        send_http_response(fd, 405, "Method Not Allowed", "application/json",
                           body.data(), body.size(), "Allow: GET\r\n");
        return;
    }

    if (req.method == "POST") {
        if (!check_same_origin(rt, req.headers)) {
            log_http_event(req.method, req.path, 403, ms_since(), "cross-origin request blocked");
            const std::string body = "{\"error\":\"cross-origin request blocked\"}";
            send_http_response(fd, 403, "Forbidden", "application/json", body.data(), body.size());
            return;
        }
        auto is_strict_json_ct = [&](bool required) -> bool {
            auto ctit = req.headers.find("content-type");
            if (ctit == req.headers.end() || trim_ascii(ctit->second).empty()) {
                return !required;
            }
            const std::string ct = to_lower_ascii(trim_ascii(ctit->second));
            return (ct == "application/json" || ct.rfind("application/json;", 0) == 0);
        };
        const bool requires_strict_json = (req.path == "/api/stream");
        if (requires_strict_json) {
            if (!is_strict_json_ct(/*required=*/true)) {
                log_http_event(req.method, req.path, 415, ms_since(), "Content-Type must be application/json");
                const std::string body = "{\"error\":\"Content-Type must be application/json\"}";
                send_http_response(fd, 415, "Unsupported Media Type", "application/json", body.data(), body.size());
                return;
            }
        } else if (req.path == "/v1/tts" || req.path == "/v1/tts/batch" || req.path == "/v1/audio/speech" ||
            req.path == "/api/model/switch" || req.path == "/api/device/switch" || req.path == "/api/vram/cap" ||
            req.path == "/api/cache/clear" || req.path == "/api/security/ip-whitelist" ||
            req.path == "/api/cancel" || req.path == "/api/login" || req.path == "/api/tunnel/start" ||
            req.path == "/api/tunnel/stop") {
            if (!is_strict_json_ct(/*required=*/false)) {
                log_http_event(req.method, req.path, 415, ms_since(), "Content-Type must be application/json");
                const std::string body = "{\"error\":\"Content-Type must be application/json\"}";
                send_http_response(fd, 415, "Unsupported Media Type", "application/json", body.data(), body.size());
                return;
            }
        }
    }

    // Phase 2: Read body ONLY for authenticated, origin-validated requests (or bounded /api/login).
    if (is_login_post && (body_state.is_chunked || body_state.content_length > 4096 || body_state.body_too_large)) {
        log_http_event(req.method, req.path, 413, ms_since(), "login payload too large");
        const std::string body = "{\"error\":\"payload too large\"}";
        send_http_response(fd, 413, "Payload Too Large", "application/json", body.data(), body.size());
        return;
    }
    if (body_state.body_too_large) {
        log_http_event(req.method, req.path, 413, ms_since(), "request payload too large");
        const std::string body = "{\"error\":\"request payload exceeds maximum body size limit\"}";
        send_http_response(fd, 413, "Payload Too Large", "application/json", body.data(), body.size());
        return;
    }
    if (!read_http_body(fd, req, body_state)) {
        if (body_state.body_too_large) {
            log_http_event(req.method, req.path, 413, ms_since(), "chunked request payload too large");
            const std::string body = "{\"error\":\"request payload exceeds maximum body size limit\"}";
            send_http_response(fd, 413, "Payload Too Large", "application/json", body.data(), body.size());
            return;
        }
        log_http_event(req.method, req.path, 400, ms_since(), "incomplete or oversized request body");
        return;
    }

    if (is_login_post) {
        if (!has_active_api_key(rt)) {
            const std::string body = "{\"ok\":true}";
            send_http_response(fd, 200, "OK", "application/json", body.data(), body.size());
            return;
        }
        if (req.body.size() > 4096) {
            log_http_event(req.method, req.path, 413, ms_since(), "login payload too large");
            const std::string body = "{\"error\":\"payload too large\"}";
            send_http_response(fd, 413, "Payload Too Large", "application/json", body.data(), body.size());
            return;
        }
        yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
        std::string pw;
        if (doc) {
            pw = json_get_str(yyjson_doc_get_root(doc), "password");
            yyjson_doc_free(doc);
        }
        std::string sess_tok;
        if (!verify_login_password(rt, pw, sess_tok)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            log_http_event(req.method, req.path, 401, ms_since(), "invalid password");
            const std::string body = "{\"error\":\"invalid password\"}";
            send_http_response(fd, 401, "Unauthorized", "application/json", body.data(), body.size());
            return;
        }
        bool is_https = false;
        auto xfp = req.headers.find("x-forwarded-proto");
        if (xfp != req.headers.end() && to_lower_ascii(xfp->second) == "https") is_https = true;
        std::string cookie = "Set-Cookie: say_a_session=" + sess_tok +
                             "; Path=/; HttpOnly; SameSite=Lax" +
                             (is_https ? "; Secure" : "") + "\r\n";
        log_http_event(req.method, req.path, 200, ms_since(), "login ok");
        const std::string body = "{\"ok\":true}";
        send_http_response(fd, 200, "OK", "application/json", body.data(), body.size(), cookie);
        return;
    }

    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
        const std::string& html = get_studio_html();
        send_http_response(fd, 200, "OK", "text/html; charset=utf-8", html.data(), html.size());
        return;
    }

    if (req.method == "GET" && (req.path == "/docs" || req.path == "/docs/")) {
        const std::string& html = get_api_docs_html();
        send_http_response(fd, 200, "OK", "text/html; charset=utf-8", html.data(), html.size());
        return;
    }

    if (req.method == "GET" && req.path == "/openapi.json") {
        const std::string& spec = get_openapi_json();
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", spec.data(), spec.size());
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        discover_model_catalog(rt);
        std::ostringstream oss;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            oss << "{\"object\":\"list\",\"active_model\":\"" << json_escape(rt->info.model)
                << "\",\"loaded\":" << (rt->info.loaded ? "true" : "false") << ",\"data\":[";
            for (size_t i = 0; i < rt->models.size(); ++i) {
                if (i > 0) oss << ",";
                oss << "{\"id\":\"" << json_escape(rt->models[i].id)
                    << "\",\"object\":\"model\",\"owned_by\":\"say-a\",\"loaded\":"
                    << ((rt->info.loaded && i == rt->active_model_idx) ? "true" : "false") << "}";
            }
            oss << "]}";
        }
        const std::string body = oss.str();
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        return;
    }

    if (req.method == "GET" && req.path == "/api/info") {
        discover_model_catalog(rt);
        RuntimeInfoSnapshot snap;
        std::string models_json;
        int active_dev = 0;
        std::string active_gpu_name;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            snap = rt->info;
            active_dev = rt->device_idx;
            active_gpu_name = rt->gpu_name;
            std::ostringstream mj;
            mj << "[";
            for (size_t i = 0; i < rt->models.size(); ++i) {
                if (i > 0) mj << ",";
                mj << "{\"id\":\"" << json_escape(rt->models[i].id)
                   << "\",\"loaded\":" << ((snap.loaded && i == rt->active_model_idx) ? "true" : "false") << "}";
            }
            mj << "]";
            models_json = mj.str();
        }
        // Refresh live per-GPU free VRAM via zero-context NVML (0 MiB touched on untouched GPUs!)
        const GpuProbeResult live_probe = probe_all_gpus(/*allow_cuda_ctx_init=*/false);
        const std::vector<GpuInfo>& live_gpus =
            (live_probe.status == ProbeStatus::Ready && live_probe.gpus.size() == rt->gpus.size())
                ? live_probe.gpus
                : rt->gpus;
        size_t free_b = 0, total_b = 0, proc_vram_b = 0;
        if (active_dev >= 0 && static_cast<size_t>(active_dev) < live_gpus.size() &&
            live_gpus[static_cast<size_t>(active_dev)].cuda_mem_valid) {
            free_b = live_gpus[static_cast<size_t>(active_dev)].free_bytes;
            total_b = live_gpus[static_cast<size_t>(active_dev)].total_bytes;
            proc_vram_b = live_gpus[static_cast<size_t>(active_dev)].process_vram_bytes;
        } else {
            CudaDeviceGuard cg_dev(active_dev);
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        // Fallback when NVML process VRAM is unavailable (e.g. WDDM or HIP): use planner estimate.
        if (proc_vram_b == 0 && snap.loaded) {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            if (rt->model) {
                uint64_t est = rt->model->plan.estimated_peak_vram_bytes;
                if (rt->dec_codec.using_cuda()) est += estimated_dac_decoder_vram_bytes(rt->opts.dac_fp32);
                if (rt->enc_codec.has_encoder() && rt->enc_codec.using_cuda()) est += (794ull << 20);
                proc_vram_b = static_cast<size_t>(std::min<uint64_t>(est, total_b > free_b ? (total_b - free_b) : est));
            }
        }
        const double used_gib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
        const double tot_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        const double proc_vram_gib = static_cast<double>(proc_vram_b) / (1024.0 * 1024.0 * 1024.0);
        const HostMemoryInfo hmem = query_host_memory();
        const double ram_tot_gib = hmem.valid
            ? static_cast<double>(hmem.total_phys_bytes) / (1024.0 * 1024.0 * 1024.0)
            : 0.0;
        const double ram_used_gib = (hmem.valid && hmem.total_phys_bytes >= hmem.avail_phys_bytes)
            ? static_cast<double>(hmem.total_phys_bytes - hmem.avail_phys_bytes) / (1024.0 * 1024.0 * 1024.0)
            : 0.0;
        const double proc_ram_gib = static_cast<double>(hmem.process_rss_bytes) / (1024.0 * 1024.0 * 1024.0);
        size_t cache_bytes = rt->ref_cache_bytes_atomic_.load(std::memory_order_relaxed);
        size_t cache_entries = rt->ref_cache_entries_atomic_.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            if (rt->engine) {
                cache_bytes += rt->engine->prefix_cache_bytes();
                cache_entries += rt->engine->prefix_cache_entries();
            }
        }
        const double cache_ram_mb = static_cast<double>(cache_bytes) / (1024.0 * 1024.0);
        std::ostringstream gj;
        gj << std::fixed << std::setprecision(1) << "[";
        for (size_t i = 0; i < live_gpus.size(); ++i) {
            const auto& g = live_gpus[i];
            if (i > 0) gj << ",";
            const double g_tot = static_cast<double>(g.total_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double g_free = g.cuda_mem_valid
                                      ? static_cast<double>(g.free_bytes) / (1024.0 * 1024.0 * 1024.0)
                                      : -1.0;
            const bool is_act = (g.index == active_dev);
            const bool is_shared = is_act ? false : g.has_competing_workload();
            gj << "{\"index\":" << g.index
               << ",\"name\":\"" << json_escape(g.name) << "\""
               << ",\"arch\":\"" << json_escape(g.arch_name) << "\""
               << ",\"vram_total_gib\":" << g_tot;
            if (g_free >= 0.0) {
                gj << ",\"vram_free_gib\":" << g_free;
            }
            gj << ",\"shared\":" << (is_shared ? "true" : "false")
               << ",\"supported\":" << (g.is_supported() ? "true" : "false")
               << ",\"active\":" << (is_act ? "true" : "false") << "}";
        }
        gj << "]";
#ifndef SAY_A_VERSION_STR
#define SAY_A_VERSION_STR "1.0.0"
#endif
        const TunnelSnapshot tsnap = rt->tunnel ? rt->tunnel->get_snapshot() : TunnelSnapshot{};
        const bool is_local_console = is_direct_loopback_request(fd, req.headers);
        const bool can_manage_tunnel = (rt->tunnel != nullptr) && is_local_console;
        bool auth_auto_now = false;
        {
            std::lock_guard<std::mutex> alk(rt->auth_mutex);
            auth_auto_now = rt->api_key_auto_generated;
        }
        bool wl_enabled_now = false;
        std::vector<std::string> wl_raw_ips;
        {
            std::lock_guard<std::mutex> wlk(rt->ip_allowlist_mutex);
            wl_enabled_now = rt->ip_whitelist_enabled;
            wl_raw_ips.reserve(rt->ip_allowlist.size());
            for (const auto& r : rt->ip_allowlist) wl_raw_ips.push_back(r.raw);
        }
        std::ostringstream wlj;
        wlj << "{\"enabled\":" << (wl_enabled_now ? "true" : "false")
            << ",\"ips\":[";
        for (size_t i = 0; i < wl_raw_ips.size(); ++i) {
            if (i > 0) wlj << ",";
            wlj << "\"" << json_escape(wl_raw_ips[i]) << "\"";
        }
        wlj << "],\"auto_ips\":[";
        for (size_t i = 0; i < rt->server_self_ip_display.size(); ++i) {
            if (i > 0) wlj << ",";
            wlj << "\"" << json_escape(rt->server_self_ip_display[i]) << "\"";
        }
        wlj << "],\"can_manage\":" << (is_local_console ? "true" : "false") << "}";
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"version\":\"" << json_escape(SAY_A_VERSION_STR) << "\""
            << ",\"model\":\"" << json_escape(snap.model) << "\""
            << ",\"loaded\":" << (snap.loaded ? "true" : "false")
            << ",\"dtype\":\"" << json_escape(snap.dtype) << "\""
            << ",\"gpu\":\"" << json_escape(active_gpu_name) << "\""
            << ",\"device_index\":" << active_dev
            << ",\"gpus\":" << gj.str()
            << ",\"plan\":\"" << json_escape(snap.plan) << "\""
            << ",\"dac\":\"" << json_escape(snap.dac) << "\""
            << ",\"cuda_graph\":" << (rt->opts.use_cuda_graph ? "true" : "false")
            << ",\"max_seq_len\":" << snap.max_seq_len
            << ",\"max_refs_per_speaker\":" << server_limits::kMaxRefs
            << ",\"max_total_refs\":" << server_limits::kMaxTotalRefs
            << ",\"max_http_body_bytes\":" << server_limits::kMaxHttpBodyBytes
            << ",\"vram_used_gib\":" << used_gib
            << ",\"vram_total_gib\":" << tot_gib
            << ",\"process_vram_gib\":" << proc_vram_gib
            << ",\"vram_cap_mib\":" << snap.vram_cap_mib
            << ",\"vram_min_mib\":" << snap.vram_min_mib
            << ",\"vram_full_mib\":" << snap.vram_full_mib
            << ",\"vram_est_mib\":" << snap.vram_est_mib
            << ",\"resident_moe_layers\":" << snap.resident_moe_layers
            << ",\"total_moe_layers\":" << snap.total_moe_layers
            << ",\"offloaded_tower_layers\":" << snap.offloaded_tower_layers
            << ",\"total_tower_layers\":" << snap.total_tower_layers
            << ",\"offloaded_core_layers\":" << snap.offloaded_core_layers
            << ",\"ram_used_gib\":" << ram_used_gib
            << ",\"ram_total_gib\":" << ram_tot_gib
            << ",\"process_ram_gib\":" << proc_ram_gib
            << ",\"cache_ram_mb\":" << cache_ram_mb
            << ",\"cache_entries\":" << cache_entries
            << ",\"queue_depth\":" << rt->gen_gate.queued_count()
            << ",\"tunnel\":{\"enabled\":" << (tsnap.enabled ? "true" : "false")
            << ",\"url\":\"" << json_escape(tsnap.url) << "\""
            << ",\"status\":\"" << json_escape(tsnap.status) << "\""
            << ",\"error\":\"" << json_escape(tsnap.error) << "\""
            << ",\"can_manage\":" << (can_manage_tunnel ? "true" : "false")
            << ",\"auth_auto\":" << (auth_auto_now ? "true" : "false") << "}"
            << ",\"ip_whitelist\":" << wlj.str()
            << ",\"models\":" << models_json
            << ",\"refs\":[";
        for (size_t i = 0; i < rt->refs.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{\"name\":\"" << json_escape(rt->refs[i].name)
                << "\",\"transcript\":\"" << json_escape(rt->refs[i].transcript) << "\"}";
        }
        oss << "]}";
        const std::string body = oss.str();
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        return;
    }

    if (req.method == "GET" && req.path == "/api/ref-audio") {
        const std::string name = query_param(req.query, "name");
        for (const auto& r : rt->refs) {
            if (r.name == name) {
                std::vector<uint8_t> data;
                bool too_large = false;
                if (!read_confined_regular_file(
                        rt->opts.ref_dir, r.path, server_limits::kMaxRefWavBytes, data, too_large)) {
                    if (too_large) {
                        const std::string body = "{\"error\":\"ref audio exceeds size limit\"}";
                        send_http_response(fd, 413, "Payload Too Large", "application/json", body.data(), body.size());
                        return;
                    }
                    break;
                }
                send_http_response(fd, 200, "OK", "audio/wav", data.data(), data.size());
                return;
            }
        }
        const std::string body = "{\"error\":\"ref not found\"}";
        send_http_response(fd, 404, "Not Found", "application/json", body.data(), body.size());
        return;
    }

    if (req.method == "POST" && req.path == "/api/cancel") {
        uint64_t target_req_id = 0;
        bool valid_id = false;
        if (!req.body.empty()) {
            yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
            if (doc) {
                yyjson_val* root = yyjson_doc_get_root(doc);
                if (root && yyjson_is_obj(root)) {
                    yyjson_val* v = yyjson_obj_get(root, "request_id");
                    if (v && yyjson_is_uint(v) && yyjson_get_uint(v) > 0) {
                        target_req_id = yyjson_get_uint(v);
                        valid_id = true;
                    } else if (v && yyjson_is_sint(v) && yyjson_get_sint(v) > 0) {
                        target_req_id = static_cast<uint64_t>(yyjson_get_sint(v));
                        valid_id = true;
                    }
                }
                yyjson_doc_free(doc);
            }
        }
        if (!valid_id) {
            log_http_event(req.method, req.path, 400, ms_since(), "missing or invalid request_id");
            const std::string body = "{\"error\":\"missing or invalid positive integer 'request_id'\",\"cancelled\":false}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
            return;
        }
        const bool did_cancel = request_cancel_if_active(rt, target_req_id);
        const std::string body = std::string("{\"cancelled\":") + (did_cancel ? "true" : "false") +
                                 ",\"request_id\":" + std::to_string(target_req_id) + "}";
        send_http_response(fd, 200, "OK", "application/json", body.data(), body.size());
        return;
    }

    if (req.method == "POST" && req.path == "/api/tunnel/start") {
        if (!rt->tunnel || !is_direct_loopback_request(fd, req.headers)) {
            log_http_event(req.method, req.path, 403, ms_since(), "tunnel control is loopback-only");
            const std::string body = "{\"error\":\"tunnel control is only allowed from direct local loopback (127.0.0.1)\"}";
            send_http_response(fd, 403, "Forbidden", "application/json", body.data(), body.size());
            return;
        }
        std::string custom_pw;
        if (!req.body.empty()) {
            yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
            if (!doc) {
                const std::string body = "{\"error\":\"invalid JSON\"}";
                send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
                return;
            }
            custom_pw = trim_ascii(json_get_str(yyjson_doc_get_root(doc), "password"));
            yyjson_doc_free(doc);
            if (!custom_pw.empty() && (custom_pw.size() < 8 || custom_pw.size() > 128)) {
                const std::string body = "{\"error\":\"password must be 8..128 characters\"}";
                send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
                return;
            }
        }
        // Serialize entire tunnel credential + process + rollback transition atomically (P0-1).
        std::lock_guard<std::mutex> tx_lk(rt->tunnel_tx_mutex);
        std::string disclosed_pw;
        std::string sess_tok;
        bool newly_generated = false;
        bool auth_auto = false;
        {
            std::lock_guard<std::mutex> alk(rt->auth_mutex);
            if (rt->runtime_api_key.empty()) {
                rt->runtime_api_key = custom_pw.empty() ? generate_random_password(24) : custom_pw;
                rt->session_token = generate_session_token();
                rt->api_key_auto_generated = true;
                rt->auth_generation.fetch_add(1, std::memory_order_acq_rel);
                newly_generated = true;
                disclosed_pw = rt->runtime_api_key;
            } else if (rt->session_token.empty()) {
                rt->session_token = generate_session_token();
            }
            // Never disclose pre-configured SAY_A_API_KEY in response JSON (P1-4).
            sess_tok = rt->session_token;
            auth_auto = rt->api_key_auto_generated;
        }
        rt->tunnel_active_flag.store(true, std::memory_order_relaxed);

        const bool started = rt->tunnel->start(rt->opts.cloudflared_bin, rt->opts.port);
        if (!started) {
            const TunnelSnapshot tsnap = rt->tunnel->get_snapshot();
            rt->tunnel_active_flag.store(rt->opts.cloudflare_tunnel, std::memory_order_relaxed);
            if (newly_generated) {
                std::lock_guard<std::mutex> alk(rt->auth_mutex);
                rt->runtime_api_key.clear();
                rt->session_token.clear();
                rt->api_key_auto_generated = false;
                rt->auth_generation.fetch_add(1, std::memory_order_acq_rel);
            }
            log_http_event(req.method, req.path, 400, ms_since(), tsnap.error);
            const std::string body = "{\"error\":\"" + json_escape(tsnap.error.empty() ? "failed to launch cloudflared" : tsnap.error) +
                                     "\",\"code\":\"cloudflared_launch_failed\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
            return;
        }
        if (newly_generated) {
#ifdef _WIN32
            const bool stdout_is_tty = (_isatty(_fileno(stdout)) != 0);
#else
            const bool stdout_is_tty = (::isatty(STDOUT_FILENO) != 0);
#endif
            if (stdout_is_tty && custom_pw.empty()) {
                std::cout << "[Cloudflare] Quick Tunnel started from Server Console | Auto-generated access password: "
                          << disclosed_pw << "\n" << std::flush;
            } else {
                std::cout << "[Cloudflare] Quick Tunnel started from Server Console (temporary password active; suppressed on non-TTY log)\n"
                          << std::flush;
            }
        } else {
            std::cout << "[Cloudflare] Quick Tunnel started from Server Console (using configured API key)\n" << std::flush;
        }
        const TunnelSnapshot tsnap = rt->tunnel->get_snapshot();
        std::string extra = "Cache-Control: no-store\r\nSet-Cookie: say_a_session=" + sess_tok +
                            "; Path=/; HttpOnly; SameSite=Lax\r\n";
        std::ostringstream oss;
        oss << "{\"ok\":true,\"enabled\":" << (tsnap.enabled ? "true" : "false")
            << ",\"status\":\"" << json_escape(tsnap.status) << "\""
            << ",\"url\":\"" << json_escape(tsnap.url) << "\""
            << ",\"password\":\"" << json_escape(disclosed_pw) << "\""
            << ",\"auth_auto\":" << (auth_auto ? "true" : "false") << "}";
        const std::string body = oss.str();
        log_http_event(req.method, req.path, 200, ms_since(), "tunnel started");
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size(), extra);
        return;
    }

    if (req.method == "POST" && req.path == "/api/tunnel/stop") {
        if (!rt->tunnel || !is_direct_loopback_request(fd, req.headers)) {
            log_http_event(req.method, req.path, 403, ms_since(), "tunnel control is loopback-only");
            const std::string body = "{\"error\":\"tunnel control is only allowed from direct local loopback (127.0.0.1)\"}";
            send_http_response(fd, 403, "Forbidden", "application/json", body.data(), body.size());
            return;
        }
        // Serialize stop + credential restoration under tunnel_tx_mutex (P0-1).
        std::lock_guard<std::mutex> tx_lk(rt->tunnel_tx_mutex);
        rt->tunnel->stop();
        rt->tunnel_active_flag.store(false, std::memory_order_relaxed);
        bool restored = false;
        {
            std::lock_guard<std::mutex> alk(rt->auth_mutex);
            if (rt->api_key_auto_generated) {
                rt->runtime_api_key.clear();
                rt->session_token.clear();
                rt->api_key_auto_generated = false;
                rt->auth_generation.fetch_add(1, std::memory_order_acq_rel);
                restored = true;
            }
        }
        std::cout << "[Cloudflare] Quick Tunnel stopped from Server Console"
                  << (restored ? " (restored local unauthenticated mode)" : "") << "\n" << std::flush;
        const std::string body = std::string("{\"ok\":true,\"enabled\":false,\"status\":\"off\",\"auth_restored\":") +
                                 (restored ? "true" : "false") + "}";
        log_http_event(req.method, req.path, 200, ms_since(), "tunnel stopped");
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        return;
    }

    if (req.method == "POST" && req.path == "/api/model/switch") {
        handle_model_switch(fd, req, rt);
        return;
    }

    if (req.method == "POST" && req.path == "/api/device/switch") {
        handle_device_switch(fd, req, rt);
        return;
    }

    if (req.method == "POST" && req.path == "/api/vram/cap") {
        handle_vram_cap_reload(fd, req, rt);
        return;
    }

    if (req.method == "POST" && req.path == "/api/security/ip-whitelist") {
        if (!is_direct_loopback_request(fd, req.headers)) {
            log_http_event(req.method, req.path, 403, ms_since(), "ip whitelist control is loopback-only");
            const std::string body = "{\"error\":\"IP whitelist control is only allowed from direct local loopback (127.0.0.1)\"}";
            send_http_response(fd, 403, "Forbidden", "application/json", body.data(), body.size());
            return;
        }
        if (req.body.size() > 65536u) {
            const std::string body = "{\"error\":\"IP whitelist payload too large\"}";
            send_http_response(fd, 413, "Payload Too Large", "application/json", body.data(), body.size());
            return;
        }
        yyjson_doc* doc = yyjson_read(req.body.data(), req.body.size(), 0);
        if (!doc || !yyjson_is_obj(yyjson_doc_get_root(doc))) {
            if (doc) yyjson_doc_free(doc);
            const std::string body = "{\"error\":\"invalid JSON\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
            return;
        }
        yyjson_val* root = yyjson_doc_get_root(doc);
        yyjson_val* en_v = yyjson_obj_get(root, "enabled");
        yyjson_val* ips_v = yyjson_obj_get(root, "ips");
        bool has_enabled = (en_v && yyjson_is_bool(en_v));
        bool new_enabled = has_enabled ? yyjson_get_bool(en_v) : false;
        bool has_ips = (ips_v != nullptr);
        std::vector<IpAllowRule> parsed_rules;
        std::string parse_err;
        if (has_ips) {
            try {
                if (yyjson_is_str(ips_v)) {
                    const char* s = yyjson_get_str(ips_v);
                    parsed_rules = parse_ip_allowlist_lines(s ? std::string(s, yyjson_get_len(ips_v)) : std::string());
                } else if (yyjson_is_arr(ips_v)) {
                    std::vector<std::string> arr;
                    size_t idx = 0, max = 0;
                    yyjson_val* item = nullptr;
                    yyjson_arr_foreach(ips_v, idx, max, item) {
                        if (!yyjson_is_str(item)) {
                            throw std::runtime_error("ips array entries must be strings");
                        }
                        arr.emplace_back(yyjson_get_str(item), yyjson_get_len(item));
                    }
                    parsed_rules = parse_ip_allowlist(arr);
                } else {
                    parse_err = "'ips' must be a newline-separated string or array of strings";
                }
            } catch (const std::exception& ex) {
                parse_err = ex.what();
            }
        }
        yyjson_doc_free(doc);

        if (!has_enabled && !has_ips) {
            const std::string body = "{\"error\":\"request must include 'enabled' and/or 'ips'\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
            return;
        }
        if (!parse_err.empty()) {
            log_http_event(req.method, req.path, 400, ms_since(), parse_err);
            const std::string body = "{\"error\":\"" + json_escape(parse_err) + "\"}";
            send_http_response(fd, 400, "Bad Request", "application/json", body.data(), body.size());
            return;
        }

        bool final_enabled = false;
        std::vector<std::string> final_ips;
        {
            std::lock_guard<std::mutex> wlk(rt->ip_allowlist_mutex);
            if (has_ips) rt->ip_allowlist = std::move(parsed_rules);
            if (has_enabled) rt->ip_whitelist_enabled = new_enabled;
            final_enabled = rt->ip_whitelist_enabled;
            final_ips.reserve(rt->ip_allowlist.size());
            for (const auto& r : rt->ip_allowlist) final_ips.push_back(r.raw);
        }
        std::cout << "[Security] IP whitelist " << (final_enabled ? "ENABLED" : "DISABLED")
                  << " (" << final_ips.size() << " rule(s) + server IPs auto-allowed)\n" << std::flush;
        std::ostringstream oss;
        oss << "{\"ok\":true,\"enabled\":" << (final_enabled ? "true" : "false")
            << ",\"count\":" << final_ips.size()
            << ",\"ips\":[";
        for (size_t i = 0; i < final_ips.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape(final_ips[i]) << "\"";
        }
        oss << "],\"auto_ips\":[";
        for (size_t i = 0; i < rt->server_self_ip_display.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape(rt->server_self_ip_display[i]) << "\"";
        }
        oss << "]}";
        const std::string body = oss.str();
        log_http_event(req.method, req.path, 200, ms_since(),
                       std::string("enabled=") + (final_enabled ? "true" : "false") +
                       " rules=" + std::to_string(final_ips.size()));
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        return;
    }

    if (req.method == "POST" && req.path == "/api/cache/clear") {
        FifoGenGate::Lease lease = rt->gen_gate.acquire(std::chrono::seconds(15), fd);
        if (!lease.acquired()) {
            send_gate_error(fd, lease, &req);
            return;
        }
        const size_t freed_bytes = rt->clear_all_caches_locked();
        const HostMemoryInfo hmem = query_host_memory();
        const double freed_mb = static_cast<double>(freed_bytes) / (1024.0 * 1024.0);
        const double proc_ram_gib = static_cast<double>(hmem.process_rss_bytes) / (1024.0 * 1024.0 * 1024.0);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"ok\":true,\"freed_cache_mb\":" << freed_mb
            << ",\"cache_ram_mb\":0.00,\"cache_entries\":0"
            << ",\"process_ram_gib\":" << proc_ram_gib << "}";
        const std::string body = oss.str();
        log_http_event(req.method, req.path, 200, ms_since(),
                       "freed_cache_mb=" + std::to_string(static_cast<int>(freed_mb + 0.5)));
        send_http_response(fd, 200, "OK", "application/json; charset=utf-8", body.data(), body.size());
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/tts" || req.path == "/v1/audio/speech")) {
        handle_tts_single(fd, req, rt);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/tts/batch") {
        handle_tts_batch(fd, req, rt);
        return;
    }

    if (req.method == "POST" && req.path == "/api/stream") {
        handle_stream_request(fd, req, rt);
        return;
    }

    log_http_event(req.method, req.path, 404, ms_since(), "not found");
    const std::string body = "{\"error\":\"not found\"}";
    send_http_response(fd, 404, "Not Found", "application/json", body.data(), body.size());
}

} // namespace say_a::fitq2::server_internal
