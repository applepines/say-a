// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace say_a::fitq2::server_internal {

void handle_stream_request(SockFd fd, const HttpRequest& req, ServerRuntime* rt) {
    SynthesisSpec spec;
    try {
        spec = parse_synthesis_spec(req, /*allow_openai_fields=*/false);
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

    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/octet-stream\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Connection: close\r\n\r\n";
    if (!send_all(fd, hdr.data(), hdr.size())) return;

    auto send_json = [&](char tag, const std::string& j) -> bool {
        return send_stream_packet(fd, tag, j.data(), static_cast<uint32_t>(j.size()));
    };

    try {
        const auto t_req0 = Clock::now();
        const int32_t seed = resolve_seed(spec.sampling.seed_raw);

        // Emit scoped request_id immediately so client Stop cancels ONLY its own active request (P1-12).
        if (!send_json('J', "{\"stage\":\"accepted\",\"request_id\":" + std::to_string(req_guard.id) +
                            ",\"seed\":" + std::to_string(seed) + "}")) {
            return;
        }

        {
            bool need_load = false;
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                std::error_code ec1, ec2;
                const auto cur_c = std::filesystem::weakly_canonical(
                    rt->active_ckpt_dir.empty() ? rt->opts.ckpt_dir : rt->active_ckpt_dir, ec1);
                const auto tgt_c = std::filesystem::weakly_canonical(target_model.path, ec2);
                const bool same = (ec1 ? rt->active_ckpt_dir : cur_c) == (ec2 ? target_model.path : tgt_c);
                need_load = (!rt->info.loaded || !same || !rt->dec_codec.has_decoder());
            }
            if (need_load) {
                if (!send_json('J', "{\"stage\":\"switching_model\",\"model\":\"" + json_escape(target_model.id) +
                                    "\",\"request_id\":" + std::to_string(req_guard.id) +
                                    ",\"seed\":" + std::to_string(seed) + "}")) {
                    return;
                }
            }
            (void)load_or_switch_model_locked(rt, target_model);
        }

        // Enforce checkpoint codebook count == native codec codebook count (P0-05).
        validate_checkpoint_codec_compat(rt->cfg);

        if (is_request_cancelled(rt, req_guard.id) || is_socket_disconnected(fd)) {
            send_json('D', "{\"stage\":\"done\",\"cancelled\":true,\"hit_eos\":false,\"frames\":0,\"sem_frames\":0,\"turns\":0,\"planned_takes\":0,\"completed_takes\":0,\"empty_takes\":0,\"audio_s\":0,\"audio_sec\":0,\"total_s\":0,\"total_sec\":0,\"prefill_ms\":0,\"decode_ms\":0,\"ms_per_frame\":0,\"realtime_x\":0,\"dac_ms\":0,\"e2e_x\":0,\"lru_hit_pct\":-1,\"cuda_graph\":false,\"seed\":" + std::to_string(seed) + "}");
            send_all(fd, "0\r\n\r\n", 5);
            return;
        }

        const ScriptPlan plan = plan_dialogue_takes(spec.text, 700, server_limits::kMaxTakesPerRequest);
        const size_t n_takes = plan.takes.size();
        const bool multi_turn = (n_takes > 1);

        std::vector<ReferenceTurn> ref_turns;
        bool ref_cancelled = false;
        if (!spec.refs.empty()) {
            if (!send_json('J', "{\"stage\":\"encoding_ref\",\"seed\":" + std::to_string(seed) + "}")) return;
            ref_turns = encode_ref_inputs(spec.refs, rt, &plan, req_guard.id, fd, &ref_cancelled);
        }
        if (ref_cancelled || is_request_cancelled(rt, req_guard.id) || is_socket_disconnected(fd)) {
            if (!is_socket_disconnected(fd)) {
                send_json('D', "{\"stage\":\"done\",\"cancelled\":true,\"hit_eos\":false,\"frames\":0,\"sem_frames\":0,\"turns\":" + std::to_string(n_takes) + ",\"planned_takes\":" + std::to_string(n_takes) + ",\"completed_takes\":0,\"empty_takes\":0,\"audio_s\":0,\"audio_sec\":0,\"total_s\":0,\"total_sec\":0,\"prefill_ms\":0,\"decode_ms\":0,\"ms_per_frame\":0,\"realtime_x\":0,\"dac_ms\":0,\"e2e_x\":0,\"lru_hit_pct\":-1,\"cuda_graph\":false,\"seed\":" + std::to_string(seed) + "}");
                send_all(fd, "0\r\n\r\n", 5);
            }
            return;
        }

        const int emit_chunk = std::clamp(rt->opts.dac_chunk_frames, 8, 16);
        constexpr int num_cb = kCodecNumCodebooks;

        double total_dac_ms = 0.0;
        double total_prefill_ms = 0.0;
        double total_decode_ms = 0.0;
        int total_gen_frames = 0;
        int total_sem_frames = 0;
        size_t completed_takes = 0;
        size_t empty_takes = 0;
        size_t total_audio_samples = 0;
        int chunk_idx = 0;
        uint64_t total_lru_hits = 0;
        uint64_t total_lru_misses = 0;
        bool all_hit_eos = true;
        bool used_cuda_graph_any = false;
        bool stream_broken = false;
        bool user_cancelled = false;
        double first_chunk_prefill_ms = -1.0;

        struct StreamSpeakerSegment {
            uint32_t take = 0;
            int speaker_id = 0;
            uint64_t start_sample = 0;
            uint64_t end_sample = 0;
        };
        std::vector<StreamSpeakerSegment> speaker_segments;

        std::unordered_map<int, HistoryTurn> auto_spk_history;
        constexpr size_t kBytesPerCodecFrame = static_cast<size_t>(kCodecHopLength) * sizeof(int16_t);

        for (size_t ti = 0; ti < n_takes; ++ti) {
            if (stream_broken || user_cancelled || is_request_cancelled(rt, req_guard.id)) {
                user_cancelled = user_cancelled || is_request_cancelled(rt, req_guard.id);
                break;
            }
            const uint64_t take_start_sample = static_cast<uint64_t>(total_audio_samples);
            bool sent_take_start = false;
            const int remaining_total_frames = server_limits::kMaxTotalFramesPerRequest - total_gen_frames;
            if (remaining_total_frames < server_limits::kMinMaxFrames) {
                all_hit_eos = false;
                break;
            }
            const size_t cur_pcm_bytes = total_audio_samples * sizeof(int16_t);
            const size_t pause_bytes =
                (total_audio_samples > 0 ? static_cast<size_t>(kInterTurnPauseSamples) * sizeof(int16_t) : 0u);
            if (cur_pcm_bytes + pause_bytes >= server_limits::kMaxSingleAudioBytes) {
                throw std::invalid_argument("request exceeded maximum cumulative audio output budget");
            }
            const size_t rem_pcm_bytes = server_limits::kMaxSingleAudioBytes - cur_pcm_bytes - pause_bytes;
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

            const int32_t turn_seed = static_cast<int32_t>(
                (static_cast<uint32_t>(seed) + static_cast<uint32_t>(ti)) & 0x7FFFFFFFu);
            std::ostringstream pf;
            pf << "{\"stage\":\"prefill\",\"prompt_rows\":" << prompt.rows
               << ",\"seed\":" << seed;
            if (multi_turn) {
                pf << ",\"turn\":" << (ti + 1)
                   << ",\"turns\":" << n_takes
                   << ",\"speaker\":" << tk.speaker_id;
            }
            pf << "}";
            if (!send_json('J', pf.str())) {
                stream_broken = true;
                break;
            }

            SamplingOptions turn_sampling = spec.sampling;
            const int turn_cap = compute_turn_max_frames(tk.text, spec.sampling.max_frames, multi_turn);
            turn_sampling.max_frames = std::min({turn_cap, remaining_total_frames, max_frames_by_pcm});
            DecodeOptions dec_opts = make_decode_options(rt, prompt.rows, turn_sampling, turn_seed);

            rt->dec_codec.begin_decode_stream(emit_chunk);

            std::array<std::vector<int32_t>, kCodecNumCodebooks> pending_codes;
            // Holdback tail buffer guarantees click-free fade-out even on exact chunk boundaries (P1-10).
            const bool need_turn_fade_out = (multi_turn && ti + 1 < n_takes);
            std::vector<int16_t> fade_holdback;
            int turn_chunk_idx = 0;
            int producer_chunks_enqueued = 0;
            int turn_sem_frames = 0;
            bool turn_sent_audio = false;
            std::atomic<bool> dac_abort{false};
            std::atomic<bool> dac_cancelled{false};
            std::atomic<bool> dac_stream_broken{false};

            auto emit_pcm_and_metric = [&](const std::vector<int16_t>& pcm, double elapsed_dec_ms, int turn_steps_so_far) -> bool {
                if (pcm.empty()) return true;
                if (is_request_cancelled(rt, req_guard.id)) {
                    dac_cancelled.store(true, std::memory_order_release);
                    return false;
                }
                if ((total_audio_samples + pcm.size()) * sizeof(int16_t) > server_limits::kMaxSingleAudioBytes) {
                    throw std::invalid_argument("request exceeded maximum cumulative audio output budget");
                }
                if (!sent_take_start) {
                    sent_take_start = true;
                    std::ostringstream tsj;
                    tsj << "{\"stage\":\"take_start\",\"take\":" << ti
                        << ",\"speaker_id\":" << tk.speaker_id
                        << ",\"start_sample\":" << take_start_sample << "}";
                    if (!send_json('J', tsj.str())) {
                        dac_stream_broken.store(true, std::memory_order_release);
                        return false;
                    }
                }
                if (!send_stream_packet(fd, 'P', pcm.data(), static_cast<uint32_t>(pcm.size() * sizeof(int16_t)))) {
                    dac_stream_broken.store(true, std::memory_order_release);
                    return false;
                }
                total_audio_samples += pcm.size();
                turn_sent_audio = true;

                const double ms_f = (turn_steps_so_far > 0) ? (elapsed_dec_ms / turn_steps_so_far) : 0.0;
                const double rtx = (ms_f > 1e-6) ? (kCodecFrameMs / ms_f) : 0.0;
                std::ostringstream js;
                js << std::fixed << std::setprecision(2)
                   << "{\"stage\":\"chunk\",\"chunk_idx\":" << chunk_idx
                   << ",\"ms_per_frame\":" << ms_f
                   << ",\"realtime_x\":" << rtx;
                if (first_chunk_prefill_ms >= 0.0) {
                    js << ",\"prefill_ms\":" << first_chunk_prefill_ms;
                }
                if (multi_turn) {
                    js << ",\"turn\":" << (ti + 1)
                       << ",\"turns\":" << n_takes
                       << ",\"speaker\":" << tk.speaker_id;
                }
                js << "}";
                if (!send_json('J', js.str())) {
                    dac_stream_broken.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };

            struct PendingDacJob {
                std::vector<int32_t> flat;
                int n_take = 0;
                double elapsed_dec_ms = 0.0;
                int turn_steps_so_far = 0;
            };

            auto run_dac_job = [&](const PendingDacJob& job) -> bool {
                if (job.n_take <= 0) return true;
                if (is_request_cancelled(rt, req_guard.id)) {
                    dac_cancelled.store(true, std::memory_order_release);
                    fade_holdback.clear();
                    return false;
                }
                DecodedAudio audio = rt->dec_codec.decode_stream_chunk(job.flat.data(), num_cb, job.n_take);
                total_dac_ms += audio.decode_ms;
                // Re-check cancellation immediately after DAC decode before emitting PCM or updating holdback (P1-11).
                if (is_request_cancelled(rt, req_guard.id)) {
                    dac_cancelled.store(true, std::memory_order_release);
                    fade_holdback.clear();
                    return false;
                }
                total_sem_frames += job.n_take;
                turn_sem_frames += job.n_take;
                ++chunk_idx;
                ++turn_chunk_idx;

                std::vector<int16_t> pcm16;
                pcm16.reserve(fade_holdback.size() + audio.samples.size());
                if (!fade_holdback.empty()) {
                    pcm16.insert(pcm16.end(), fade_holdback.begin(), fade_holdback.end());
                    fade_holdback.clear();
                }
                const size_t new_off = pcm16.size();
                pcm16.resize(new_off + audio.samples.size());
                for (size_t i = 0; i < audio.samples.size(); ++i) {
                    float v = std::clamp(audio.samples[i], -1.0f, 1.0f);
                    pcm16[new_off + i] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
                }
                if (multi_turn && ti > 0 && turn_chunk_idx == 1) {
                    apply_edge_fade_pcm16(pcm16, /*fade_in=*/true, /*fade_out=*/false);
                }
                if (need_turn_fade_out && pcm16.size() > static_cast<size_t>(kTurnEdgeFadeSamples)) {
                    const size_t keep = static_cast<size_t>(kTurnEdgeFadeSamples);
                    fade_holdback.assign(pcm16.end() - static_cast<std::ptrdiff_t>(keep), pcm16.end());
                    pcm16.resize(pcm16.size() - keep);
                } else if (need_turn_fade_out) {
                    fade_holdback = std::move(pcm16);
                    return true;
                }
                return emit_pcm_and_metric(pcm16, job.elapsed_dec_ms, job.turn_steps_so_far);
            };

            // When DAC runs on CPU, decode & stream chunks asynchronously on a dedicated thread so
            // GPU LLM generation never stalls waiting for CPU DAC (~700 ms/chunk overlap!).
            const bool async_cpu_dac = !rt->dec_codec.using_cuda();
            std::mutex dac_mtx;
            std::condition_variable dac_cv;
            std::deque<PendingDacJob> dac_queue;
            bool dac_producer_done = false;
            std::exception_ptr dac_exc = nullptr;
            std::thread dac_thread;
            auto join_dac_thread = [&](bool abort_now) {
                if (!dac_thread.joinable()) return;
                if (abort_now) {
                    dac_abort.store(true, std::memory_order_release);
                }
                {
                    std::lock_guard<std::mutex> lk(dac_mtx);
                    dac_producer_done = true;
                }
                dac_cv.notify_all();
                dac_thread.join();
            };
            if (async_cpu_dac) {
                dac_thread = std::thread([&]() {
                    for (;;) {
                        PendingDacJob job;
                        {
                            std::unique_lock<std::mutex> lk(dac_mtx);
                            dac_cv.wait(lk, [&]() {
                                return !dac_queue.empty() || dac_producer_done ||
                                       dac_abort.load(std::memory_order_acquire);
                            });
                            if (dac_abort.load(std::memory_order_acquire)) break;
                            if (dac_queue.empty()) {
                                if (dac_producer_done) break;
                                continue;
                            }
                            job = std::move(dac_queue.front());
                            dac_queue.pop_front();
                        }
                        try {
                            if (!run_dac_job(job)) {
                                dac_abort.store(true, std::memory_order_release);
                                break;
                            }
                        } catch (...) {
                            {
                                std::lock_guard<std::mutex> lk(dac_mtx);
                                if (!dac_exc) dac_exc = std::current_exception();
                            }
                            dac_abort.store(true, std::memory_order_release);
                            break;
                        }
                    }
                });
            }

            auto flush_dac_chunk = [&](int n_take, double elapsed_dec_ms, int turn_steps_so_far) -> bool {
                if (n_take <= 0) return true;
                if (dac_abort.load(std::memory_order_acquire)) return false;
                if (is_request_cancelled(rt, req_guard.id)) {
                    user_cancelled = true;
                    dac_abort.store(true, std::memory_order_release);
                    return false;
                }
                PendingDacJob job;
                job.flat.resize(static_cast<size_t>(num_cb) * n_take);
                for (int cb = 0; cb < num_cb; ++cb) {
                    std::memcpy(job.flat.data() + static_cast<size_t>(cb) * n_take,
                                pending_codes[static_cast<size_t>(cb)].data(),
                                static_cast<size_t>(n_take) * sizeof(int32_t));
                    pending_codes[static_cast<size_t>(cb)].erase(
                        pending_codes[static_cast<size_t>(cb)].begin(),
                        pending_codes[static_cast<size_t>(cb)].begin() + n_take);
                }
                job.n_take = n_take;
                job.elapsed_dec_ms = elapsed_dec_ms;
                job.turn_steps_so_far = turn_steps_so_far;
                ++producer_chunks_enqueued;
                if (async_cpu_dac) {
                    {
                        std::lock_guard<std::mutex> lk(dac_mtx);
                        dac_queue.push_back(std::move(job));
                    }
                    dac_cv.notify_one();
                    return true;
                }
                return run_dac_job(job);
            };

            int turn_steps_seen = 0;
            GenerateResult gen;
            try {
                gen = rt->engine->generate(
                    prompt.data.data(),
                    prompt.rows,
                    dec_opts,
                    [&](const int64_t* rows, int n_rows, int cols, double elapsed_dec_ms) -> bool {
                        if (dac_abort.load(std::memory_order_acquire)) return false;
                        if (is_request_cancelled(rt, req_guard.id)) {
                            user_cancelled = true;
                            dac_abort.store(true, std::memory_order_release);
                            return false;
                        }
                        if (first_chunk_prefill_ms < 0.0) {
                            first_chunk_prefill_ms = std::max(
                                0.0,
                                std::chrono::duration<double, std::milli>(Clock::now() - t_req0).count() - elapsed_dec_ms);
                        }
                        turn_steps_seen += n_rows;
                        for (int r = 0; r < n_rows; ++r) {
                            const int64_t tok = rows[static_cast<size_t>(r) * cols];
                            if (tok >= rt->cfg.semantic_start_token_id && tok <= rt->cfg.semantic_end_token_id) {
                                for (int cb = 0; cb < num_cb; ++cb) {
                                    pending_codes[static_cast<size_t>(cb)].push_back(
                                        static_cast<int32_t>(rows[static_cast<size_t>(r) * cols + 1 + cb]));
                                }
                            }
                        }
                        const int thresh = (producer_chunks_enqueued == 0) ? std::min(8, emit_chunk) : emit_chunk;
                        while (static_cast<int>(pending_codes[0].size()) >= thresh) {
                            const int take = (producer_chunks_enqueued == 0) ? thresh : emit_chunk;
                            if (!flush_dac_chunk(take, elapsed_dec_ms, turn_steps_seen)) return false;
                            if (is_request_cancelled(rt, req_guard.id)) {
                                user_cancelled = true;
                                dac_abort.store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        return true;
                    },
                    prompt.sys_prefix_len
                );
                // Do NOT flush pending codes or tail audio after user cancellation (P1-11).
                if (!dac_abort.load(std::memory_order_acquire) && !stream_broken && !user_cancelled &&
                    !is_request_cancelled(rt, req_guard.id)) {
                    while (!pending_codes[0].empty()) {
                        if (dac_abort.load(std::memory_order_acquire) || is_request_cancelled(rt, req_guard.id)) {
                            user_cancelled = true;
                            break;
                        }
                        const int take = std::min<int>(emit_chunk, static_cast<int>(pending_codes[0].size()));
                        if (!flush_dac_chunk(take, gen.decode_ms, std::max(1, gen.num_frames))) break;
                    }
                }
                const bool abort_drain = user_cancelled || is_request_cancelled(rt, req_guard.id) ||
                                         dac_abort.load(std::memory_order_acquire);
                join_dac_thread(abort_drain);
                if (dac_exc) std::rethrow_exception(dac_exc);
                if (dac_cancelled.load(std::memory_order_acquire)) user_cancelled = true;
                if (dac_stream_broken.load(std::memory_order_acquire)) stream_broken = true;
                if (is_request_cancelled(rt, req_guard.id)) {
                    user_cancelled = true;
                    fade_holdback.clear();
                }
                if (!stream_broken && !user_cancelled && !fade_holdback.empty()) {
                    apply_edge_fade_pcm16(fade_holdback, /*fade_in=*/false, /*fade_out=*/true);
                    if (!emit_pcm_and_metric(fade_holdback, gen.decode_ms, std::max(1, gen.num_frames))) {
                        if (dac_cancelled.load(std::memory_order_acquire)) user_cancelled = true;
                        if (dac_stream_broken.load(std::memory_order_acquire)) stream_broken = true;
                    }
                    fade_holdback.clear();
                }
            } catch (...) {
                join_dac_thread(/*abort_now=*/true);
                rt->dec_codec.end_decode_stream();
                refresh_dac_snapshot(rt);
                throw;
            }
            rt->dec_codec.end_decode_stream();
            refresh_dac_snapshot(rt);

            total_gen_frames += gen.num_frames;
            total_prefill_ms += gen.prefill_ms;
            total_decode_ms += gen.decode_ms;
            total_lru_hits += gen.lru_hits;
            total_lru_misses += gen.lru_misses;
            all_hit_eos = all_hit_eos && gen.hit_eos;
            used_cuda_graph_any = used_cuda_graph_any || gen.used_cuda_graph;

            if (is_request_cancelled(rt, req_guard.id)) {
                user_cancelled = true;
            }
            if (!user_cancelled && !stream_broken) {
                if (turn_sem_frames > 0) {
                    completed_takes += 1;
                    if (total_audio_samples > take_start_sample) {
                        speaker_segments.push_back(StreamSpeakerSegment{
                            static_cast<uint32_t>(ti),
                            tk.speaker_id,
                            take_start_sample,
                            static_cast<uint64_t>(total_audio_samples)
                        });
                    }
                } else {
                    empty_takes += 1;
                    all_hit_eos = false;
                }
            }

            // Commit auto-voice history ONLY after confirming valid semantic audio (P1-09).
            if (plan.is_structured && !has_refs && !user_cancelled && !stream_broken) {
                commit_auto_speaker_history(auto_spk_history, tk.speaker_id, tk.text, gen, turn_sem_frames);
            }

            if (multi_turn && ti + 1 < n_takes && turn_sent_audio &&
                !stream_broken && !user_cancelled && !is_request_cancelled(rt, req_guard.id)) {
                static const std::vector<int16_t> kPausePcm(static_cast<size_t>(kInterTurnPauseSamples), int16_t{0});
                if ((total_audio_samples + kPausePcm.size()) * sizeof(int16_t) > server_limits::kMaxSingleAudioBytes) {
                    throw std::invalid_argument("request exceeded maximum cumulative audio output budget");
                }
                if (!send_stream_packet(
                        fd, 'P', kPausePcm.data(),
                        static_cast<uint32_t>(kPausePcm.size() * sizeof(int16_t)))) {
                    stream_broken = true;
                    break;
                }
                total_audio_samples += kPausePcm.size();
            }
        }

        // Release GPU execution gate before finalizing response packet.
        lease.release();

        if (!stream_broken) {
            // Emit explicit error packet if non-cancelled synthesis produced 0 semantic frames (P1-09).
            if (!user_cancelled && total_sem_frames == 0) {
                throw std::runtime_error("Model generated 0 semantic audio frames");
            }
            const double total_s = std::chrono::duration<double>(Clock::now() - t_req0).count();
            const double audio_s = static_cast<double>(total_audio_samples) /
                                   static_cast<double>(kCodecSampleRate);
            const double e2e_x = (total_s > 1e-6) ? (audio_s / total_s) : 0.0;
            const double overall_ms_f = (total_gen_frames > 0) ? (total_decode_ms / static_cast<double>(total_gen_frames)) : 0.0;
            const double overall_rtx = (overall_ms_f > 1e-6) ? (kCodecFrameMs / overall_ms_f) : 0.0;
            const uint64_t lru_tot = total_lru_hits + total_lru_misses;
            const double lru_pct = (lru_tot > 0)
                                       ? (100.0 * static_cast<double>(total_lru_hits) / static_cast<double>(lru_tot))
                                       : -1.0;

            std::ostringstream done;
            done << std::fixed << std::setprecision(2)
                 << "{\"stage\":\"done\",\"cancelled\":" << (user_cancelled ? "true" : "false")
                 << ",\"hit_eos\":" << (all_hit_eos ? "true" : "false")
                 << ",\"frames\":" << total_gen_frames
                 << ",\"sem_frames\":" << total_sem_frames
                 << ",\"turns\":" << n_takes
                 << ",\"planned_takes\":" << n_takes
                 << ",\"completed_takes\":" << completed_takes
                 << ",\"empty_takes\":" << empty_takes
                 << ",\"sample_rate\":" << kCodecSampleRate
                 << ",\"total_samples\":" << total_audio_samples
                 << ",\"audio_s\":" << audio_s
                 << ",\"total_s\":" << total_s
                 << ",\"cuda_graph\":" << (used_cuda_graph_any ? "true" : "false")
                 << ",\"audio_sec\":" << audio_s
                 << ",\"prefill_ms\":" << total_prefill_ms
                 << ",\"decode_ms\":" << total_decode_ms
                 << ",\"ms_per_frame\":" << overall_ms_f
                 << ",\"realtime_x\":" << overall_rtx
                 << ",\"dac_ms\":" << total_dac_ms
                 << ",\"total_sec\":" << total_s
                 << ",\"e2e_x\":" << e2e_x
                 << ",\"lru_hit_pct\":" << lru_pct
                 << ",\"seed\":" << seed
                 << ",\"speaker_segments\":[";
            for (size_t gi = 0; gi < speaker_segments.size(); ++gi) {
                const auto& sg = speaker_segments[gi];
                if (gi > 0) done << ",";
                done << "{\"take\":" << sg.take
                     << ",\"speaker_id\":" << sg.speaker_id
                     << ",\"start_sample\":" << sg.start_sample
                     << ",\"end_sample\":" << sg.end_sample << "}";
            }
            done << "]}";
            send_json('D', done.str());
            send_all(fd, "0\r\n\r\n", 5);
            std::ostringstream ldet;
            ldet << std::fixed << std::setprecision(2)
                 << "audio=" << audio_s << "s rtx=" << overall_rtx
                 << "x turns=" << n_takes
                 << " hit_eos=" << (all_hit_eos ? "true" : "false")
                 << " cancelled=" << (user_cancelled ? "true" : "false")
                 << " wait_ms=" << lease.wait_ms;
            log_http_event(req.method, req.path, 200, total_s * 1000.0, ldet.str());
        } else {
            const double total_s = std::chrono::duration<double>(Clock::now() - t_req0).count();
            log_http_event(req.method, req.path, 499, total_s * 1000.0, "client disconnected mid-stream");
        }
    } catch (const std::invalid_argument& ex) {
        log_http_event(req.method, req.path, 400, 0.0, ex.what());
        send_json('E', "{\"error\":\"" + json_escape(ex.what()) + "\"}");
        send_all(fd, "0\r\n\r\n", 5);
    } catch (const std::exception& ex) {
        log_http_event(req.method, req.path, 500, 0.0, ex.what());
        send_json('E', "{\"error\":\"internal streaming error (check server logs)\"}");
        send_all(fd, "0\r\n\r\n", 5);
    }
}

} // namespace say_a::fitq2::server_internal
