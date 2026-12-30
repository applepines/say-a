// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// M2 Full 40L Backbone + 13L Audio Tower + Single-CUDA-Graph Verification & Benchmark:
//   1. Official FP8 Teacher KL Quality Parity (c0_KL, top1, top5, tw_KL, h_gen_cos across 1,024 frames)
//   2. Eager vs Single-CUDA-Graph 100% Bit-Exact Frame Parity
//   3. Native C++ B=1 Speed Benchmark (ms/frame, RTx) & Peak VRAM

#include "say_a/config.h"
#include "say_a/cuda_utils.h"
#include "say_a/engine.h"
#include "say_a/model.h"
#include "say_a/prompt.h"
#include "say_a/safetensors.h"
#include "say_a/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace say_a::fitq2;
namespace fs = std::filesystem;

namespace {

#define CHECK_TRUE(cond, msg)                                                          \
    do {                                                                               \
        if (!(cond)) throw std::runtime_error(std::string("ASSERT FAILED: ") + (msg)); \
    } while (0)

struct KlStats {
    double kl_mean = 0.0;
    double top1 = 0.0;
    double top5 = 0.0;
};

// Computes exact mean KL(softmax(ref) || softmax(got)), top-1 and top-5 argmax agreement.
KlStats compute_kl_and_topk(const float* got, const float* ref, int rows, int V) {
    double kl_sum = 0.0;
    int top1_ok = 0;
    int top5_ok = 0;
    std::vector<double> pr(V), pg(V);

    for (int r = 0; r < rows; ++r) {
        const float* gr = got + static_cast<size_t>(r) * V;
        const float* rr = ref + static_cast<size_t>(r) * V;

        float mr = rr[0], mg = gr[0];
        int ref_argmax = 0, got_argmax = 0;
        for (int i = 0; i < V; ++i) {
            if (!std::isfinite(gr[i])) throw std::runtime_error("Non-finite logit in KL eval!");
            if (rr[i] > mr) { mr = rr[i]; ref_argmax = i; }
            if (gr[i] > mg) { mg = gr[i]; got_argmax = i; }
        }
        if (got_argmax == ref_argmax) ++top1_ok;

        // Check if ref_argmax is in top-5 of got
        int greater = 0;
        float g_at_ref = gr[ref_argmax];
        for (int i = 0; i < V; ++i) {
            if (gr[i] > g_at_ref) ++greater;
        }
        if (greater < 5) ++top5_ok;

        double zr = 0.0, zg = 0.0;
        for (int i = 0; i < V; ++i) {
            double er = std::exp(static_cast<double>(rr[i] - mr));
            double eg = std::exp(static_cast<double>(gr[i] - mg));
            pr[i] = er;
            pg[i] = eg;
            zr += er;
            zg += eg;
        }
        double log_zr = std::log(zr);
        double log_zg = std::log(zg);
        double row_kl = 0.0;
        for (int i = 0; i < V; ++i) {
            double p = pr[i] / zr;
            if (p > 1e-30) {
                double log_p = static_cast<double>(rr[i] - mr) - log_zr;
                double log_q = static_cast<double>(gr[i] - mg) - log_zg;
                row_kl += p * (log_p - log_q);
            }
        }
        kl_sum += row_kl;
    }

    KlStats st;
    st.kl_mean = kl_sum / rows;
    st.top1 = 100.0 * static_cast<double>(top1_ok) / rows;
    st.top5 = 100.0 * static_cast<double>(top5_ok) / rows;
    return st;
}

double mean_row_cosine(const float* got, const float* ref, int rows, int D) {
    double sum = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* g = got + static_cast<size_t>(r) * D;
        const float* f = ref + static_cast<size_t>(r) * D;
        double dot = 0.0, ng = 0.0, nf = 0.0;
        for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(g[d]) * f[d];
            ng += static_cast<double>(g[d]) * g[d];
            nf += static_cast<double>(f[d]) * f[d];
        }
        sum += dot / (std::sqrt(ng) * std::sqrt(nf) + 1e-30);
    }
    return sum / rows;
}

template <typename T>
std::vector<T> read_typed_view(const TensorView& tv, const char* expected_dtype, const std::string& label) {
    CHECK_TRUE(tv.dtype == expected_dtype, label + ": expected dtype " + expected_dtype + ", got " + tv.dtype);
    CHECK_TRUE((tv.nbytes % sizeof(T)) == 0, label + ": byte length not divisible by element size");
    std::vector<T> out(tv.nbytes / sizeof(T));
    if (tv.nbytes > 0) std::memcpy(out.data(), tv.data, tv.nbytes);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        fs::path ckpt_dir;
        fs::path kl_path;
        int dev_idx = -1;
        bool run_kl = true;
        bool allow_fusion = true;
        int prefill_chunk = 64;
        int bench_frames = 128;

        if (const char* m = std::getenv("SAY_A_TEST_MODEL")) {
            if (*m) ckpt_dir = fs::path(m);
        }
        if (const char* k = std::getenv("SAY_A_TEST_KL_REF")) {
            if (*k) kl_path = fs::path(k);
        } else if (const char* gd = std::getenv("SAY_A_TEST_GOLDEN_DIR")) {
            if (*gd) kl_path = fs::path(gd) / "drama3_fp8_teacher_kl_ref.safetensors";
        }
        if (const char* dv = std::getenv("SAY_A_TEST_DEVICE")) {
            if (*dv) dev_idx = std::stoi(dv);
        }

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) ckpt_dir = argv[++i];
            else if (a == "--kl-ref" && i + 1 < argc) kl_path = argv[++i];
            else if (a == "--device" && i + 1 < argc) dev_idx = std::stoi(argv[++i]);
            else if (a == "--no-kl") run_kl = false;
            else if (a == "--no-fuse") allow_fusion = false;
            else if (a == "--chunk" && i + 1 < argc) prefill_chunk = std::stoi(argv[++i]);
            else if (a == "--frames" && i + 1 < argc) bench_frames = std::stoi(argv[++i]);
        }

        if (ckpt_dir.empty() || !fs::exists(normalize_win32_long_path(ckpt_dir))) {
            std::cout << "Skipping M2 engine benchmark & KL test (pass --model <dir> or set SAY_A_TEST_MODEL)\n";
            return 0;
        }

        GpuProbeResult probe = probe_all_gpus();
        CHECK_TRUE(probe.status == ProbeStatus::Ready, "CUDA unavailable: " + probe.diagnostic);
        dev_idx = select_best_gpu(probe, dev_idx);

        // Verify auto max_seq_len=4096 expansion on full free VRAM vs 2048 under 8 GiB cap
        {
            Drama3Config cfg_chk = Drama3Config::load_from_file(ckpt_dir / "config.json");
            Fitq2Checkpoint ckpt_chk;
            ckpt_chk.open(ckpt_dir);
            PlanRequest auto_req;
            auto_req.device_index = dev_idx;
            auto_req.max_seq_len = 0; // auto
            ExecutionPlan auto_plan = plan_execution(cfg_chk, ckpt_chk, auto_req);
            std::cout << "[M2-AutoCtx] Uncapped: " << auto_plan.summary() << "\n";
            // Verify auto 4096 triggers iff full residency + >= eff_reserve + 512 MiB headroom above estimated peak
            uint64_t eff_res = auto_req.vram_reserve_bytes;
            if (auto_plan.gpu.dxgi_valid) {
                eff_res = std::max<uint64_t>(eff_res, static_cast<uint64_t>(auto_plan.gpu.dxgi_local_budget) / 10u);
            }
            if (auto_plan.offloaded_moe_layers == 0 &&
                auto_plan.estimated_peak_vram_bytes + eff_res + (512ull << 20) <= auto_plan.available_vram_bytes) {
                CHECK_TRUE(auto_plan.max_seq_len == 4096,
                           "Expected auto max_seq_len=4096 when 100% resident with comfortable headroom");
            }
            PlanRequest tight_req = auto_req;
            tight_req.vram_budget_override = 8192ull << 20;
            ExecutionPlan tight_plan = plan_execution(cfg_chk, ckpt_chk, tight_req);
            std::cout << "[M2-AutoCtx] 8 GiB cap: " << tight_plan.summary() << "\n";
            CHECK_TRUE(tight_plan.max_seq_len == 2048,
                       "Expected auto max_seq_len=2048 on offloaded 8 GiB cap");
        }

        std::cout << "[M2] Loading full FITQ 2.0 model: " << ckpt_dir.filename().string() << "\n";
        auto t_load0 = std::chrono::steady_clock::now();
        PlanRequest req;
        req.device_index = dev_idx;
        req.max_seq_len = 2048;
        req.prefill_chunk = prefill_chunk;
        req.allow_cpu_embed = true;
        req.allow_fusion = allow_fusion;

        std::shared_ptr<Drama3Model> model = load_drama3_model(ckpt_dir, req);
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

        Drama3Engine engine(model);
        auto mem = probe_gpu_memory(model->plan.device_index);
        double used_gib = static_cast<double>(mem.total_bytes - mem.free_bytes) / (1024.0 * 1024.0 * 1024.0);

        std::cout << "[M2] " << model->plan.summary() << "\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "[M2] Loaded in " << load_s << " s | Live GPU VRAM used: " << used_gib << " GiB\n";

        // -----------------------------------------------------------------
        // 1. Official FP8 Teacher KL Quality Parity (4 sequences x 256 = 1,024 frames!)
        // -----------------------------------------------------------------
        if (run_kl && !kl_path.empty() && fs::exists(normalize_win32_long_path(kl_path))) {
            std::cout << "\n[M2-KL] Running Official FP8 Teacher KL Quality Benchmark...\n";
            SafetensorsFile kl_ref;
            kl_ref.open(kl_path);
            auto pl_vec = read_typed_view<int64_t>(kl_ref.tensor("prompt_lens"), "I64", "prompt_lens");
            int n_seqs = static_cast<int>(pl_vec.size());

            double sum_c0_kl = 0.0, sum_top1 = 0.0, sum_top5 = 0.0, sum_tw_kl = 0.0, sum_hcos = 0.0;
            for (int si = 0; si < n_seqs; ++si) {
                auto sv = kl_ref.tensor("seq_" + std::to_string(si));
                CHECK_TRUE(sv.shape.size() == 2 && sv.shape[1] == 11, "seq tensor shape mismatch");
                auto seq_vec = read_typed_view<int64_t>(sv, "I64", "seq");
                int total_len = static_cast<int>(sv.shape[0]);
                int prompt_len = static_cast<int>(pl_vec[si]);
                auto res = engine.eval_teacher_forced(seq_vec.data(), total_len, prompt_len);

                auto c0_vec = read_typed_view<float>(kl_ref.tensor("ref_c0_" + std::to_string(si)), "F32", "ref_c0");
                auto tw_vec = read_typed_view<float>(kl_ref.tensor("ref_tw_" + std::to_string(si)), "F32", "ref_tw");
                auto hg_vec = read_typed_view<float>(kl_ref.tensor("ref_hg_" + std::to_string(si)), "F32", "ref_hg");
                CHECK_TRUE(c0_vec.size() == static_cast<size_t>(res.num_gen) * 4097u, "ref_c0 size mismatch");
                CHECK_TRUE(tw_vec.size() == static_cast<size_t>(res.num_gen) * 9u * 4096u, "ref_tw size mismatch");
                CHECK_TRUE(hg_vec.size() == static_cast<size_t>(res.num_gen) * 2048u, "ref_hg size mismatch");

                auto c0_st = compute_kl_and_topk(res.c0_logits.data(), c0_vec.data(), res.num_gen, 4097);
                auto tw_st = compute_kl_and_topk(res.tw_logits.data(), tw_vec.data(), res.num_gen * 9, 4096);
                double h_cos = mean_row_cosine(res.hidden_gen.data(), hg_vec.data(), res.num_gen, 2048);

                std::cout << "  seq[" << si << "] (L=" << total_len << ", gen=" << res.num_gen << "): "
                          << std::setprecision(5)
                          << "c0_KL=" << c0_st.kl_mean
                          << std::setprecision(2) << " (top1=" << c0_st.top1 << "%, top5=" << c0_st.top5 << "%)"
                          << std::setprecision(5) << " | tw_KL=" << tw_st.kl_mean
                          << " | h_gen_cos=" << h_cos << "\n";

                sum_c0_kl += c0_st.kl_mean;
                sum_top1 += c0_st.top1;
                sum_top5 += c0_st.top5;
                sum_tw_kl += tw_st.kl_mean;
                sum_hcos += h_cos;
            }
            double avg_c0 = sum_c0_kl / n_seqs;
            double avg_t1 = sum_top1 / n_seqs;
            double avg_t5 = sum_top5 / n_seqs;
            double avg_tw = sum_tw_kl / n_seqs;
            double avg_hc = sum_hcos / n_seqs;
            std::cout << "  >>> MEAN (1,024 frames): "
                      << std::setprecision(5) << "c0_KL=" << avg_c0
                      << std::setprecision(2) << " (top1=" << avg_t1 << "%, top5=" << avg_t5 << "%)"
                      << std::setprecision(5) << " | tw_KL=" << avg_tw
                      << " | h_gen_cos=" << avg_hc << "\n";

            CHECK_TRUE(avg_c0 < 0.04, "c0_KL unexpectedly high (> 0.04)!");
            CHECK_TRUE(avg_tw < 0.02, "tw_KL unexpectedly high (> 0.02)!");
            CHECK_TRUE(avg_hc > 0.990, "h_gen_cos unexpectedly low (< 0.990)!");
        }

        // -----------------------------------------------------------------
        // 2. Eager vs Single-CUDA-Graph Bit-Exact Parity + Native Speed Benchmark
        // -----------------------------------------------------------------
        std::cout << "\n[M2-Bench] Single-CUDA-Graph Parity & B=1 Speed Benchmark...\n";
        Qwen3Tokenizer tok;
        tok.load_from_file(ckpt_dir / "tokenizer.json");
        auto prompt = build_drama3_prompt(
            tok, model->cfg,
            "안녕하세요, 순수 C++ CUDA 독립 엔진으로 생성한 음성 테스트입니다. 정말 빠르고 선명하네요!");

        DecodeOptions opt_eager;
        opt_eager.temperature = 0.8f;
        opt_eager.top_k = 30;
        opt_eager.top_p = 0.8f;
        opt_eager.max_new_frames = 32;
        opt_eager.seed = 12345;
        opt_eager.use_cuda_graph = false;

        auto r_eager = engine.generate(prompt.data.data(), prompt.rows, opt_eager);

        DecodeOptions opt_graph = opt_eager;
        opt_graph.use_cuda_graph = true;
        auto r_graph_cold = engine.generate(prompt.data.data(), prompt.rows, opt_graph);

        CHECK_TRUE(r_eager.num_frames == r_graph_cold.num_frames, "Eager vs Graph frame count mismatch");
        int frame_diffs = 0;
        for (size_t i = 0; i < r_eager.frames.size(); ++i) {
            if (r_eager.frames[i] != r_graph_cold.frames[i]) ++frame_diffs;
        }
        std::cout << "  Eager vs Single-CUDA-Graph (32 frames): diffs=" << frame_diffs << "/" << r_eager.frames.size()
                  << " | used_graph=" << (r_graph_cold.used_cuda_graph ? "ON" : "OFF")
                  << " | capture=" << std::setprecision(1) << r_graph_cold.graph_capture_ms << " ms\n";
        CHECK_TRUE(frame_diffs == 0, "Eager vs Single-CUDA-Graph diverged!");
        if (model->plan.offloaded_moe_layers == 0) {
            CHECK_TRUE(r_graph_cold.used_cuda_graph, "Expected Single-CUDA-Graph capture to succeed on resident model!");
        }

        // Warm Single-CUDA-Graph benchmark (reuses captured graph!)
        DecodeOptions opt_bench = opt_graph;
        opt_bench.max_new_frames = bench_frames;
        opt_bench.seed = 2026;
        // First capture for `bench_frames` max_steps
        auto r_warm1 = engine.generate(prompt.data.data(), prompt.rows, opt_bench);
        // Second run: 100% warm persistent graph!
        opt_bench.seed = 2027;
        auto r_warm2 = engine.generate(prompt.data.data(), prompt.rows, opt_bench);
        if (model->plan.offloaded_moe_layers == 0) {
            CHECK_TRUE(r_warm1.used_cuda_graph && r_warm2.used_cuda_graph,
                       "Expected persistent Single-CUDA-Graph execution on resident model!");
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  Warm Run 1: frames=" << r_warm1.num_frames << (r_warm1.hit_eos ? " (EOS)" : " (cap)")
                  << " | prefill=" << r_warm1.prefill_ms << " ms"
                  << " | capture=" << r_warm1.graph_capture_ms << " ms"
                  << " | decode=" << r_warm1.decode_ms << " ms"
                  << " | " << r_warm1.ms_per_frame << " ms/step (" << r_warm1.realtime_x << "x RTx)\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  Warm Run 2: frames=" << r_warm2.num_frames << (r_warm2.hit_eos ? " (EOS)" : " (cap)")
                  << " | prefill=" << r_warm2.prefill_ms << " ms"
                  << " | capture=" << r_warm2.graph_capture_ms << " ms"
                  << " | decode=" << r_warm2.decode_ms << " ms"
                  << " | " << r_warm2.ms_per_frame << " ms/step (" << r_warm2.realtime_x << "x RTx)\n";

        // -----------------------------------------------------------------
        // 3. Bit-Exact Reference System-Prefix Snapshot Cache Parity & Speedup
        // -----------------------------------------------------------------
        std::cout << "\n[M2-PrefixCache] Verifying Host-RAM Prefix Cache Bit-Exactness & Speedup...\n";
        ReferenceTurn syn_ref;
        syn_ref.text = "<|speaker:0|> 참조 음성 프리픽스 캐시 비트 동일성 검증용 샘플입니다.";
        syn_ref.frames = 350; // ~16.2s reference audio (~380+ prefix rows)
        syn_ref.num_codebooks = model->cfg.tower.num_codebooks;
        syn_ref.codes.resize(static_cast<size_t>(syn_ref.num_codebooks) * static_cast<size_t>(syn_ref.frames));
        for (int cb = 0; cb < syn_ref.num_codebooks; ++cb) {
            for (int t = 0; t < syn_ref.frames; ++t) {
                syn_ref.codes[static_cast<size_t>(cb) * static_cast<size_t>(syn_ref.frames) + static_cast<size_t>(t)] =
                    (t * 17 + cb * 131 + 7) % model->cfg.tower.vocab_size;
            }
        }
        auto ref_p1 = build_drama3_prompt(
            tok, model->cfg,
            "<|speaker:0|> 첫번째 턴 대사입니다. 참조 음성 프리픽스가 캐시에 저장됩니다.",
            {syn_ref});
        auto ref_p2 = build_drama3_prompt(
            tok, model->cfg,
            "<|speaker:0|> 두번째 턴 대사입니다. 같은 화자의 프리픽스를 캐시에서 즉시 복원합니다.",
            {syn_ref});
        CHECK_TRUE(ref_p1.sys_prefix_len >= 350 && ref_p1.sys_prefix_len == ref_p2.sys_prefix_len,
                   "Expected matching reference sys_prefix_len >= 350");

        engine.clear_prefix_cache();
        DecodeOptions opt_pc = opt_graph;
        opt_pc.max_new_frames = 32;
        opt_pc.seed = 7777;

        // Compare ALL THREE paths: Uncached (sys_prefix_len=0) == Cache MISS == Cache HIT!
        auto r_pc_uncached = engine.generate(ref_p1.data.data(), ref_p1.rows, opt_pc, nullptr, 0);
        CHECK_TRUE(!r_pc_uncached.prefix_cache_hit, "Uncached run must not report cache hit");

        auto r_pc_miss = engine.generate(ref_p1.data.data(), ref_p1.rows, opt_pc, nullptr, ref_p1.sys_prefix_len);
        CHECK_TRUE(!r_pc_miss.prefix_cache_hit, "First run with new prefix must be a cache MISS");
        CHECK_TRUE(r_pc_uncached.num_frames == r_pc_miss.num_frames && r_pc_uncached.frames == r_pc_miss.frames,
                   "Prefix cache MISS diverged from Uncached baseline (must be 100% bit-exact!)");

        if (engine.prefix_cache_max_bytes() > 0) {
            CHECK_TRUE(engine.prefix_cache_entries() == 1, "Expected 1 cached prefix entry after MISS");

            auto r_pc_hit = engine.generate(ref_p1.data.data(), ref_p1.rows, opt_pc, nullptr, ref_p1.sys_prefix_len);
            CHECK_TRUE(r_pc_hit.prefix_cache_hit, "Second run with identical prefix must be a cache HIT");
            CHECK_TRUE(r_pc_uncached.num_frames == r_pc_hit.num_frames && r_pc_uncached.frames == r_pc_hit.frames,
                       "Prefix cache HIT diverged from Uncached baseline (must be 100% bit-exact!)");

            auto r_pc_turn2 = engine.generate(ref_p2.data.data(), ref_p2.rows, opt_pc, nullptr, ref_p2.sys_prefix_len);
            CHECK_TRUE(r_pc_turn2.prefix_cache_hit, "Different user text with same ref prefix must HIT cache");

            const int snap_rows = (ref_p1.sys_prefix_len / model->plan.prefill_chunk) * model->plan.prefill_chunk;
            std::cout << std::fixed << std::setprecision(1)
                      << "  Prefix snap=" << snap_rows << "/" << ref_p1.rows << " (sys=" << ref_p1.sys_prefix_len << ")"
                      << " | Uncached=" << r_pc_uncached.prefill_ms << " ms"
                      << " | MISS=" << r_pc_miss.prefill_ms << " ms"
                      << " -> HIT=" << r_pc_hit.prefill_ms << " ms"
                      << " (" << std::setprecision(2) << (r_pc_uncached.prefill_ms / std::max(r_pc_hit.prefill_ms, 0.01)) << "x faster)"
                      << " | Turn2 HIT=" << std::setprecision(1) << r_pc_turn2.prefill_ms << " ms"
                      << " | Uncached==MISS==HIT bit-exact=" << r_pc_hit.frames.size() << "/" << r_pc_uncached.frames.size() << "\n";
        } else {
            std::cout << "  Prefix cache auto-disabled on low-RAM host; Uncached==MISS bit-exact verified.\n";
        }

        std::cout << "\nM2_FULL_40L_ENGINE_KL_AND_CUDAGRAPH_PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
