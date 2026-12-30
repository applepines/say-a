// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/codec.h"
#include "say_a/config.h"
#include "say_a/cuda_utils.h"
#include "say_a/engine.h"
#include "say_a/fitq2_kernels.h"
#include "say_a/manifest.h"
#include "say_a/model.h"
#include "say_a/prompt.h"
#include "say_a/server.h"
#include "say_a/tokenizer.h"
#include "say_a/wav.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using namespace say_a::fitq2;

struct ConsoleUtf8Guard {
#ifdef _WIN32
    UINT old_cp = 0;
    ConsoleUtf8Guard() : old_cp(GetConsoleOutputCP()) {
        if (old_cp != 0 && old_cp != CP_UTF8) {
            SetConsoleOutputCP(CP_UTF8);
        }
    }
    ~ConsoleUtf8Guard() {
        if (old_cp != 0 && old_cp != CP_UTF8) {
            SetConsoleOutputCP(old_cp);
        }
    }
#endif
};

double bytes_to_gib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
}

bool parse_int_strict(const std::string& s, int& out) noexcept {
    if (s.empty()) return false;
    const char* b = s.data();
    const char* e = s.data() + s.size();
    auto r = std::from_chars(b, e, out);
    return r.ec == std::errc() && r.ptr == e;
}

bool parse_float_strict(const std::string& s, float& out) noexcept {
    if (s.empty()) return false;
    try {
        size_t pos = 0;
        out = std::stof(s, &pos);
        return pos == s.size() && std::isfinite(out);
    } catch (...) {
        return false;
    }
}

std::string read_utf8_text_file(const std::filesystem::path& p) {
    std::ifstream ifs(normalize_win32_long_path(p), std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open text file: " + path_to_utf8(p));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string s = oss.str();
    // Strip UTF-8 BOM if present
    if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB && static_cast<unsigned char>(s[2]) == 0xBF) {
        s.erase(0, 3);
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

std::filesystem::path get_executable_dir(const std::filesystem::path& argv0) {
#ifdef _WIN32
    std::wstring buf(512, L'\0');
    while (buf.size() <= 32768) {
        DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) break;
        if (n < buf.size()) {
            buf.resize(n);
            return std::filesystem::path(buf).parent_path();
        }
        buf.resize(buf.size() * 2, L'\0');
    }
#else
    std::error_code ec;
    auto self_exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !self_exe.empty()) {
        return self_exe.parent_path();
    }
#endif
    std::error_code ec2;
    if (!argv0.empty()) {
        auto canon = std::filesystem::weakly_canonical(argv0, ec2);
        if (!ec2 && canon.has_parent_path()) return canon.parent_path();
        if (argv0.has_parent_path()) return argv0.parent_path();
    }
    return std::filesystem::current_path(ec2);
}

bool is_valid_ckpt_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;
    return std::filesystem::is_regular_file(dir / "fitq_manifest.json", ec) &&
           std::filesystem::is_regular_file(dir / "config.json", ec) &&
           std::filesystem::is_regular_file(dir / "tokenizer.json", ec);
}

std::filesystem::path auto_discover_first_checkpoint(
    const std::filesystem::path& exe_dir,
    const std::filesystem::path& explicit_models_dir,
    std::filesystem::path& out_models_dir
) {
    auto rank_path = [](const std::filesystem::path& p, bool is_root_self) -> int {
        if (is_root_self) return 3;
        std::string name = path_to_utf8(p.filename());
        for (char& c : name) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (name.find("2.73") != std::string::npos) return 0;
        if (name.find("4.00") != std::string::npos || name.find("4.0") != std::string::npos) return 1;
        return 2;
    };

    auto is_within_root = [](const std::filesystem::path& cand, const std::filesystem::path& root) -> bool {
        std::error_code ec1, ec2;
        const auto cr = std::filesystem::weakly_canonical(root, ec1);
        const auto cc = std::filesystem::weakly_canonical(cand, ec2);
        if (ec1 || ec2) return false;
        auto rit = cr.begin(), cit = cc.begin();
        for (; rit != cr.end(); ++rit, ++cit) {
            if (cit == cc.end() || *cit != *rit) return false;
        }
        return true;
    };

    auto scan_root = [&](const std::filesystem::path& root, bool enforce_confinement) -> std::filesystem::path {
        std::error_code ec;
        if (root.empty() || !std::filesystem::is_directory(root, ec)) return {};
        struct Cand {
            int rank;
            std::string sort_key;
            std::filesystem::path path;
        };
        std::vector<Cand> cands;
        if (is_valid_ckpt_dir(root) && (!enforce_confinement || is_within_root(root, root))) {
            cands.push_back({rank_path(root, true), path_to_utf8(root), root});
        }
        for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
            if (entry.is_directory(ec) && is_valid_ckpt_dir(entry.path())) {
                if (enforce_confinement && !is_within_root(entry.path(), root)) continue;
                cands.push_back({rank_path(entry.path(), false), path_to_utf8(entry.path().filename()), entry.path()});
            }
        }
        if (cands.empty()) return {};
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.sort_key < b.sort_key;
        });
        out_models_dir = root;
        return cands.front().path;
    };

    if (!explicit_models_dir.empty()) {
        return scan_root(explicit_models_dir, /*enforce_confinement=*/true);
    }

    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    const std::vector<std::filesystem::path> roots = {
        exe_dir / "models",
        cwd / "models",
        exe_dir,
    };
    for (const auto& r : roots) {
        auto found = scan_root(r, /*enforce_confinement=*/false);
        if (!found.empty()) return found;
    }
    return {};
}

void pause_if_explorer_console() {
#ifdef _WIN32
    DWORD pids[2] = {};
    if (GetConsoleProcessList(pids, 2) == 1) {
        std::cout << "\nPress Enter to close..." << std::flush;
        std::string line;
        std::getline(std::cin, line);
    }
#endif
}

bool should_auto_open_browser() {
    const char* no_b = std::getenv("SAY_A_NO_BROWSER");
    if (no_b && (std::string(no_b) == "1" || std::string(no_b) == "true")) return false;
#ifdef _WIN32
    return true;
#else
    if (std::getenv("SSH_CONNECTION") || std::getenv("CI")) return false;
    return (std::getenv("DISPLAY") != nullptr && std::getenv("DISPLAY")[0] != '\0') ||
           (std::getenv("WAYLAND_DISPLAY") != nullptr && std::getenv("WAYLAND_DISPLAY")[0] != '\0');
#endif
}

void apply_serve_env_defaults(ServeOptions& sopts) {
    const char* env_host = std::getenv("SAY_A_HOST");
    if (env_host && env_host[0]) sopts.host = env_host;
    const char* env_port = std::getenv("SAY_A_PORT");
    if (env_port && env_port[0]) {
        int p = 0;
        if (parse_int_strict(env_port, p) && p > 0 && p <= 65535) sopts.port = p;
    }
    const char* env_key = std::getenv("SAY_A_API_KEY");
    if (env_key && env_key[0]) sopts.api_key = env_key;
    auto append_allow_csv = [&](const std::string& csv) {
        size_t pos = 0;
        while (pos < csv.size()) {
            size_t c = csv.find(',', pos);
            if (c == std::string::npos) c = csv.size();
            std::string item = csv.substr(pos, c - pos);
            size_t s = item.find_first_not_of(" \t\r\n");
            if (s != std::string::npos) {
                size_t e = item.find_last_not_of(" \t\r\n");
                sopts.allow_ips.push_back(item.substr(s, e - s + 1));
            }
            pos = c + 1;
        }
    };
    const char* env_ips = std::getenv("SAY_A_ALLOW_IPS");
    if (env_ips && env_ips[0]) append_allow_csv(env_ips);
    const char* env_tp = std::getenv("SAY_A_TRUST_PROXY");
    if (env_tp && (std::string(env_tp) == "1" || std::string(env_tp) == "true")) {
        sopts.trust_proxy = true;
    }
}

std::filesystem::path resolve_default_codec_path(
    const std::filesystem::path& ckpt_dir,
    const std::vector<std::filesystem::path>& extra_dirs = {}
) {
    std::error_code ec;
    const auto c1 = ckpt_dir / "drama3_codec.safetensors";
    if (std::filesystem::is_regular_file(c1, ec)) return c1;
    const auto parent = ckpt_dir.parent_path();
    if (!parent.empty()) {
        const auto c2 = parent / "drama3_codec.safetensors";
        if (std::filesystem::is_regular_file(c2, ec)) return c2;
        if (std::filesystem::is_directory(parent, ec)) {
            std::vector<std::filesystem::path> cands;
            for (const auto& entry : std::filesystem::directory_iterator(parent, ec)) {
                if (entry.is_directory(ec)) {
                    const auto sib = entry.path() / "drama3_codec.safetensors";
                    if (std::filesystem::is_regular_file(sib, ec)) cands.push_back(sib);
                }
            }
            if (!cands.empty()) {
                std::sort(cands.begin(), cands.end());
                return cands.front();
            }
        }
    }
    for (const auto& d : extra_dirs) {
        if (d.empty()) continue;
        const auto c = d / "drama3_codec.safetensors";
        if (std::filesystem::is_regular_file(c, ec)) return c;
    }
    throw std::runtime_error(
        "Missing drama3_codec.safetensors (place it inside the model folder, inside models/, or pass --codec <path>)");
}

void print_usage() {
    std::cout
        << "Say-A Native Standalone TTS Engine (CC BY-NC-SA 4.0)\n"
        << "Usage:\n"
        << "  say-a --version\n"
        << "  say-a devices\n"
        << "  say-a selftest [--device N]\n"
        << "  say-a inspect <checkpoint_dir> [--headers]\n"
        << "  say-a synth -m <ckpt_dir> --codec <drama3_codec.safetensors>\n"
        << "              (--text <text> | --text-file <path>) -o <out.wav>\n"
        << "              [--ref <ref.wav> (--ref-text <text> | --ref-text-file <path>)]...\n"
        << "              [--device N] [--dac-device auto|cuda|cpu] [--dac-fp32]\n"
        << "              [--dac-chunk 16] [--temp 0.8] [--top-k 30] [--top-p 0.8]\n"
        << "              [--seed 42] [--max-frames 1024] [--max-seq-len <N>] [--prefill-chunk 64]\n"
        << "              [--vram-cap <MiB>] [--dtype auto|bf16|fp16] [--no-graph] [--no-fuse]\n"
        << "  say-a                           (auto-discover checkpoint in models/ and start Server Console)\n"
        << "  say-a serve [-m <ckpt_dir>] [--models-dir <dir>] [--codec <drama3_codec.safetensors>]\n"
        << "              [--host 127.0.0.1] [--port 8877] [--ref-dir <dir>]\n"
        << "              [--api-key <secret>] [--allow-ip <ip/cidr,...>] [--trust-proxy]\n"
        << "              [--cloudflare-tunnel] [--cloudflared-bin <path>]\n"
        << "              [--open-browser | --no-open-browser]\n"
        << "              [--device N] [--vram-cap <MiB>] [--max-seq-len <N>]\n"
        << "              [--dtype auto|bf16|fp16] [--dac-device auto|cuda|cpu]\n"
        << "              [--dac-fp32] [--dac-chunk 16] [--no-graph]\n";
}

int run_selftest(int requested_dev) {
    GpuProbeResult probe = probe_all_gpus();
    if (probe.status != ProbeStatus::Ready) {
        std::cerr << "CUDA unavailable: " << probe.diagnostic << "\n";
        return 1;
    }
    const int dev_idx = select_best_gpu(probe, requested_dev);

    CudaDeviceGuard guard(dev_idx);
    if (guard.status() != cudaSuccess) {
        std::cerr << "cudaSetDevice failed: " << cudaGetErrorString(guard.status()) << "\n";
        return 1;
    }

    const int M = 1, N = 128, K = 256;
    std::vector<float> h_x(K, 0.25f);
    std::vector<int8_t> h_sin(K, 1), h_sout(N, 1);
    std::vector<float> h_srow(N, 0.05f);
    std::vector<uint8_t> h_u8(N * K, 130u);

    DeviceBuffer d_x(K * sizeof(float), dev_idx);
    DeviceBuffer d_sin(K, dev_idx), d_sout(N, dev_idx), d_srow(N * sizeof(float), dev_idx);
    DeviceBuffer d_u8(N * K, dev_idx);
    DeviceBuffer d_aq(K, dev_idx), d_asc((K / 128) * sizeof(float), dev_idx), d_asum((K / 128) * sizeof(int32_t), dev_idx);
    DeviceBuffer d_out(N * sizeof(float), dev_idx);

    auto check = [](cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
        }
    };
    check(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(d_sin.data(), h_sin.data(), K, cudaMemcpyHostToDevice), "H2D sin");
    check(cudaMemcpy(d_sout.data(), h_sout.data(), N, cudaMemcpyHostToDevice), "H2D sout");
    check(cudaMemcpy(d_srow.data(), h_srow.data(), d_srow.size(), cudaMemcpyHostToDevice), "H2D srow");
    check(cudaMemcpy(d_u8.data(), h_u8.data(), d_u8.size(), cudaMemcpyHostToDevice), "H2D u8");

    check(fitq2_rot_a8_block128(
        d_x.data(), d_sin.as<int8_t>(), nullptr,
        d_aq.as<int8_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
        M, K, DTYPE_FP32, 0), "fitq2_rot_a8_block128");
    check(fitq2_plain8_gemv(
        d_aq.as<uint32_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
        d_u8.as<uint8_t>(), d_srow.as<float>(), d_sout.as<int8_t>(),
        d_out.data(), M, N, K, 1, 128, DTYPE_FP32, nullptr, 0), "fitq2_plain8_gemv");

    const int cid = fitq2_code_from_name("fq2p5");
    const size_t st_words = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(fitq2_code_words(cid));
    DeviceBuffer d_st(st_words * sizeof(uint32_t), dev_idx);
    DeviceBuffer d_deq(static_cast<size_t>(N) * K * sizeof(float), dev_idx);
    check(cudaMemset(d_st.data(), 0x5A, d_st.size()), "memset streams");
    check(fitq2_dequant_tiles(cid, d_st.as<uint32_t>(), d_srow.as<float>(), 0.1f, d_deq.data(), 1, N, K, DTYPE_FP32), "fitq2_dequant_tiles");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<float> h_out(N);
    check(cudaMemcpy(h_out.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost), "D2H out");
    for (float v : h_out) {
        if (!std::isfinite(v)) {
            std::cerr << "SELFTEST FAILED: non-finite kernel output\n";
            return 1;
        }
    }
    const auto& g = probe.gpus[static_cast<size_t>(dev_idx)];
    std::cout << "SELFTEST PASS on " << (g.is_hip ? "hip:" : "cuda:") << dev_idx << " (" << g.name
              << ", " << g.arch_name << ", wave" << g.wave_size
              << (g.integrated ? ", UMA" : "") << ", code object verified)\n";
    return 0;
}

int run_synth(const std::vector<std::filesystem::path>& args) {
    struct RefSpec {
        std::filesystem::path wav_path;
        std::string text;
    };

    std::filesystem::path ckpt_dir;
    std::filesystem::path codec_path;
    std::filesystem::path out_wav_path;
    std::string text;
    std::vector<RefSpec> ref_specs;
    int device_idx = -1;
    CodecDevice dac_device = CodecDevice::Auto;
    bool dac_fp32 = false;
    int dac_chunk = 16;
    DecodeOptions dec_opts;
    PlanRequest plan_req;
    plan_req.prefill_chunk = 64;

    auto need_arg = [&](size_t& i, const std::string& flag) -> const std::filesystem::path& {
        if (i + 1 >= args.size()) {
            throw std::invalid_argument("Missing argument for " + flag);
        }
        return args[++i];
    };

    for (size_t i = 2; i < args.size(); ++i) {
        const std::string a = path_to_utf8(args[i]);
        if (a == "-m" || a == "--model") {
            ckpt_dir = need_arg(i, a);
        } else if (a == "--codec") {
            codec_path = need_arg(i, a);
        } else if (a == "-o" || a == "--out") {
            out_wav_path = need_arg(i, a);
        } else if (a == "-t" || a == "--text") {
            text = path_to_utf8(need_arg(i, a));
        } else if (a == "--text-file") {
            text = read_utf8_text_file(need_arg(i, a));
        } else if (a == "--ref") {
            RefSpec r;
            r.wav_path = need_arg(i, a);
            ref_specs.push_back(std::move(r));
        } else if (a == "--ref-text") {
            const std::string rt = path_to_utf8(need_arg(i, a));
            if (ref_specs.empty()) {
                throw std::invalid_argument("--ref-text must follow a --ref <wav> argument");
            }
            ref_specs.back().text = rt;
        } else if (a == "--ref-text-file") {
            const std::string rt = read_utf8_text_file(need_arg(i, a));
            if (ref_specs.empty()) {
                throw std::invalid_argument("--ref-text-file must follow a --ref <wav> argument");
            }
            ref_specs.back().text = rt;
        } else if (a == "--device") {
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), device_idx) || device_idx < 0) {
                throw std::invalid_argument("Invalid --device integer (must be >= 0)");
            }
        } else if (a == "--dac-device") {
            const std::string d = path_to_utf8(need_arg(i, a));
            if (d == "auto") dac_device = CodecDevice::Auto;
            else if (d == "cuda" || d == "hip" || d == "gpu") dac_device = CodecDevice::Cuda;
            else if (d == "cpu") dac_device = CodecDevice::Cpu;
            else throw std::invalid_argument("Invalid --dac-device (expected auto|cuda|hip|cpu)");
        } else if (a == "--dac-fp32") {
            dac_fp32 = true;
        } else if (a == "--dac-chunk") {
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), dac_chunk) || dac_chunk <= 0) {
                throw std::invalid_argument("Invalid --dac-chunk");
            }
        } else if (a == "--temp") {
            if (!parse_float_strict(path_to_utf8(need_arg(i, a)), dec_opts.temperature) || dec_opts.temperature < 0.0f) {
                throw std::invalid_argument("Invalid --temp");
            }
        } else if (a == "--top-k") {
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), dec_opts.top_k) || dec_opts.top_k < 0) {
                throw std::invalid_argument("Invalid --top-k (must be >= 0)");
            }
        } else if (a == "--top-p") {
            if (!parse_float_strict(path_to_utf8(need_arg(i, a)), dec_opts.top_p) || dec_opts.top_p <= 0.0f || dec_opts.top_p > 1.0f) {
                throw std::invalid_argument("Invalid --top-p");
            }
        } else if (a == "--seed") {
            int sd = 42;
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), sd)) {
                throw std::invalid_argument("Invalid --seed");
            }
            dec_opts.seed = static_cast<int32_t>(sd);
        } else if (a == "--max-frames") {
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), dec_opts.max_new_frames) || dec_opts.max_new_frames <= 0) {
                throw std::invalid_argument("Invalid --max-frames");
            }
        } else if (a == "--max-seq-len") {
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), plan_req.max_seq_len) ||
                plan_req.max_seq_len < 512 || plan_req.max_seq_len > 16384) {
                throw std::invalid_argument("Invalid --max-seq-len (must be in [512, 16384])");
            }
        } else if (a == "--prefill-chunk") {
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), plan_req.prefill_chunk) || plan_req.prefill_chunk <= 0) {
                throw std::invalid_argument("Invalid --prefill-chunk");
            }
        } else if (a == "--vram-cap") {
            int cap_mib = 0;
            if (!parse_int_strict(path_to_utf8(need_arg(i, a)), cap_mib) || cap_mib < 1024) {
                throw std::invalid_argument("Invalid --vram-cap MiB (minimum 1024)");
            }
            plan_req.vram_budget_override = static_cast<uint64_t>(cap_mib) * 1024ull * 1024ull;
        } else if (a == "--dtype") {
            const std::string dt = path_to_utf8(need_arg(i, a));
            if (dt == "auto") plan_req.requested_dtype = -1;
            else if (dt == "bf16") plan_req.requested_dtype = DTYPE_BF16;
            else if (dt == "fp16") plan_req.requested_dtype = DTYPE_FP16;
            else throw std::invalid_argument("Invalid --dtype (expected auto|bf16|fp16)");
        } else if (a == "--no-graph") {
            dec_opts.use_cuda_graph = false;
        } else if (a == "--no-fuse") {
            plan_req.allow_fusion = false;
        } else {
            throw std::invalid_argument("Unknown synth option: " + a);
        }
    }

    if (ckpt_dir.empty() || text.empty() || out_wav_path.empty()) {
        print_usage();
        return 2;
    }
    for (size_t ri = 0; ri < ref_specs.size(); ++ri) {
        if (ref_specs[ri].text.empty()) {
            throw std::invalid_argument(
                "Reference WAV #" + std::to_string(ri) + " (" + path_to_utf8(ref_specs[ri].wav_path) +
                ") is missing its transcript (--ref-text or --ref-text-file)");
        }
    }

    if (codec_path.empty()) {
        codec_path = resolve_default_codec_path(ckpt_dir);
    }

    // Resolve target GPU once up front via capability-driven selection (sm_61+ / HIP).
    device_idx = select_best_gpu(probe_all_gpus(), device_idx);

    const auto t_total0 = std::chrono::steady_clock::now();

    // 1) If reference WAV(s) provided, load WAVs first so encoder knows max duration & respects --vram-cap (P1-14!)
    std::vector<ReferenceTurn> refs;
    if (!ref_specs.empty()) {
        std::cout << "[1/5] Encoding " << ref_specs.size() << " voice reference WAV(s)...\n";
        std::vector<std::vector<float>> ref_pcms;
        ref_pcms.reserve(ref_specs.size());
        size_t max_ref_samples = 0;
        for (const auto& rs : ref_specs) {
            auto pcm = load_wav_mono_at_rate(rs.wav_path, kCodecSampleRate);
            max_ref_samples = std::max(max_ref_samples, pcm.size());
            ref_pcms.push_back(std::move(pcm));
        }

        Drama3Codec enc_codec;
        CodecLoadOptions enc_opt;
        enc_opt.device = dac_device;
        enc_opt.cuda_device = device_idx;
        enc_opt.load_encoder = true;
        enc_opt.load_decoder = false;
        enc_opt.vram_budget_override = plan_req.vram_budget_override;
        enc_opt.max_encoder_samples = max_ref_samples;
        enc_codec.load(codec_path, enc_opt);

        for (size_t ri = 0; ri < ref_specs.size(); ++ri) {
            const auto& pcm = ref_pcms[ri];
            EncodedCodes ec = enc_codec.encode_pcm(pcm.data(), pcm.size());
            ReferenceTurn turn;
            turn.text = ref_specs[ri].text;
            turn.codes = std::move(ec.codes);
            turn.frames = ec.num_frames;
            turn.num_codebooks = ec.num_codebooks;
            std::cout << "  ref[" << ri << "] " << path_to_utf8(ref_specs[ri].wav_path.filename())
                      << " -> " << turn.frames << " frames ("
                      << std::fixed << std::setprecision(2) << (static_cast<double>(pcm.size()) / kCodecSampleRate)
                      << " s) in " << std::setprecision(1) << ec.encode_ms << " ms ["
                      << enc_codec.device_summary() << "]\n";
            refs.push_back(std::move(turn));
        }
        enc_codec.reset(); // Immediately release ~789 MiB encoder VRAM/RAM before LLM load!
    }

    // 2) Load config + tokenizer & build Drama 3 prompt tensor
    std::cout << "[2/5] Loading config, tokenizer, and building prompt...\n";
    Drama3Config cfg = Drama3Config::load_from_file(ckpt_dir / "config.json");
    Qwen3Tokenizer tok;
    tok.load_from_file(ckpt_dir / "tokenizer.json");
    std::string prompt_text = text;
    if (!refs.empty()) {
        // Check whether prompt_text explicitly specifies any speaker > 0 (multi-speaker script).
        const ScriptPlan cli_plan = plan_dialogue_takes(prompt_text);
        bool has_nonzero_speaker = false;
        for (const auto& take : cli_plan.takes) {
            if (take.speaker_id > 0) {
                has_nonzero_speaker = true;
                break;
            }
        }
        if (!has_nonzero_speaker) {
            // Single-speaker cloning (plain or pre-tagged <|speaker:0|>): normalize both refs and target to speaker 0.
            for (auto& r : refs) {
                r.speaker_id = 0;
                r.text = format_ref_text_as_speaker_0(r.text);
            }
            prompt_text = format_ref_text_as_speaker_0(prompt_text);
        } else {
            // Explicit multi-speaker prompt: preserve explicit tags on target & tagged refs, tag untagged refs as speaker 0.
            for (auto& r : refs) {
                if (extract_speaker_id(r.text, -1) < 0) {
                    r.speaker_id = 0;
                    r.text = format_ref_text_as_speaker_0(r.text);
                }
            }
        }
    }
    PromptFrames prompt = build_drama3_prompt(tok, cfg, prompt_text, refs);
    std::cout << "  prompt rows=" << prompt.rows << " (refs=" << refs.size() << ", text_bytes=" << text.size() << ")\n";

    // 3-4) Load FITQ 2.0 Drama 3 LLM + Generate in scoped block so 100% of LLM VRAM is freed
    //      BEFORE loading the DAC decoder (lets even 4 GiB GPUs run fast GPU FP16 DAC!).
    EncodedCodes sem;
    double gen_audio_sec = 0.0;
    {
#if defined(SAY_A_USE_HIP)
        std::cout << "[3/5] Loading FITQ 2.0 Drama 3 model on hip:" << device_idx << "...\n";
#else
        std::cout << "[3/5] Loading FITQ 2.0 Drama 3 model on cuda:" << device_idx << "...\n";
#endif
        const auto t_load0 = std::chrono::steady_clock::now();
        plan_req.device_index = device_idx;
        constexpr int64_t kMaxValidSeqLen = 16384;
        const int64_t req_ctx =
            static_cast<int64_t>(prompt.rows) + static_cast<int64_t>(dec_opts.max_new_frames) + 32;
        if (plan_req.max_seq_len > 0) {
            if (static_cast<int64_t>(prompt.rows) + 8 >= plan_req.max_seq_len) {
                throw std::invalid_argument(
                    "Prompt (" + std::to_string(prompt.rows) +
                    " rows) exceeds explicit --max-seq-len (" +
                    std::to_string(plan_req.max_seq_len) + ")");
            }
            const int max_allowed_gen = plan_req.max_seq_len - prompt.rows - 2;
            if (dec_opts.max_new_frames > max_allowed_gen) {
                dec_opts.max_new_frames = max_allowed_gen;
            }
        } else {
            if (req_ctx > kMaxValidSeqLen) {
                throw std::invalid_argument(
                    "Required context (" + std::to_string(req_ctx) +
                    " rows) exceeds maximum supported 16384");
            }
            if (req_ctx > 2048) {
                plan_req.max_seq_len = static_cast<int>(req_ctx);
            }
        }
        std::shared_ptr<Drama3Model> model = load_drama3_model(ckpt_dir, plan_req);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::cout << "  loaded in " << std::fixed << std::setprecision(2) << load_s << " s | "
                  << (model->plan.compute_dtype == DTYPE_BF16 ? "BF16" : "FP16")
                  << " | " << model->plan.summary() << "\n";

        std::cout << "[4/5] Generating audio tokens...\n";
        Drama3Engine engine(model);
        GenerateResult gen = engine.generate(prompt.data.data(), prompt.rows, dec_opts);
        sem = Drama3Codec::extract_semantic_codes(
            gen.frames.data(), gen.num_frames, gen.frame_cols,
            cfg.semantic_start_token_id, cfg.semantic_end_token_id, cfg.tower.num_codebooks);
        gen_audio_sec = static_cast<double>(sem.num_frames * kCodecHopLength) / kCodecSampleRate;
        std::cout << "  generated " << gen.num_frames << " steps (" << sem.num_frames << " audio frames = "
                  << std::fixed << std::setprecision(2) << gen_audio_sec << " s, hit_eos="
                  << (gen.hit_eos ? "yes" : "no") << ")\n"
                  << "  prefill=" << std::setprecision(1) << gen.prefill_ms << " ms"
                  << " | graph_cap=" << gen.graph_capture_ms << " ms"
                  << " | decode=" << gen.decode_ms << " ms (" << std::setprecision(2) << gen.ms_per_frame
                  << " ms/step = " << gen.realtime_x << "x RTx, graph=" << (gen.used_cuda_graph ? "ON" : "OFF") << ")\n";
        if (gen.lru_hits + gen.lru_misses > 0) {
            const double hit_pct = 100.0 * static_cast<double>(gen.lru_hits) /
                                   static_cast<double>(gen.lru_hits + gen.lru_misses);
            std::cout << "  MoE LRU offload: hits=" << gen.lru_hits << " misses=" << gen.lru_misses
                      << " (" << std::setprecision(1) << hit_pct << "% hit rate, "
                      << std::setprecision(2) << (static_cast<double>(gen.lru_bytes_h2d) / (1024.0 * 1024.0 * 1024.0))
                      << " GiB H2D)\n";
        }
    } // LLM model & engine freed here -> 100% VRAM reclaimed for DAC!

    if (sem.num_frames == 0) {
        throw std::runtime_error("Model generated 0 semantic audio frames");
    }

    // 5) Decode [10, T_sem] via Modded-DAC streaming decoder & atomic PCM16 WAV write
    std::cout << "[5/5] Decoding waveform & writing WAV...\n";
    Drama3Codec dec_codec;
    CodecLoadOptions dec_copt;
    dec_copt.device = dac_device;
    dec_copt.cuda_device = device_idx;
    dec_copt.load_encoder = false;
    dec_copt.load_decoder = true;
    dec_copt.decode_fp32 = dac_fp32;
    dec_copt.vram_budget_override = plan_req.vram_budget_override;
    dec_codec.load(codec_path, dec_copt);

    DecodedAudio wav = dec_codec.decode_codes(sem.codes.data(), sem.num_codebooks, sem.num_frames, dac_chunk);
    write_wav_pcm16_atomic(out_wav_path, wav.samples.data(), wav.samples.size(), wav.sample_rate);

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
    std::cout << "  DAC [" << dec_codec.device_summary() << "]: " << std::fixed << std::setprecision(1)
              << wav.decode_ms << " ms (" << std::setprecision(2) << (gen_audio_sec * 1000.0 / wav.decode_ms) << "x RTx)\n"
              << "  Wrote " << path_to_utf8(out_wav_path) << " (" << wav.samples.size() << " samples, "
              << std::setprecision(2) << gen_audio_sec << " s @ " << wav.sample_rate
              << " Hz) | total wall=" << total_s << " s\n";
    return 0;
}

int run_cli(const std::vector<std::filesystem::path>& args) {
    ConsoleUtf8Guard utf8_guard;
    const std::filesystem::path exe_dir = get_executable_dir(args.empty() ? std::filesystem::path{} : args[0]);
    if (args.size() < 2) {
        std::filesystem::path discovered_models_dir;
        std::filesystem::path found_ckpt = auto_discover_first_checkpoint(exe_dir, {}, discovered_models_dir);
        if (found_ckpt.empty()) {
            const auto models_hint = exe_dir / "models";
            std::cout << "Say-A Native Standalone TTS Engine (CC BY-NC-SA 4.0)\n\n"
                      << "No model checkpoint found in:\n"
                      << "  " << path_to_utf8(models_hint) << "\n\n"
                      << "Quick Start:\n"
                      << "  1. Download a model (includes drama3_codec.safetensors) into the 'models' folder:\n"
                      << "       models/drama3-fitq2-2.73bpw/   (Recommended, 13.7 GiB)\n"
                      << "       models/drama3-fitq2-4.00bpw/   (High-fidelity, 18.6 GiB)\n"
                      << "  2. Double-click say-a (or run ./say-a) again to start Server Console automatically.\n\n";
            print_usage();
            pause_if_explorer_console();
            return 0;
        }
        try {
            ServeOptions sopts;
            apply_serve_env_defaults(sopts);
            sopts.ckpt_dir = found_ckpt;
            sopts.models_dir = discovered_models_dir;
            sopts.codec_path = resolve_default_codec_path(
                sopts.ckpt_dir, {sopts.models_dir, exe_dir / "models", exe_dir});
            sopts.open_browser = should_auto_open_browser();
            std::cout << "[Say-A] Auto-detected checkpoint: " << path_to_utf8(sopts.ckpt_dir) << "\n";
            return run_http_server(sopts);
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            pause_if_explorer_console();
            return 1;
        }
    }

    const std::string cmd = path_to_utf8(args[1]);
    try {
        if (cmd == "--help" || cmd == "-h" || cmd == "help") {
            print_usage();
            return 0;
        }
        if (cmd == "--version" || cmd == "-v") {
#ifndef SAY_A_VERSION_STR
#define SAY_A_VERSION_STR "1.0.0"
#endif
            std::cout << "say-a " << SAY_A_VERSION_STR << " (native " << gpu_backend_name()
                      << " standalone TTS engine, CC BY-NC-SA 4.0)\n";
            return 0;
        }
        if (cmd == "devices") {
            const HostMemoryInfo host = query_host_memory();
            if (host.valid) {
                std::cout << std::fixed << std::setprecision(2)
                          << "Host RAM: avail=" << bytes_to_gib(host.avail_phys_bytes)
                          << "/" << bytes_to_gib(host.total_phys_bytes) << " GiB"
                          << " | pinned_cap=" << (host.recommended_pinned_cap_bytes() / (1024.0 * 1024.0)) << " MiB\n";
            }
            const GpuProbeResult probe = probe_all_gpus();
            if (probe.status != ProbeStatus::Ready) {
                std::cerr << probe.diagnostic << "\n";
                return 1;
            }
            std::cout << std::fixed << std::setprecision(2);
            for (const auto& g : probe.gpus) {
                std::cout << (g.is_hip ? "hip:" : "cuda:") << g.index << " | " << g.name
                          << " | " << g.arch_name
                          << " | " << (g.is_hip ? "CUs=" : "SMs=") << g.sms
                          << " | wave=" << g.wave_size
                          << (g.integrated ? " | UMA" : "")
#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
                          << " | driver=" << (g.tcc_driver ? "TCC" : "WDDM");
#else
                          << " | backend=" << gpu_backend_name();
#endif
                if (g.cuda_mem_valid) {
                    std::cout << " | VRAM free=" << bytes_to_gib(g.free_bytes)
                              << "/" << bytes_to_gib(g.total_bytes) << " GiB";
                } else {
                    std::cout << " | VRAM error=" << cudaGetErrorString(g.last_error);
                }
                if (g.dxgi_valid) {
                    std::cout << " | DXGI local=" << bytes_to_gib(g.dxgi_local_usage)
                              << "/" << bytes_to_gib(g.dxgi_local_budget) << " GiB"
                              << " (nonlocal=" << bytes_to_gib(g.dxgi_nonlocal_usage) << " GiB)";
                }
                std::cout << " | safe_headroom=" << bytes_to_gib(g.safe_available_vram()) << " GiB\n";
            }
            return 0;
        }
        if (cmd == "selftest") {
            int dev_idx = -1;
            for (size_t i = 2; i < args.size(); ++i) {
                const std::string a = path_to_utf8(args[i]);
                if (a == "--device") {
                    if (i + 1 >= args.size() || !parse_int_strict(path_to_utf8(args[++i]), dev_idx) || dev_idx < 0) {
                        std::cerr << "Invalid or missing non-negative integer for --device\n";
                        return 2;
                    }
                } else {
                    std::cerr << "Unknown selftest option: " << a << "\n";
                    return 2;
                }
            }
            return run_selftest(dev_idx);
        }
        if (cmd == "inspect" && args.size() >= 3) {
            bool check_headers = false;
            for (size_t i = 3; i < args.size(); ++i) {
                const std::string a = path_to_utf8(args[i]);
                if (a == "--headers") {
                    check_headers = true;
                } else {
                    std::cerr << "Unknown inspect option: " << a << "\n";
                    return 2;
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            Fitq2Checkpoint ckpt;
            ckpt.open(args[2]);
            if (check_headers) {
                ckpt.validate_all_headers();
            }
            const std::string info = ckpt.summary(true);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0
            ).count();
            std::cout << info << "\n"
                      << (check_headers ? "Metadata + all physical tensor headers validated" : "Metadata parsed & shards mapped")
                      << " in " << std::fixed << std::setprecision(1) << ms << " ms\n";
            return 0;
        }
        if (cmd == "synth") {
            return run_synth(args);
        }
        if (cmd == "serve") {
            ServeOptions sopts;
            apply_serve_env_defaults(sopts);
            sopts.open_browser = should_auto_open_browser();
            auto append_allow_csv = [&](const std::string& csv) {
                size_t pos = 0;
                while (pos < csv.size()) {
                    size_t c = csv.find(',', pos);
                    if (c == std::string::npos) c = csv.size();
                    std::string item = csv.substr(pos, c - pos);
                    size_t s = item.find_first_not_of(" \t\r\n");
                    if (s != std::string::npos) {
                        size_t e = item.find_last_not_of(" \t\r\n");
                        sopts.allow_ips.push_back(item.substr(s, e - s + 1));
                    }
                    pos = c + 1;
                }
            };
            for (size_t i = 2; i < args.size(); ++i) {
                const std::string a = path_to_utf8(args[i]);
                auto need_next = [&](const char* opt_name) -> const std::filesystem::path& {
                    if (i + 1 >= args.size()) {
                        throw std::runtime_error(std::string("Missing value for ") + opt_name);
                    }
                    return args[++i];
                };
                if (a == "-m" || a == "--model") {
                    sopts.ckpt_dir = need_next("--model");
                } else if (a == "--codec") {
                    sopts.codec_path = need_next("--codec");
                } else if (a == "--ref-dir") {
                    sopts.ref_dir = need_next("--ref-dir");
                } else if (a == "--host") {
                    sopts.host = path_to_utf8(need_next("--host"));
                } else if (a == "--port") {
                    if (!parse_int_strict(path_to_utf8(need_next("--port")), sopts.port) ||
                        sopts.port <= 0 || sopts.port > 65535) {
                        throw std::runtime_error("Invalid --port");
                    }
                } else if (a == "--models-dir") {
                    sopts.models_dir = need_next("--models-dir");
                } else if (a == "--api-key") {
                    sopts.api_key = path_to_utf8(need_next("--api-key"));
                } else if (a == "--allow-ip") {
                    append_allow_csv(path_to_utf8(need_next("--allow-ip")));
                } else if (a == "--trust-proxy") {
                    sopts.trust_proxy = true;
                } else if (a == "--allow-unauthenticated-lan") {
                    sopts.allow_unauthenticated_lan = true;
                } else if (a == "--cloudflare-tunnel") {
                    sopts.cloudflare_tunnel = true;
                } else if (a == "--no-cloudflare-tunnel") {
                    sopts.cloudflare_tunnel = false;
                } else if (a == "--cloudflared-bin") {
                    sopts.cloudflared_bin = path_to_utf8(need_next("--cloudflared-bin"));
                } else if (a == "--device") {
                    if (!parse_int_strict(path_to_utf8(need_next("--device")), sopts.device_index) ||
                        sopts.device_index < 0) {
                        throw std::runtime_error("Invalid --device");
                    }
                } else if (a == "--vram-cap") {
                    int mib = 0;
                    if (!parse_int_strict(path_to_utf8(need_next("--vram-cap")), mib) || mib < 1024) {
                        throw std::runtime_error("--vram-cap must be integer >= 1024 MiB");
                    }
                    sopts.plan_req.vram_budget_override = static_cast<uint64_t>(mib) << 20;
                } else if (a == "--max-seq-len") {
                    if (!parse_int_strict(path_to_utf8(need_next("--max-seq-len")), sopts.plan_req.max_seq_len) ||
                        sopts.plan_req.max_seq_len < 512 || sopts.plan_req.max_seq_len > 16384) {
                        throw std::runtime_error("--max-seq-len must be integer in [512, 16384]");
                    }
                } else if (a == "--dtype") {
                    const std::string dv = path_to_utf8(need_next("--dtype"));
                    if (dv == "auto") sopts.plan_req.requested_dtype = -1;
                    else if (dv == "bf16") sopts.plan_req.requested_dtype = DTYPE_BF16;
                    else if (dv == "fp16") sopts.plan_req.requested_dtype = DTYPE_FP16;
                    else throw std::runtime_error("Invalid --dtype");
                } else if (a == "--dac-device") {
                    const std::string dv = path_to_utf8(need_next("--dac-device"));
                    if (dv == "auto") sopts.dac_device = CodecDevice::Auto;
                    else if (dv == "cuda" || dv == "hip" || dv == "gpu") sopts.dac_device = CodecDevice::Cuda;
                    else if (dv == "cpu") sopts.dac_device = CodecDevice::Cpu;
                    else throw std::runtime_error("Invalid --dac-device");
                } else if (a == "--dac-fp32") {
                    sopts.dac_fp32 = true;
                } else if (a == "--dac-chunk") {
                    if (!parse_int_strict(path_to_utf8(need_next("--dac-chunk")), sopts.dac_chunk_frames) ||
                        sopts.dac_chunk_frames <= 0) {
                        throw std::runtime_error("Invalid --dac-chunk");
                    }
                } else if (a == "--no-graph") {
                    sopts.use_cuda_graph = false;
                } else if (a == "--no-fuse") {
                    sopts.plan_req.allow_fusion = false;
                } else if (a == "--open-browser") {
                    sopts.open_browser = true;
                } else if (a == "--no-open-browser") {
                    sopts.open_browser = false;
                } else {
                    throw std::runtime_error("Unknown serve option: " + a);
                }
            }
            if (sopts.ckpt_dir.empty()) {
                std::filesystem::path discovered_models_dir;
                sopts.ckpt_dir = auto_discover_first_checkpoint(exe_dir, sopts.models_dir, discovered_models_dir);
                if (sopts.ckpt_dir.empty()) {
                    throw std::runtime_error("serve requires -m <ckpt_dir> (or place a valid checkpoint inside models/)");
                }
                if (sopts.models_dir.empty()) {
                    sopts.models_dir = discovered_models_dir;
                }
                std::cout << "[Say-A] Auto-detected checkpoint: " << path_to_utf8(sopts.ckpt_dir) << "\n";
            }
            if (sopts.codec_path.empty()) {
                sopts.codec_path = resolve_default_codec_path(
                    sopts.ckpt_dir, {sopts.models_dir, exe_dir / "models", exe_dir});
            }
            return run_http_server(sopts);
        }
        print_usage();
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<std::filesystem::path> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }
    return run_cli(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::filesystem::path> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }
    return run_cli(args);
}
#endif
