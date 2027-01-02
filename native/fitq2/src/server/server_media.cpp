// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <cwctype>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace say_a::fitq2::server_internal {

EncodedCodes ServerRuntime::get_or_encode_ref(const std::vector<float>& pcm) {
    const uint64_t h = fnv1a_64(pcm.data(), pcm.size() * sizeof(float));
    auto it = ref_cache.find(h);
    if (it != ref_cache.end()) {
        return it->second;
    }
    EncodedCodes ec = enc_codec.encode_pcm(pcm.data(), pcm.size());
    refresh_dac_snapshot(this);
    while (ref_cache.size() >= server_limits::kRefCacheCapacity && !ref_cache_order.empty()) {
        const uint64_t evict_key = ref_cache_order.front();
        ref_cache_order.pop_front();
        auto eit = ref_cache.find(evict_key);
        if (eit != ref_cache.end()) {
            const size_t ev_b = eit->second.codes.size() * sizeof(int32_t);
            const size_t cur_b = ref_cache_bytes_atomic_.load(std::memory_order_relaxed);
            ref_cache_bytes_atomic_.store((cur_b > ev_b) ? (cur_b - ev_b) : 0u, std::memory_order_relaxed);
            ref_cache.erase(eit);
        }
    }
    const size_t add_b = ec.codes.size() * sizeof(int32_t);
    ref_cache.emplace(h, ec);
    ref_cache_order.push_back(h);
    ref_cache_bytes_atomic_.fetch_add(add_b, std::memory_order_relaxed);
    ref_cache_entries_atomic_.store(ref_cache.size(), std::memory_order_relaxed);
    return ec;
}

size_t ServerRuntime::clear_all_caches_locked() noexcept {
    size_t freed_bytes = ref_cache_bytes_atomic_.load(std::memory_order_relaxed);
    ref_cache.clear();
    ref_cache_order.clear();
    ref_cache_bytes_atomic_.store(0, std::memory_order_relaxed);
    ref_cache_entries_atomic_.store(0, std::memory_order_relaxed);
    if (engine) {
        freed_bytes += engine->prefix_cache_bytes();
        engine->clear_prefix_cache();
    }
    release_unused_host_memory();
    return freed_bytes;
}

// Strict Base64 decoder enforcing padding, trailing-data rejection, and decoded size cap (P1-03).
bool base64_decode(const std::string& in, std::vector<uint8_t>& out, size_t max_decoded_bytes) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    const size_t reserve_n = (max_decoded_bytes > 0)
                                 ? std::min<size_t>((in.size() * 3) / 4, max_decoded_bytes)
                                 : (in.size() * 3) / 4;
    out.reserve(reserve_n);

    uint32_t quad[4] = {0, 0, 0, 0};
    int qlen = 0;
    int pad_count = 0;
    bool saw_pad = false;

    auto emit_quad = [&]() -> bool {
        const size_t add = (pad_count == 0) ? 3u : (pad_count == 1 ? 2u : 1u);
        if (max_decoded_bytes > 0 && out.size() + add > max_decoded_bytes) return false;
        out.push_back(static_cast<uint8_t>((quad[0] << 2) | (quad[1] >> 4)));
        if (pad_count < 2) {
            out.push_back(static_cast<uint8_t>(((quad[1] & 0x0Fu) << 4) | (quad[2] >> 2)));
        }
        if (pad_count == 0) {
            out.push_back(static_cast<uint8_t>(((quad[2] & 0x03u) << 6) | quad[3]));
        }
        qlen = 0;
        pad_count = 0;
        return true;
    };

    for (unsigned char c : in) {
        if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        if (c == '=') {
            if (qlen < 2 || pad_count >= 2) return false;
            saw_pad = true;
            quad[qlen++] = 0;
            pad_count++;
            if (qlen == 4) {
                if (!emit_quad()) return false;
            }
            continue;
        }
        if (saw_pad) return false; // Trailing non-whitespace data after '=' padding.
        int8_t v = kDec[c];
        if (v < 0) return false;
        quad[qlen++] = static_cast<uint32_t>(v);
        if (qlen == 4) {
            if (!emit_quad()) return false;
        }
    }
    if (qlen == 1) return false;
    if (qlen == 2) {
        if (saw_pad) return false;
        quad[2] = 0;
        quad[3] = 0;
        pad_count = 2;
        if (!emit_quad()) return false;
    } else if (qlen == 3) {
        if (saw_pad) return false;
        quad[3] = 0;
        pad_count = 1;
        if (!emit_quad()) return false;
    }
    return true;
}

std::string base64_encode(const void* data, size_t len) {
    static constexpr char kEnc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* p = static_cast<const uint8_t*>(data);
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t v = (static_cast<uint32_t>(p[i]) << 16) |
                           (static_cast<uint32_t>(p[i + 1]) << 8) |
                           static_cast<uint32_t>(p[i + 2]);
        out.push_back(kEnc[(v >> 18) & 63]);
        out.push_back(kEnc[(v >> 12) & 63]);
        out.push_back(kEnc[(v >> 6) & 63]);
        out.push_back(kEnc[v & 63]);
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(p[i]) << 16;
        out.push_back(kEnc[(v >> 18) & 63]);
        out.push_back(kEnc[(v >> 12) & 63]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(p[i]) << 16) | (static_cast<uint32_t>(p[i + 1]) << 8);
        out.push_back(kEnc[(v >> 18) & 63]);
        out.push_back(kEnc[(v >> 12) & 63]);
        out.push_back(kEnc[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

std::vector<uint8_t> build_wav_bytes_pcm16(const std::vector<int16_t>& pcm16, int sample_rate) {
    const uint32_t data_bytes = static_cast<uint32_t>(pcm16.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate) * 2u;
    std::vector<uint8_t> out(44u + data_bytes);
    auto put32 = [&](size_t off, uint32_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    auto put16 = [&](size_t off, uint16_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    std::memcpy(out.data() + 0, "RIFF", 4);
    put32(4, riff_size);
    std::memcpy(out.data() + 8, "WAVEfmt ", 8);
    put32(16, 16u);
    put16(20, 1u);
    put16(22, 1u);
    put32(24, static_cast<uint32_t>(sample_rate));
    put32(28, byte_rate);
    put16(32, 2u);
    put16(34, 16u);
    std::memcpy(out.data() + 36, "data", 4);
    put32(40, data_bytes);
    if (data_bytes > 0) {
        std::memcpy(out.data() + 44, pcm16.data(), data_bytes);
    }
    return out;
}

// Canonical directory containment check preventing symlink escape outside allowed roots (P1-05/P1-06).
bool is_path_within_root(const std::filesystem::path& candidate, const std::filesystem::path& root) {
    std::error_code ec1, ec2;
    const auto canon_root = std::filesystem::weakly_canonical(root, ec1);
    const auto canon_cand = std::filesystem::weakly_canonical(candidate, ec2);
    if (ec1 || ec2) return false;
    auto rit = canon_root.begin();
    auto cit = canon_cand.begin();
    for (; rit != canon_root.end(); ++rit, ++cit) {
        if (cit == canon_cand.end() || *cit != *rit) return false;
    }
    return true;
}

std::string clean_model_display_name(const std::filesystem::path& ckpt_dir) {
    std::string s = path_to_utf8(ckpt_dir.filename());
    if (s.empty()) s = path_to_utf8(ckpt_dir.parent_path().filename());
    for (std::string_view suf : server_limits::kModelSuffixStripOrder) {
        if (s.size() > suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf.data(), suf.size()) == 0) {
            s.erase(s.size() - suf.size());
            break;
        }
    }
    return s.empty() ? std::string("drama3-fitq2") : s;
}

// Enforce checkpoint codebook count == native DAC codebook count before loading/streaming (P0-05).
void validate_checkpoint_codec_compat(const Drama3Config& cfg) {
    if (cfg.tower.num_codebooks != kCodecNumCodebooks) {
        throw std::invalid_argument(
            "Checkpoint codebook count (" + std::to_string(cfg.tower.num_codebooks) +
            ") is incompatible with native codec (" + std::to_string(kCodecNumCodebooks) + ")");
    }
}

void refresh_dac_snapshot(ServerRuntime* rt) {
    std::string summary = rt->dec_codec.device_summary();
    if (rt->enc_codec.has_encoder()) {
        const char* enc_lbl = rt->enc_codec.using_cuda() ? "enc=gpu" : "enc=cpu";
        const auto pos = summary.find("enc=off");
        if (pos != std::string::npos) {
            summary.replace(pos, 7, enc_lbl);
        } else {
            summary += rt->enc_codec.using_cuda() ? " (enc=gpu)" : " (enc=cpu)";
        }
    }
    std::lock_guard<std::mutex> ilk(rt->info_mutex);
    rt->info.dac = std::move(summary);
}

void reload_ref_encoder_for_current_vram(ServerRuntime* rt) {
    bool want_gpu = false;
    uint64_t enc_budget = 0;

    if (rt->opts.dac_device != CodecDevice::Cpu &&
        rt->model &&
        rt->model->plan.offloaded_moe_layers == 0) {
        size_t free_b = 0, total_b = 0;
        {
            CudaDeviceGuard cg(rt->device_idx);
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        uint64_t effective_free = static_cast<uint64_t>(free_b);
        if (rt->enc_codec.has_encoder() && rt->enc_codec.using_cuda()) {
            effective_free += (794ull << 20);
        }
        if (rt->opts.plan_req.vram_budget_override > 0) {
            const uint64_t dec_est =
                rt->dec_codec.using_cuda() ? estimated_dac_decoder_vram_bytes(rt->opts.dac_fp32) : 0ull;
            const uint64_t used_est = rt->model->plan.estimated_peak_vram_bytes + dec_est;
            const uint64_t cap_rem = (rt->opts.plan_req.vram_budget_override > used_est)
                                         ? (rt->opts.plan_req.vram_budget_override - used_est)
                                         : 0ull;
            effective_free = std::min(effective_free, cap_rem);
        }
        // ~794 MiB encoder weights + ~1.3 GiB 30s peak activations + safety margin.
        // On shared GPUs (competing workload detected), require larger spare headroom to prevent contention.
        const uint64_t min_free_for_gpu_enc =
            rt->model->plan.gpu_shared_detected ? (3584ull << 20) : (2662ull << 20);
        if (effective_free >= min_free_for_gpu_enc) {
            want_gpu = true;
            enc_budget = effective_free;
        }
    }

    if (rt->enc_codec.has_encoder() && (rt->enc_codec.using_cuda() == want_gpu)) {
        refresh_dac_snapshot(rt);
        return;
    }

    rt->enc_codec.reset();
    CodecLoadOptions enc_opt;
    enc_opt.device = want_gpu ? CodecDevice::Auto : CodecDevice::Cpu;
    enc_opt.cuda_device = rt->device_idx;
    enc_opt.load_encoder = true;
    enc_opt.load_decoder = false;
    enc_opt.max_encoder_samples = 30ull * kCodecSampleRate;
    enc_opt.vram_budget_override = want_gpu ? enc_budget : 0;
    rt->enc_codec.load(rt->opts.codec_path, enc_opt);
    refresh_dac_snapshot(rt);
}

// UB-free, overflow-safe reference audio trimming and post-trim cap (P0-4).
void apply_ref_trim_and_cap(std::vector<float>& pcm, double start_sec, double end_sec) {
    if (!std::isfinite(start_sec) || !std::isfinite(end_sec) || start_sec < 0.0 || end_sec < 0.0) {
        throw std::invalid_argument("invalid reference trim range: start_sec and end_sec must be >= 0");
    }
    if (end_sec > 0.0 && end_sec <= start_sec) {
        throw std::invalid_argument("invalid reference trim range: end_sec must be greater than start_sec");
    }
    const size_t n = pcm.size();
    const double sr = static_cast<double>(kCodecSampleRate);
    const double dur_sec = static_cast<double>(n) / sr;
    const double clamped_start = std::min(start_sec, dur_sec);
    const double clamped_end = (end_sec > 0.0) ? std::min(end_sec, dur_sec) : dur_sec;

    const size_t i0 = (clamped_start > 0.0)
                          ? std::min<size_t>(n, static_cast<size_t>(std::llround(clamped_start * sr)))
                          : 0u;
    size_t i1 = (end_sec > 0.0)
                    ? std::min<size_t>(n, static_cast<size_t>(std::llround(clamped_end * sr)))
                    : n;
    constexpr size_t kMinRefSamples = static_cast<size_t>(kCodecSampleRate) / 5u; // 0.2s minimum
    const size_t max_ref_samples = static_cast<size_t>(std::llround(server_limits::kMaxRefSec * sr));
    if (i1 <= i0 || (i1 - i0) < kMinRefSamples) {
        throw std::invalid_argument("trimmed reference audio is shorter than 0.2s");
    }
    i1 = std::min<size_t>(i1, i0 + max_ref_samples);
    if (i0 > 0 || i1 < n) {
        std::vector<float> sliced(
            pcm.begin() + static_cast<std::ptrdiff_t>(i0),
            pcm.begin() + static_cast<std::ptrdiff_t>(i1));
        pcm.swap(sliced);
    }
}

// TOCTOU-free confined regular-file read: validates symlink/reparse containment and size on the open FD/HANDLE (P1-19).
bool read_confined_regular_file(
    const std::filesystem::path& root_dir,
    const std::filesystem::path& target_path,
    size_t max_bytes,
    std::vector<uint8_t>& out,
    bool& out_too_large
) {
    out.clear();
    out_too_large = false;
    if (root_dir.empty() || target_path.empty() || max_bytes == 0) return false;

#ifndef _WIN32
    const auto norm_root = root_dir.lexically_normal();
    const auto norm_target = target_path.lexically_normal();
    const auto rel = norm_target.lexically_relative(norm_root);
    if (rel.empty() || rel.is_absolute()) return false;

    std::vector<std::string> comps;
    for (const auto& part : rel) {
        const std::string s = part.string();
        if (s.empty() || s == ".") continue;
        if (s == "..") return false;
        comps.push_back(s);
    }
    if (comps.empty()) return false;

    int dir_fd = ::open(norm_root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return false;

    for (size_t i = 0; i + 1 < comps.size(); ++i) {
        int next_fd = ::openat(dir_fd, comps[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        ::close(dir_fd);
        if (next_fd < 0) return false;
        dir_fd = next_fd;
    }

    int file_fd = ::openat(dir_fd, comps.back().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    ::close(dir_fd);
    if (file_fd < 0) return false;

    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } closer{file_fd};

    struct stat st{};
    if (::fstat(file_fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (st.st_size <= 0) return false;
    if (static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        out_too_large = true;
        return false;
    }

    out.reserve(static_cast<size_t>(st.st_size));
    uint8_t buf[65536];
    while (true) {
        const ssize_t n = ::read(file_fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            out.clear();
            return false;
        }
        if (n == 0) break;
        if (out.size() + static_cast<size_t>(n) > max_bytes) {
            out.clear();
            out_too_large = true;
            return false;
        }
        out.insert(out.end(), buf, buf + n);
    }
    return !out.empty();
#else
    auto get_final_path_w = [](HANDLE h, std::wstring& dst) -> bool {
        DWORD need = GetFinalPathNameByHandleW(h, nullptr, 0, FILE_NAME_NORMALIZED);
        if (need == 0) return false;
        dst.resize(need);
        DWORD got = GetFinalPathNameByHandleW(h, dst.data(), need, FILE_NAME_NORMALIZED);
        if (got == 0 || got >= need) return false;
        dst.resize(got);
        return true;
    };
    auto lower_w = [](std::wstring s) {
        for (auto& ch : s) ch = static_cast<wchar_t>(std::towlower(ch));
        return s;
    };

    const auto norm_root_w = normalize_win32_long_path(root_dir);
    HANDLE h_root = CreateFileW(
        norm_root_w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h_root == INVALID_HANDLE_VALUE) return false;
    std::wstring root_final;
    const bool root_ok = get_final_path_w(h_root, root_final);
    CloseHandle(h_root);
    if (!root_ok || root_final.empty()) return false;

    const auto norm_target_w = normalize_win32_long_path(target_path);
    HANDLE h_file = CreateFileW(
        norm_target_w.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h_file == INVALID_HANDLE_VALUE) return false;
    struct HandleCloser {
        HANDLE h;
        ~HandleCloser() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    } hcloser{h_file};

    BY_HANDLE_FILE_INFORMATION bhfi{};
    if (!GetFileInformationByHandle(h_file, &bhfi)) return false;
    if (bhfi.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) return false;

    std::wstring file_final;
    if (!get_final_path_w(h_file, file_final)) return false;
    std::wstring root_lc = lower_w(root_final);
    if (!root_lc.empty() && root_lc.back() != L'\\') root_lc.push_back(L'\\');
    const std::wstring file_lc = lower_w(file_final);
    if (file_lc.size() <= root_lc.size() || file_lc.compare(0, root_lc.size(), root_lc) != 0) {
        return false;
    }

    const uint64_t fsz = (static_cast<uint64_t>(bhfi.nFileSizeHigh) << 32) |
                         static_cast<uint64_t>(bhfi.nFileSizeLow);
    if (fsz == 0) return false;
    if (fsz > static_cast<uint64_t>(max_bytes)) {
        out_too_large = true;
        return false;
    }

    out.reserve(static_cast<size_t>(fsz));
    uint8_t buf[65536];
    while (true) {
        DWORD got = 0;
        if (!ReadFile(h_file, buf, static_cast<DWORD>(sizeof(buf)), &got, nullptr)) {
            out.clear();
            return false;
        }
        if (got == 0) break;
        if (out.size() + static_cast<size_t>(got) > max_bytes) {
            out.clear();
            out_too_large = true;
            return false;
        }
        out.insert(out.end(), buf, buf + got);
    }
    return !out.empty();
#endif
}

// In-memory WAV decode (zero temp files, zero TOCTOU race).
static std::vector<float> decode_wav_bytes_to_44k(const std::vector<uint8_t>& wav_bytes) {
    if (wav_bytes.size() < 44 || wav_bytes.size() > server_limits::kMaxRefWavBytes ||
        std::memcmp(wav_bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(wav_bytes.data() + 8, "WAVE", 4) != 0) {
        throw std::invalid_argument("invalid WAV header or file exceeds size limit");
    }
    try {
        return load_wav_mono_at_rate_from_bytes(
            wav_bytes.data(), wav_bytes.size(), kCodecSampleRate, "uploaded_wav");
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception& ex) {
        std::cerr << "[Say-A Native Serve] Reference WAV decode failed: " << ex.what() << "\n";
        throw std::invalid_argument("invalid or unsupported WAV reference audio");
    }
}

std::vector<ReferenceTurn> encode_ref_inputs(
    const std::vector<RefInputSpec>& specs,
    ServerRuntime* rt,
    const ScriptPlan* plan,
    uint64_t req_id,
    SockFd fd,
    bool* out_cancelled
) {
    if (out_cancelled) *out_cancelled = false;
    if (specs.empty()) return {};

    // Phase 1: Resolve audio, trim, transcript fallback, and effective ownership consistently BEFORE
    // counting per-speaker limits or running expensive GPU/CPU DAC encoding (P0-04).
    const bool is_unstructured = (plan != nullptr && !plan->is_structured);
    if (is_unstructured && specs.size() > server_limits::kMaxRefs) {
        throw std::invalid_argument(
            "at most " + std::to_string(server_limits::kMaxRefs) +
            " references are supported for single-speaker (unstructured) synthesis");
    }

    std::unordered_set<int> needed_speakers;
    if (plan != nullptr && plan->is_structured) {
        for (const auto& tk : plan->takes) needed_speakers.insert(tk.speaker_id);
    }

    struct PreparedRef {
        std::vector<float> pcm;
        std::string text;
        int owner = 0;
        bool active = true;
    };
    std::vector<PreparedRef> prepared(specs.size());
    std::unordered_map<int, size_t> per_speaker_counts;

    for (size_t i = 0; i < specs.size(); ++i) {
        if ((req_id != 0 && is_request_cancelled(rt, req_id)) ||
            (fd != kInvalidSock && is_socket_disconnected(fd))) {
            if (out_cancelled) *out_cancelled = true;
            return {};
        }
        const auto& sp = specs[i];
        PreparedRef pr;
        pr.text = sp.text;

        const RefPreset* rp = nullptr;
        if (!sp.preset.empty()) {
            for (const auto& r : rt->refs) {
                if (r.name == sp.preset) {
                    rp = &r;
                    break;
                }
            }
            if (!rp) throw std::invalid_argument("unknown ref preset: " + sp.preset);
        }

        const double eff_start_sec = sp.start_sec;
        const double eff_end_sec = sp.end_sec;

        // Decode audio & resolve preset transcript fallback first so ownership inference uses
        // the exact final transcript that will be passed to the prompt builder (P0-04).
        if (!sp.pcm16_b64.empty()) {
            std::vector<uint8_t> raw_i16;
            if (!base64_decode(sp.pcm16_b64, raw_i16, server_limits::kMaxRefPcm16Bytes) ||
                raw_i16.size() < 32 || (raw_i16.size() & 1)) {
                throw std::invalid_argument("invalid base64 PCM16 reference audio");
            }
            const size_t max_samples = static_cast<size_t>(std::llround(server_limits::kMaxWavDecodeSec * kCodecSampleRate));
            const size_t ns = std::min<size_t>(raw_i16.size() / 2, max_samples);
            pr.pcm.resize(ns);
            const auto* p16 = reinterpret_cast<const int16_t*>(raw_i16.data());
            for (size_t j = 0; j < ns; ++j) pr.pcm[j] = static_cast<float>(p16[j]) / 32768.0f;
        } else if (!sp.wav_b64.empty()) {
            std::vector<uint8_t> raw_wav;
            if (!base64_decode(sp.wav_b64, raw_wav, server_limits::kMaxRefWavBytes) || raw_wav.size() < 44) {
                throw std::invalid_argument("invalid base64 WAV reference audio");
            }
            pr.pcm = decode_wav_bytes_to_44k(raw_wav);
        } else if (rp != nullptr) {
            std::vector<uint8_t> preset_bytes;
            bool too_large = false;
            if (!read_confined_regular_file(
                    rt->opts.ref_dir, rp->path, server_limits::kMaxRefWavBytes, preset_bytes, too_large)) {
                if (too_large) {
                    throw std::invalid_argument("ref preset exceeds maximum WAV size limit: " + sp.preset);
                }
                throw std::invalid_argument("ref preset path failed security validation: " + sp.preset);
            }
            pr.pcm = decode_wav_bytes_to_44k(preset_bytes);
            const double full_dur_sec =
                static_cast<double>(pr.pcm.size()) / static_cast<double>(kCodecSampleRate);
            const bool is_subclip_trimmed =
                (sp.start_sec > 0.05) ||
                (sp.end_sec > 0.0 && sp.end_sec < std::min(full_dur_sec, server_limits::kMaxRefSec) - 0.25);
            const bool has_body = (format_ref_text_as_speaker_0(pr.text) != "<|speaker:0|>");
            if (!has_body && !sp.no_preset_transcript && !is_subclip_trimmed && !rp->transcript.empty()) {
                pr.text = rp->transcript;
            }
        } else {
            pr.active = false;
            prepared[i] = std::move(pr);
            continue;
        }

        apply_ref_trim_and_cap(pr.pcm, eff_start_sec, eff_end_sec);
        pr.owner = (sp.speaker_id >= 0) ? sp.speaker_id : extract_speaker_id(pr.text, 0);
        if (!is_unstructured) {
            const size_t cnt = ++per_speaker_counts[pr.owner];
            if (cnt > server_limits::kMaxRefs) {
                throw std::invalid_argument(
                    "speaker " + std::to_string(pr.owner) + " exceeds maximum " +
                    std::to_string(server_limits::kMaxRefs) + " references per speaker");
            }
        }
        // Skip DAC encoding for speakers absent from a structured dialogue script (P1-65).
        if (!needed_speakers.empty() && needed_speakers.find(pr.owner) == needed_speakers.end()) {
            pr.pcm.clear();
            pr.pcm.shrink_to_fit();
            pr.active = false;
        }
        prepared[i] = std::move(pr);
    }

    // Phase 2: Run expensive DAC encoding ONLY after all ownership/trim/count checks pass (P0-04, P1-53).
    std::vector<ReferenceTurn> turns;
    turns.reserve(specs.size());
    for (auto& pr : prepared) {
        if (!pr.active) continue;
        if ((req_id != 0 && is_request_cancelled(rt, req_id)) ||
            (fd != kInvalidSock && is_socket_disconnected(fd))) {
            if (out_cancelled) *out_cancelled = true;
            return {};
        }
        EncodedCodes ec = rt->get_or_encode_ref(pr.pcm);
        ReferenceTurn turn;
        turn.text = std::move(pr.text);
        turn.codes = std::move(ec.codes);
        turn.frames = ec.num_frames;
        turn.num_codebooks = ec.num_codebooks;
        turn.speaker_id = pr.owner;
        turns.push_back(std::move(turn));
    }
    return turns;
}

static bool is_valid_fitq2_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;
    return std::filesystem::is_regular_file(dir / "fitq_manifest.json", ec) &&
           std::filesystem::is_regular_file(dir / "config.json", ec) &&
           std::filesystem::is_regular_file(dir / "tokenizer.json", ec);
}

static std::filesystem::path canonical_key(const std::filesystem::path& p) {
    std::error_code ec;
    const auto c = std::filesystem::weakly_canonical(p, ec);
    return ec ? p : c;
}

void discover_model_catalog(ServerRuntime* rt) {
    std::lock_guard<std::mutex> clk(rt->catalog_mutex);
    std::filesystem::path scan_active_dir;
    {
        std::lock_guard<std::mutex> ilk(rt->info_mutex);
        scan_active_dir = rt->active_ckpt_dir.empty() ? rt->opts.ckpt_dir : rt->active_ckpt_dir;
    }

    std::vector<ModelCatalogEntry> found;
    auto add_dir = [&](const std::filesystem::path& dir, const std::filesystem::path* required_root) {
        if (!is_valid_fitq2_dir(dir)) return;
        // Enforce root containment for discovered directories (P1-06).
        if (required_root != nullptr && !is_path_within_root(dir, *required_root)) return;
        const auto key_path = canonical_key(dir);
        for (const auto& existing : found) {
            if (canonical_key(existing.path) == key_path) return;
        }
        ModelCatalogEntry e;
        e.dir_name = path_to_utf8(dir.filename());
        e.id = clean_model_display_name(dir);
        e.path = dir;
        found.push_back(std::move(e));
    };

    std::filesystem::path scan_root = rt->opts.models_dir;
    const bool explicit_models_dir = !scan_root.empty();
    // Active checkpoint is always included (confined if --models-dir is explicit and scan_active_dir was inside it).
    add_dir(scan_active_dir, nullptr);

    if (scan_root.empty() && scan_active_dir.has_parent_path()) {
        scan_root = scan_active_dir.parent_path();
    }
    std::error_code ec;
    if (!scan_root.empty() && std::filesystem::is_directory(scan_root, ec)) {
        // Also support checkpoints extracted directly inside models/ root.
        add_dir(scan_root, explicit_models_dir ? &scan_root : nullptr);
        for (const auto& entry : std::filesystem::directory_iterator(scan_root, ec)) {
            if (entry.is_directory(ec)) {
                add_dir(entry.path(), explicit_models_dir ? &scan_root : nullptr);
            }
        }
    }

    std::unordered_map<std::string, int> id_counts;
    for (const auto& e : found) id_counts[to_lower_ascii(e.id)]++;
    for (auto& e : found) {
        if (id_counts[to_lower_ascii(e.id)] > 1) e.id = e.dir_name;
    }

    std::sort(found.begin(), found.end(), [](const ModelCatalogEntry& a, const ModelCatalogEntry& b) {
        return a.id < b.id;
    });

    std::lock_guard<std::mutex> ilk(rt->info_mutex);
    // Re-read authoritative active_ckpt_dir at publish time so concurrent model switches are never overwritten (P1-1).
    const std::filesystem::path cur_active = rt->active_ckpt_dir.empty() ? rt->opts.ckpt_dir : rt->active_ckpt_dir;
    const auto active_canon = canonical_key(cur_active);
    size_t active_idx = found.size(); // Sentinel when active checkpoint is absent from disk.
    for (size_t i = 0; i < found.size(); ++i) {
        if (canonical_key(found[i].path) == active_canon) {
            active_idx = i;
            break;
        }
    }
    rt->models = std::move(found);
    rt->active_model_idx = active_idx;
    if (active_idx < rt->models.size() && (rt->info.loaded || rt->info.model.empty())) {
        rt->info.model = rt->models[active_idx].id;
    }
}

bool is_generic_model_alias(const std::string& requested_raw) {
    const std::string lc = to_lower_ascii(trim_ascii(requested_raw));
    for (std::string_view alias : server_limits::kGenericModelAliases) {
        if (lc == alias) return true;
    }
    return false;
}

int resolve_model_entry(
    ServerRuntime* rt,
    const std::string& requested_raw,
    ModelCatalogEntry& out_entry,
    std::string& err_out,
    bool* out_used_generic_alias
) {
    if (out_used_generic_alias) *out_used_generic_alias = false;
    std::string req = trim_ascii(requested_raw);
    std::string lc = to_lower_ascii(req);
    std::lock_guard<std::mutex> ilk(rt->info_mutex);
    if (rt->models.empty()) {
        if (is_generic_model_alias(req) && rt->info.loaded && !rt->active_ckpt_dir.empty()) {
            if (out_used_generic_alias) *out_used_generic_alias = true;
            out_entry.id = rt->info.model;
            out_entry.dir_name = path_to_utf8(rt->active_ckpt_dir.filename());
            out_entry.path = rt->active_ckpt_dir;
            return 0;
        }
        err_out = "no models available";
        return -1;
    }
    // Check exact catalog ID / directory name BEFORE generic aliases (P1-60).
    if (!lc.empty()) {
        for (size_t i = 0; i < rt->models.size(); ++i) {
            if (to_lower_ascii(rt->models[i].id) == lc || to_lower_ascii(rt->models[i].dir_name) == lc) {
                out_entry = rt->models[i];
                return 0;
            }
        }
    }
    if (is_generic_model_alias(req)) {
        if (out_used_generic_alias) *out_used_generic_alias = true;
        if (rt->active_model_idx < rt->models.size()) {
            out_entry = rt->models[rt->active_model_idx];
            return 0;
        }
        if (rt->info.loaded && !rt->active_ckpt_dir.empty()) {
            out_entry.id = rt->info.model;
            out_entry.dir_name = path_to_utf8(rt->active_ckpt_dir.filename());
            out_entry.path = rt->active_ckpt_dir;
            return 0;
        }
        err_out = "active model is no longer available on disk";
        return -1;
    }
    for (const auto& ca : server_limits::kCatalogModelAliases) {
        if (lc == ca.alias) {
            lc = std::string(ca.target_id);
            break;
        }
    }
    for (size_t i = 0; i < rt->models.size(); ++i) {
        if (to_lower_ascii(rt->models[i].id) == lc || to_lower_ascii(rt->models[i].dir_name) == lc) {
            out_entry = rt->models[i];
            return 0;
        }
    }
    int partial_idx = -1;
    int partial_hits = 0;
    for (size_t i = 0; i < rt->models.size(); ++i) {
        const std::string id_lc = to_lower_ascii(rt->models[i].id);
        const std::string dn_lc = to_lower_ascii(rt->models[i].dir_name);
        if (id_lc.find(lc) != std::string::npos || dn_lc.find(lc) != std::string::npos) {
            partial_idx = static_cast<int>(i);
            partial_hits++;
        }
    }
    if (partial_hits == 1) {
        out_entry = rt->models[static_cast<size_t>(partial_idx)];
        return 0;
    }
    if (partial_hits > 1) {
        err_out = "ambiguous model selector '" + req + "'";
        return -2;
    }
    err_out = "model not found: '" + req + "'";
    return -1;
}

std::string build_available_models_json(ServerRuntime* rt) {
    std::lock_guard<std::mutex> ilk(rt->info_mutex);
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < rt->models.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(rt->models[i].id) << "\"";
    }
    oss << "]";
    return oss.str();
}

uint64_t estimated_dac_decoder_vram_bytes(bool dac_fp32) noexcept {
    return dac_fp32 ? (850ull << 20) : (480ull << 20);
}

static uint64_t subtract_dac_from_explicit_cap(uint64_t cap_bytes, bool dac_fp32) noexcept {
    if (cap_bytes == 0) return 0;
    const uint64_t dec_total = estimated_dac_decoder_vram_bytes(dac_fp32);
    constexpr uint64_t kMinBudgetFloor = 1024ull << 20;
    if (cap_bytes > dec_total + kMinBudgetFloor) {
        return cap_bytes - dec_total;
    }
    if (cap_bytes > kMinBudgetFloor) {
        return kMinBudgetFloor;
    }
    return cap_bytes;
}

void publish_plan_info_locked(ServerRuntime* rt, const std::string& model_id) {
    auto ceil_mib = [](uint64_t b) noexcept -> uint64_t {
        return (b + (1ull << 20) - 1ull) >> 20;
    };
    const bool dec_cuda = rt->dec_codec.using_cuda();
    const bool enc_cuda = rt->enc_codec.has_encoder() && rt->enc_codec.using_cuda();
    const uint64_t dec_bytes = estimated_dac_decoder_vram_bytes(rt->opts.dac_fp32);
    const uint64_t cap_mib = rt->opts.plan_req.vram_budget_override >> 20;

    std::lock_guard<std::mutex> ilk(rt->info_mutex);
    if (!model_id.empty()) {
        rt->info.model = model_id;
    }
    rt->info.vram_cap_mib = cap_mib;
    if (rt->model) {
        const auto& pl = rt->model->plan;
        rt->info.dtype = (pl.compute_dtype == DTYPE_BF16 ? "BF16" : "FP16");
        rt->info.plan = pl.summary();
        rt->info.max_seq_len = pl.max_seq_len;
        rt->info.vram_min_mib = std::max<uint64_t>(1024u, ceil_mib(pl.min_vram_bytes));
        const uint64_t full_with_dac =
            pl.full_resident_vram_bytes +
            ((rt->opts.dac_device != CodecDevice::Cpu) ? dec_bytes : 0ull);
        rt->info.vram_full_mib = ceil_mib(full_with_dac);
        uint64_t est = pl.estimated_peak_vram_bytes;
        if (dec_cuda) est += dec_bytes;
        if (enc_cuda) est += (794ull << 20);
        rt->info.vram_est_mib = ceil_mib(est);
        rt->info.resident_moe_layers = pl.resident_moe_layers;
        rt->info.total_moe_layers = static_cast<int>(pl.layers.size());
        rt->info.offloaded_tower_layers = pl.offloaded_tower_layers;
        rt->info.total_tower_layers = pl.total_tower_layers;
        rt->info.offloaded_core_layers = pl.offloaded_core_layers;
        rt->info.loaded = true;
    }
}

PlanRequest build_runtime_plan_req(ServerRuntime* rt) {
    PlanRequest preq = rt->opts.plan_req;
    preq.device_index = rt->device_idx;
    if (rt->dec_codec.using_cuda()) {
        if (preq.vram_budget_override == 0) {
            // dec_codec static weights are already deducted from live cudaMemGetInfo free_b;
            // reserve only the streaming runtime activation headroom.
            const uint64_t dec_reserve = rt->opts.dac_fp32 ? (512ull << 20) : (320ull << 20);
            size_t free_b = 0, total_b = 0;
            {
                CudaDeviceGuard cg(rt->device_idx);
                (void)cudaMemGetInfo(&free_b, &total_b);
            }
            if (free_b > dec_reserve + (1024ull << 20)) {
                preq.vram_budget_override = static_cast<uint64_t>(free_b) - dec_reserve;
            }
        } else {
            // Explicit VRAM cap covers total Say-A GPU footprint (model + GPU DAC decoder).
            preq.vram_budget_override = subtract_dac_from_explicit_cap(preq.vram_budget_override, rt->opts.dac_fp32);
        }
    }
    return preq;
}

// Pre-validates target config (P0-05) BEFORE unloading current model; tracks loaded state cleanly (P0-6).
// Uses pinned ModelCatalogEntry by value so concurrent catalog refreshes cannot invalidate indices (P0-2).
bool load_or_switch_model_locked(ServerRuntime* rt, const ModelCatalogEntry& target) {
    bool prev_was_loaded = false;
    ModelCatalogEntry prev;
    {
        std::lock_guard<std::mutex> ilk(rt->info_mutex);
        prev_was_loaded = rt->info.loaded;
        const std::filesystem::path cur_dir = rt->active_ckpt_dir.empty() ? rt->opts.ckpt_dir : rt->active_ckpt_dir;
        prev.path = cur_dir;
        prev.dir_name = path_to_utf8(cur_dir.filename());
        prev.id = (rt->active_model_idx < rt->models.size())
                      ? rt->models[rt->active_model_idx].id
                      : (rt->info.model.empty() ? clean_model_display_name(cur_dir) : rt->info.model);
        const bool same_ckpt = (canonical_key(target.path) == canonical_key(cur_dir));
        if (prev_was_loaded && same_ckpt && rt->model && rt->engine && rt->dec_codec.has_decoder()) {
            return false;
        }
    }

    // Validate target config & codec compatibility BEFORE unloading current model (P0-05).
    // If --models-dir is explicitly configured, re-validate canonical confinement before disk reload (P1-2).
    if (!rt->opts.models_dir.empty() && !is_path_within_root(target.path, rt->opts.models_dir)) {
        throw std::invalid_argument("checkpoint path escapes configured --models-dir");
    }
    Drama3Config validated_target_cfg = Drama3Config::load_from_file(target.path / "config.json");
    validate_checkpoint_codec_compat(validated_target_cfg);

    {
        std::lock_guard<std::mutex> ilk(rt->info_mutex);
        rt->info.loaded = false;
    }

    const auto t0 = Clock::now();
    std::cout << "[Say-A Native Serve] Switching model -> " << target.id << " (" << path_to_utf8(target.path) << ")...\n" << std::flush;

    if (rt->enc_codec.using_cuda()) {
        rt->enc_codec.reset();
    }
    {
        std::unique_ptr<Drama3Engine> old_eng;
        std::shared_ptr<Drama3Model> old_mod;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            old_eng = std::move(rt->engine);
            old_mod = std::move(rt->model);
        }
    }
    release_unused_host_memory();
    {
        CudaDeviceGuard cg(rt->device_idx);
        (void)cudaDeviceSynchronize();
    }

    auto load_entry = [&](const ModelCatalogEntry& entry, const Drama3Config* preloaded_cfg) {
        // Re-validate canonical --models-dir confinement on every disk load, including rollback (P1-2).
        if (!rt->opts.models_dir.empty() && !is_path_within_root(entry.path, rt->opts.models_dir)) {
            throw std::invalid_argument("checkpoint path escapes configured --models-dir");
        }
        // Restore DAC decoder if lost during a previous failed GPU switch/rollback (P1-8).
        if (!rt->dec_codec.has_decoder()) {
            CodecLoadOptions dec_opt;
            dec_opt.device = rt->opts.dac_device;
            dec_opt.cuda_device = rt->device_idx;
            dec_opt.load_encoder = false;
            dec_opt.load_decoder = true;
            dec_opt.decode_fp32 = rt->opts.dac_fp32;
            dec_opt.vram_budget_override = rt->opts.plan_req.vram_budget_override;
            rt->dec_codec.load(rt->opts.codec_path, dec_opt);
            refresh_dac_snapshot(rt);
        }
        Drama3Config new_cfg = preloaded_cfg ? *preloaded_cfg : Drama3Config::load_from_file(entry.path / "config.json");
        validate_checkpoint_codec_compat(new_cfg);
        Qwen3Tokenizer new_tok;
        new_tok.load_from_file(entry.path / "tokenizer.json");
        PlanRequest preq = build_runtime_plan_req(rt);
        std::shared_ptr<Drama3Model> new_model = load_drama3_model(entry.path, preq);
        auto new_engine = std::make_unique<Drama3Engine>(new_model);

        rt->cfg = std::move(new_cfg);
        rt->tok = std::move(new_tok);
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            rt->model = std::move(new_model);
            rt->engine = std::move(new_engine);
        }
        rt->opts.ckpt_dir = entry.path;
        reload_ref_encoder_for_current_vram(rt);
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            rt->active_ckpt_dir = entry.path;
            const auto entry_canon = canonical_key(entry.path);
            size_t matched_idx = rt->models.size();
            for (size_t mi = 0; mi < rt->models.size(); ++mi) {
                if (canonical_key(rt->models[mi].path) == entry_canon) {
                    matched_idx = mi;
                    break;
                }
            }
            rt->active_model_idx = matched_idx;
        }
        publish_plan_info_locked(rt, entry.id);
    };

    try {
        load_entry(target, &validated_target_cfg);
    } catch (const std::exception& ex) {
        std::cerr << "[Say-A Native Serve] Switch to " << target.id << " failed: " << ex.what() << "\n";
        // Release any partially loaded target state before rollback so previous model gets full VRAM (P1-16).
        if (rt->enc_codec.using_cuda()) rt->enc_codec.reset();
        {
            std::unique_ptr<Drama3Engine> old_eng;
            std::shared_ptr<Drama3Model> old_mod;
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                old_eng = std::move(rt->engine);
                old_mod = std::move(rt->model);
            }
        }
        release_unused_host_memory();
        {
            CudaDeviceGuard cg(rt->device_idx);
            (void)cudaDeviceSynchronize();
        }
        if (prev_was_loaded) {
            std::cerr << "[Say-A Native Serve] Attempting rollback to previous model " << prev.id << "...\n";
            try {
                load_entry(prev, nullptr);
            } catch (const std::exception& rb_ex) {
                std::cerr << "[Say-A Native Serve] Rollback to " << prev.id << " also failed: " << rb_ex.what() << "\n";
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                rt->info.loaded = false;
                rt->info.model = "(unloaded)";
                rt->info.plan = "unloaded after failed model switch";
            }
            refresh_dac_snapshot(rt);
        } else {
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                rt->info.loaded = false;
                rt->info.model = "(unloaded)";
                rt->info.plan = "unloaded after failed model load";
            }
            refresh_dac_snapshot(rt);
        }
        throw;
    }

    const double el_s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "[Say-A Native Serve] Switched to " << target.id << " in "
              << std::fixed << std::setprecision(2) << el_s << " s | "
              << rt->model->plan.summary()
              << " | enc=" << rt->enc_codec.device_summary() << "\n" << std::flush;
    return true;
}

// Shared SSOT runtime reload implementation for GPU switching and VRAM cap updates.
static bool reload_runtime_locked(
    ServerRuntime* rt,
    int target_dev,
    uint64_t target_vram_cap_bytes,
    bool force_reload
) {
    const GpuInfo* target_gpu = nullptr;
    for (const auto& g : rt->gpus) {
        if (g.index == target_dev) {
            target_gpu = &g;
            break;
        }
    }
    if (!target_gpu) {
        throw std::invalid_argument("GPU device index out of range: " + std::to_string(target_dev));
    }
    if (!target_gpu->is_supported()) {
        throw std::invalid_argument("GPU " + std::to_string(target_dev) + " (" + target_gpu->name +
                                    ", " + target_gpu->arch_name + ") is not supported");
    }

    int prev_dev = 0;
    std::string prev_gpu_name;
    bool prev_was_loaded = false;
    const uint64_t prev_vram_cap_bytes = rt->opts.plan_req.vram_budget_override;
    std::filesystem::path ckpt_dir;
    std::string model_id;
    {
        std::lock_guard<std::mutex> ilk(rt->info_mutex);
        prev_dev = rt->device_idx;
        prev_gpu_name = rt->gpu_name;
        prev_was_loaded = rt->info.loaded;
        ckpt_dir = rt->active_ckpt_dir.empty() ? rt->opts.ckpt_dir : rt->active_ckpt_dir;
        model_id = (rt->active_model_idx < rt->models.size())
                       ? rt->models[rt->active_model_idx].id
                       : clean_model_display_name(ckpt_dir);
        if (!force_reload && prev_was_loaded && target_dev == prev_dev &&
            target_vram_cap_bytes == prev_vram_cap_bytes &&
            rt->model && rt->engine && rt->dec_codec.has_decoder()) {
            return false;
        }
        rt->info.loaded = false;
    }

    if (!rt->opts.models_dir.empty() && !is_path_within_root(ckpt_dir, rt->opts.models_dir)) {
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            rt->info.loaded = prev_was_loaded;
        }
        throw std::invalid_argument("checkpoint path escapes configured --models-dir");
    }

    const bool changing_device = (target_dev != prev_dev);
    const std::string target_gpu_name = target_gpu->name;

    // Pre-flight feasibility check BEFORE tearing down prev_dev or disrupting active inference!
    // On same-GPU reloads, account for VRAM currently held by this process that teardown will free.
    {
        uint64_t own_reclaimable = 0;
        if (!changing_device && prev_was_loaded) {
            uint64_t est_own = 0;
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                if (rt->model) est_own += rt->model->plan.estimated_peak_vram_bytes;
            }
            if (rt->dec_codec.using_cuda()) est_own += estimated_dac_decoder_vram_bytes(rt->opts.dac_fp32);
            if (rt->enc_codec.has_encoder() && rt->enc_codec.using_cuda()) est_own += (794ull << 20);
            const GpuInfo live_g = probe_gpu_memory(target_dev, /*allow_cuda_ctx_init=*/false);
            const uint64_t nvml_own = (live_g.process_vram_bytes > (400ull << 20))
                                          ? static_cast<uint64_t>(live_g.process_vram_bytes - (400ull << 20))
                                          : 0ull;
            own_reclaimable = std::max(est_own, nvml_own);
        }

        try {
            Drama3Config pre_cfg = Drama3Config::load_from_file(ckpt_dir / "config.json");
            validate_checkpoint_codec_compat(pre_cfg);
            Fitq2Checkpoint pre_ckpt;
            pre_ckpt.open(ckpt_dir);
            PlanRequest pre_req = rt->opts.plan_req;
            pre_req.device_index = target_dev;
            pre_req.vram_budget_override = target_vram_cap_bytes;
            pre_req.extra_reclaimable_vram_bytes = own_reclaimable;
            const bool expect_gpu_dac =
                (rt->opts.dac_device == CodecDevice::Cuda) ||
                (rt->opts.dac_device == CodecDevice::Auto &&
                 pre_req.vram_budget_override >= (5200ull << 20));
            if (expect_gpu_dac && pre_req.vram_budget_override > 0) {
                pre_req.vram_budget_override =
                    subtract_dac_from_explicit_cap(pre_req.vram_budget_override, rt->opts.dac_fp32);
            }
            (void)plan_execution(pre_cfg, pre_ckpt, pre_req);
        } catch (const std::exception& ex) {
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                rt->info.loaded = prev_was_loaded;
            }
            if (changing_device) {
                throw std::invalid_argument(
                    "Cannot switch to GPU " + std::to_string(target_dev) + " (" + target_gpu_name + "): " + ex.what());
            }
            throw std::invalid_argument(
                "Cannot reload with VRAM cap " +
                (target_vram_cap_bytes == 0
                     ? std::string("Auto")
                     : (std::to_string(target_vram_cap_bytes >> 20) + " MiB")) +
                ": " + ex.what());
        }
    }

    const auto t0 = Clock::now();
    if (changing_device) {
        std::cout << "[Say-A Native Serve] Switching GPU " << prev_dev << " (" << prev_gpu_name << ") -> "
                  << target_dev << " (" << target_gpu_name << ")...\n" << std::flush;
    } else {
        std::cout << "[Say-A Native Serve] Reloading " << model_id << " on GPU " << target_dev
                  << " (" << target_gpu_name << ") with VRAM cap="
                  << (target_vram_cap_bytes == 0
                          ? std::string("Auto")
                          : (std::to_string(target_vram_cap_bytes >> 20) + " MiB"))
                  << "...\n" << std::flush;
    }

    auto teardown_on_device = [&](int dev, int next_dev, bool reset_ctx) {
        rt->enc_codec.reset();
        rt->dec_codec.reset();
        {
            std::unique_ptr<Drama3Engine> old_eng;
            std::shared_ptr<Drama3Model> old_mod;
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                old_eng = std::move(rt->engine);
                old_mod = std::move(rt->model);
            }
        }
        release_unused_host_memory();
        (void)cudaSetDevice(dev);
        (void)cudaDeviceSynchronize();
        if (reset_ctx) {
            // Release primary CUDA context (~350-450 MiB) on the departed GPU completely,
            // and immediately switch thread device to next_dev so CudaDeviceGuard never restores `dev`!
            (void)cudaDeviceReset();
        }
        if (next_dev >= 0 && next_dev != dev) {
            (void)cudaSetDevice(next_dev);
        }
    };

    auto load_all_on_device = [&](int dev, const std::string& gname, uint64_t cap_bytes) {
        (void)cudaSetDevice(dev);
        rt->opts.plan_req.vram_budget_override = cap_bytes;
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            rt->device_idx = dev;
            rt->gpu_name = gname;
            rt->info.vram_cap_mib = cap_bytes >> 20;
        }
        CodecLoadOptions dec_opt;
        dec_opt.device = rt->opts.dac_device;
        dec_opt.cuda_device = dev;
        dec_opt.load_encoder = false;
        dec_opt.load_decoder = true;
        dec_opt.decode_fp32 = rt->opts.dac_fp32;
        dec_opt.vram_budget_override = cap_bytes;
        rt->dec_codec.load(rt->opts.codec_path, dec_opt);
        refresh_dac_snapshot(rt);

        PlanRequest preq = build_runtime_plan_req(rt);
        std::shared_ptr<Drama3Model> new_model = load_drama3_model(ckpt_dir, preq);
        auto new_engine = std::make_unique<Drama3Engine>(new_model);
        {
            std::lock_guard<std::mutex> ilk(rt->info_mutex);
            rt->model = std::move(new_model);
            rt->engine = std::move(new_engine);
            rt->device_idx = dev;
            rt->gpu_name = gname;
        }
        reload_ref_encoder_for_current_vram(rt);
        publish_plan_info_locked(rt, model_id);
    };

    teardown_on_device(prev_dev, target_dev, /*reset_ctx=*/changing_device);
    try {
        load_all_on_device(target_dev, target_gpu_name, target_vram_cap_bytes);
    } catch (const std::exception& ex) {
        std::cerr << "[Say-A Native Serve] " << (changing_device ? "GPU switch" : "VRAM reload")
                  << " on GPU " << target_dev << " (" << target_gpu_name
                  << ") failed: " << ex.what() << "\n";
        teardown_on_device(target_dev, prev_dev, /*reset_ctx=*/changing_device);
        rt->opts.plan_req.vram_budget_override = prev_vram_cap_bytes;
        if (prev_was_loaded) {
            std::cerr << "[Say-A Native Serve] Rolling back to previous runtime (GPU " << prev_dev
                      << ", cap=" << (prev_vram_cap_bytes >> 20) << " MiB)...\n";
            try {
                load_all_on_device(prev_dev, prev_gpu_name, prev_vram_cap_bytes);
            } catch (const std::exception& rb_ex) {
                std::cerr << "[Say-A Native Serve] Rollback also failed: " << rb_ex.what() << "\n";
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                rt->device_idx = prev_dev;
                rt->gpu_name = prev_gpu_name;
                rt->info.vram_cap_mib = prev_vram_cap_bytes >> 20;
                rt->info.loaded = false;
                rt->info.plan = changing_device ? "unloaded after failed GPU switch" : "unloaded after failed VRAM reload";
            }
            refresh_dac_snapshot(rt);
        } else {
            {
                std::lock_guard<std::mutex> ilk(rt->info_mutex);
                rt->device_idx = prev_dev;
                rt->gpu_name = prev_gpu_name;
                rt->info.vram_cap_mib = prev_vram_cap_bytes >> 20;
                rt->info.loaded = false;
                rt->info.plan = changing_device ? "unloaded after failed GPU switch" : "unloaded after failed VRAM reload";
            }
            refresh_dac_snapshot(rt);
        }
        throw;
    }

    const double el_s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "[Say-A Native Serve] " << (changing_device ? "Switched to GPU " : "Reloaded on GPU ")
              << target_dev << " (" << target_gpu_name << ") in "
              << std::fixed << std::setprecision(2) << el_s << " s | "
              << rt->model->plan.summary()
              << " | dec=" << rt->dec_codec.device_summary()
              << " | enc=" << rt->enc_codec.device_summary() << "\n" << std::flush;
    return true;
}

bool switch_gpu_device_locked(ServerRuntime* rt, int target_dev) {
    return reload_runtime_locked(rt, target_dev, rt->opts.plan_req.vram_budget_override, /*force_reload=*/false);
}

bool update_vram_cap_and_reload_locked(
    ServerRuntime* rt,
    uint64_t target_vram_cap_bytes,
    bool force_reload
) {
    int cur_dev = 0;
    {
        std::lock_guard<std::mutex> ilk(rt->info_mutex);
        cur_dev = rt->device_idx;
    }
    return reload_runtime_locked(rt, cur_dev, target_vram_cap_bytes, force_reload);
}

} // namespace say_a::fitq2::server_internal
