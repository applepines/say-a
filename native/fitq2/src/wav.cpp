// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/wav.h"
#include "say_a/safetensors.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#endif

namespace say_a::fitq2 {
namespace {

constexpr double kPi = 3.14159265358979323846;

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int32_t read_s24_le(const uint8_t* p) noexcept {
    int32_t v = static_cast<int32_t>(p[0]) |
                (static_cast<int32_t>(p[1]) << 8) |
                (static_cast<int32_t>(p[2]) << 16);
    if (v & 0x800000) v |= ~0xFFFFFF;
    return v;
}

void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

std::vector<uint8_t> read_all_bytes(const std::filesystem::path& path) {
    const auto norm = normalize_win32_long_path(path);
    std::ifstream ifs(norm, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open WAV file: " + path_to_utf8(path));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 12) {
        throw std::runtime_error("WAV file is too small (< 12 bytes): " + path_to_utf8(path));
    }
    // Sanity cap: 2 GiB max WAV
    if (static_cast<uint64_t>(sz) > (2ULL << 30)) {
        throw std::runtime_error("WAV file exceeds 2 GiB safety limit: " + path_to_utf8(path));
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed to read WAV file bytes: " + path_to_utf8(path));
    }
    return buf;
}

} // namespace

WavAudio read_wav_mono_f32_from_bytes(
    const uint8_t* data,
    size_t size,
    const std::string& label
) {
    if (!data || size < 12) {
        throw std::runtime_error("WAV payload is too small (< 12 bytes): " + label);
    }
    const size_t n = size;
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("Not a valid RIFF/WAVE file: " + label);
    }

    bool have_fmt = false;
    bool have_data = false;
    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t block_align = 0;
    uint16_t bits_per_sample = 0;
    size_t data_off = 0;
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= n) {
        const uint8_t* hdr = data + pos;
        const uint32_t chunk_sz = read_u32_le(hdr + 4);
        const size_t payload_off = pos + 8;
        if (payload_off > n) break;
        const size_t avail = std::min<size_t>(chunk_sz, n - payload_off);

        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (avail < 16) {
                throw std::runtime_error("Corrupt WAV fmt chunk (< 16 bytes): " + label);
            }
            const uint8_t* f = data + payload_off;
            audio_format = read_u16_le(f + 0);
            num_channels = read_u16_le(f + 2);
            sample_rate = read_u32_le(f + 4);
            block_align = read_u16_le(f + 12);
            bits_per_sample = read_u16_le(f + 14);
            if (audio_format == 0xFFFEu) { // WAVE_FORMAT_EXTENSIBLE
                if (avail < 40) {
                    throw std::runtime_error("Corrupt WAVE_FORMAT_EXTENSIBLE fmt chunk: " + label);
                }
                audio_format = read_u16_le(f + 24); // SubFormat GUID first 2 bytes: 1=PCM, 3=IEEE_FLOAT
            }
            have_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            data_off = payload_off;
            data_size = avail;
            have_data = true;
        }

        const size_t padded_sz = static_cast<size_t>(chunk_sz) + (chunk_sz & 1u);
        if (payload_off + padded_sz < pos) break; // overflow guard
        pos = payload_off + padded_sz;
    }

    if (!have_fmt || !have_data) {
        throw std::runtime_error("WAV file missing fmt or data chunk: " + label);
    }
    if (num_channels == 0 || sample_rate == 0 || bits_per_sample == 0) {
        throw std::runtime_error("Invalid WAV audio parameters: " + label);
    }
    if (sample_rate < 8000u || sample_rate > 192000u) {
        throw std::invalid_argument(
            "Unsupported WAV sample rate " + std::to_string(sample_rate) + " Hz (expected 8000..192000 Hz)");
    }
    if (audio_format != 1u && audio_format != 3u) {
        throw std::runtime_error(
            "Unsupported WAV format tag " + std::to_string(audio_format) +
            " (only PCM and IEEE float are supported): " + label);
    }
    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0 || (bits_per_sample % 8) != 0) {
        throw std::runtime_error("Unsupported WAV bit depth: " + std::to_string(bits_per_sample));
    }
    const size_t stride = (block_align >= bytes_per_sample * num_channels)
        ? static_cast<size_t>(block_align)
        : (bytes_per_sample * num_channels);
    const size_t max_frames = static_cast<size_t>(sample_rate) * 180u; // Cap decoded reference at 180s (~31 MiB)
    const size_t num_frames = std::min<size_t>(data_size / stride, max_frames);

    WavAudio out;
    out.sample_rate = static_cast<int>(sample_rate);
    out.samples.resize(num_frames);

    const float inv_ch = 1.0f / static_cast<float>(num_channels);
    const uint8_t* base = data + data_off;

    for (size_t i = 0; i < num_frames; ++i) {
        const uint8_t* frame = base + i * stride;
        double sum = 0.0;
        for (uint16_t c = 0; c < num_channels; ++c) {
            const uint8_t* sp = frame + static_cast<size_t>(c) * bytes_per_sample;
            double v = 0.0;
            if (audio_format == 1u) {
                if (bits_per_sample == 8) {
                    v = (static_cast<double>(sp[0]) - 128.0) / 128.0;
                } else if (bits_per_sample == 16) {
                    const int16_t s = static_cast<int16_t>(read_u16_le(sp));
                    v = static_cast<double>(s) / 32768.0;
                } else if (bits_per_sample == 24) {
                    v = static_cast<double>(read_s24_le(sp)) / 8388608.0;
                } else if (bits_per_sample == 32) {
                    const int32_t s = static_cast<int32_t>(read_u32_le(sp));
                    v = static_cast<double>(s) / 2147483648.0;
                } else {
                    throw std::runtime_error("Unsupported PCM bit depth: " + std::to_string(bits_per_sample));
                }
            } else { // IEEE float
                if (bits_per_sample == 32) {
                    float f = 0.0f;
                    std::memcpy(&f, sp, sizeof(float));
                    v = static_cast<double>(f);
                } else if (bits_per_sample == 64) {
                    double d = 0.0;
                    std::memcpy(&d, sp, sizeof(double));
                    v = d;
                } else {
                    throw std::runtime_error("Unsupported IEEE float bit depth: " + std::to_string(bits_per_sample));
                }
            }
            sum += v;
        }
        float mono = static_cast<float>(sum * inv_ch);
        if (!std::isfinite(mono)) mono = 0.0f;
        out.samples[i] = std::clamp(mono, -1.0f, 1.0f);
    }

    return out;
}

WavAudio read_wav_mono_f32(const std::filesystem::path& path) {
    const std::vector<uint8_t> buf = read_all_bytes(path);
    return read_wav_mono_f32_from_bytes(buf.data(), buf.size(), path_to_utf8(path));
}

std::vector<float> resample_mono_f32(
    const std::vector<float>& input,
    int src_rate,
    int dst_rate
) {
    if (src_rate <= 0 || dst_rate <= 0) {
        throw std::invalid_argument("Sample rates must be positive");
    }
    if (input.empty() || src_rate == dst_rate) {
        return input;
    }

    const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
    const size_t max_out_len = static_cast<size_t>(dst_rate) * 180u;
    const double raw_out = static_cast<double>(input.size()) * ratio;
    const size_t out_len = std::max<size_t>(
        1,
        (raw_out >= static_cast<double>(max_out_len)) ? max_out_len : static_cast<size_t>(std::llround(raw_out)));
    std::vector<float> out(out_len, 0.0f);

    // Anti-aliased Hann-windowed sinc interpolation (16-tap half-width).
    constexpr int kHalfWidth = 16;
    const double cutoff = std::min(1.0, ratio);
    const double filter_radius = static_cast<double>(kHalfWidth) / cutoff;
    const int64_t in_len = static_cast<int64_t>(input.size());

    for (size_t i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) / ratio;
        const int64_t center = static_cast<int64_t>(std::floor(src_pos));
        const int64_t k_lo = std::max<int64_t>(0, center - static_cast<int64_t>(std::ceil(filter_radius)));
        const int64_t k_hi = std::min<int64_t>(in_len - 1, center + static_cast<int64_t>(std::ceil(filter_radius)));

        double acc = 0.0;
        double wsum = 0.0;
        for (int64_t k = k_lo; k <= k_hi; ++k) {
            const double dx = src_pos - static_cast<double>(k);
            if (std::abs(dx) >= filter_radius) continue;
            const double x = dx * cutoff;
            const double sinc = (std::abs(x) < 1e-9) ? 1.0 : (std::sin(kPi * x) / (kPi * x));
            const double win = 0.5 * (1.0 + std::cos(kPi * dx / filter_radius));
            const double w = sinc * win * cutoff;
            acc += static_cast<double>(input[static_cast<size_t>(k)]) * w;
            wsum += w;
        }
        const double val = (wsum > 1e-12) ? (acc / wsum) : 0.0;
        out[i] = static_cast<float>(std::clamp(val, -1.0, 1.0));
    }

    return out;
}

std::vector<float> load_wav_mono_at_rate(const std::filesystem::path& path, int target_sample_rate) {
    WavAudio wav = read_wav_mono_f32(path);
    return resample_mono_f32(wav.samples, wav.sample_rate, target_sample_rate);
}

std::vector<float> load_wav_mono_at_rate_from_bytes(
    const uint8_t* data,
    size_t size,
    int target_sample_rate,
    const std::string& label
) {
    WavAudio wav = read_wav_mono_f32_from_bytes(data, size, label);
    return resample_mono_f32(wav.samples, wav.sample_rate, target_sample_rate);
}

void write_wav_pcm16_atomic(
    const std::filesystem::path& path,
    const float* samples,
    size_t num_samples,
    int sample_rate
) {
    if (sample_rate <= 0) {
        throw std::invalid_argument("Invalid WAV sample_rate");
    }
    if (num_samples > 0 && samples == nullptr) {
        throw std::invalid_argument("Null samples pointer");
    }
    const uint64_t data_bytes_u64 = static_cast<uint64_t>(num_samples) * 2ULL;
    if (data_bytes_u64 > 0xFFFFFF00ULL) {
        throw std::runtime_error("WAV payload exceeds 4 GiB RIFF limit");
    }
    const uint32_t data_bytes = static_cast<uint32_t>(data_bytes_u64);
    const uint32_t riff_size = 36u + data_bytes;

    // Ensure parent directory exists; normalize parent separately to preserve exact final filename
    const std::filesystem::path abs_dst = std::filesystem::absolute(path).lexically_normal();
    const std::filesystem::path parent_dir = abs_dst.parent_path();
    const std::filesystem::path file_name = abs_dst.filename();
    if (file_name.empty()) {
        throw std::invalid_argument("WAV output path has no filename: " + path_to_utf8(path));
    }
    const std::filesystem::path norm_parent = normalize_win32_long_path(parent_dir);
    if (!parent_dir.empty()) {
        std::filesystem::create_directories(norm_parent);
    }

    // Build 44-byte RIFF PCM16 mono header
    uint8_t header[44];
    std::memcpy(header + 0, "RIFF", 4);
    write_u32_le(header + 4, riff_size);
    std::memcpy(header + 8, "WAVE", 4);
    std::memcpy(header + 12, "fmt ", 4);
    write_u32_le(header + 16, 16u);
    write_u16_le(header + 20, 1u); // PCM
    write_u16_le(header + 22, 1u); // mono
    write_u32_le(header + 24, static_cast<uint32_t>(sample_rate));
    write_u32_le(header + 28, static_cast<uint32_t>(sample_rate) * 2u); // byte rate
    write_u16_le(header + 32, 2u); // block align
    write_u16_le(header + 34, 16u); // bits per sample
    std::memcpy(header + 36, "data", 4);
    write_u32_le(header + 40, data_bytes);

    std::vector<int16_t> pcm16(num_samples);
    for (size_t i = 0; i < num_samples; ++i) {
        float s = samples[i];
        if (!std::isfinite(s)) s = 0.0f;
        s = std::clamp(s, -1.0f, 1.0f);
        const long v = std::lround(static_cast<double>(s) * 32767.0);
        pcm16[i] = static_cast<int16_t>(std::clamp<long>(v, -32768L, 32767L));
    }

    static std::atomic<uint64_t> g_tmp_seq{0};
    const uint64_t ts = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());

#ifdef _WIN32
    const DWORD pid = GetCurrentProcessId();
    const std::filesystem::path norm_dst = norm_parent / file_name;
    std::filesystem::path norm_tmp;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        std::wstring tmp_name = file_name.wstring() + L".partial." + std::to_wstring(pid) +
                                L"." + std::to_wstring(ts ^ seq) + L"." + std::to_wstring(attempt);
        norm_tmp = norm_parent / tmp_name;
        h = CreateFileW(
            norm_tmp.c_str(),
            GENERIC_WRITE,
            0,
            nullptr,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        if (h != INVALID_HANDLE_VALUE) break;
        if (GetLastError() != ERROR_FILE_EXISTS) break;
    }
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("CreateFileW(CREATE_NEW) failed for WAV temp file in: " + path_to_utf8(parent_dir));
    }

    auto write_all = [&](const void* ptr, size_t nbytes) -> bool {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        size_t left = nbytes;
        while (left > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(left, 64ULL << 20));
            DWORD written = 0;
            if (!WriteFile(h, p, chunk, &written, nullptr) || written == 0) {
                return false;
            }
            p += written;
            left -= written;
        }
        return true;
    };

    const bool ok = write_all(header, sizeof(header)) &&
                    (data_bytes == 0 || write_all(pcm16.data(), data_bytes)) &&
                    (FlushFileBuffers(h) != 0);
    CloseHandle(h);
    if (!ok) {
        DeleteFileW(norm_tmp.c_str());
        throw std::runtime_error("Failed to write/flush WAV file: " + path_to_utf8(abs_dst));
    }

    // Retry transient sharing/lock violations (e.g. AV / Windows Search scanning newly flushed temp file)
    bool moved = false;
    DWORD last_err = ERROR_SUCCESS;
    for (int retry = 0; retry < 8; ++retry) {
        if (MoveFileExW(norm_tmp.c_str(), norm_dst.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            moved = true;
            break;
        }
        last_err = GetLastError();
        if (last_err != ERROR_SHARING_VIOLATION && last_err != ERROR_LOCK_VIOLATION &&
            last_err != ERROR_ACCESS_DENIED) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20 << std::min(retry, 4)));
    }
    if (!moved) {
        DeleteFileW(norm_tmp.c_str());
        throw std::runtime_error(
            "MoveFileExW atomic WAV replace failed (err=" + std::to_string(last_err) + "): " + path_to_utf8(abs_dst));
    }
#else
    const pid_t pid = getpid();
    std::filesystem::path tmp_path;
    int fd = -1;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        std::string tmp_name = file_name.string() + ".partial." + std::to_string(static_cast<long long>(pid)) +
                               "." + std::to_string(ts ^ seq) + "." + std::to_string(attempt);
        tmp_path = parent_dir / tmp_name;
        fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (fd >= 0) break;
        if (errno != EEXIST) break;
    }
    if (fd < 0) {
        throw std::runtime_error("open(O_CREAT|O_EXCL|O_NOFOLLOW) failed for WAV temp file in: " + path_to_utf8(parent_dir));
    }
    auto write_all = [&](const void* ptr, size_t nbytes) -> bool {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        size_t left = nbytes;
        while (left > 0) {
            const ssize_t w = ::write(fd, p, left);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            p += static_cast<size_t>(w);
            left -= static_cast<size_t>(w);
        }
        return true;
    };
    const bool ok = write_all(header, sizeof(header)) &&
                    (data_bytes == 0 || write_all(pcm16.data(), data_bytes)) &&
                    (::fsync(fd) == 0);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("Failed to write/fsync WAV file: " + path_to_utf8(abs_dst));
    }
    if (::rename(tmp_path.c_str(), abs_dst.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("rename() atomic WAV replace failed: " + path_to_utf8(abs_dst));
    }
#endif
}

} // namespace say_a::fitq2
