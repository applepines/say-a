// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Zero-dependency RIFF WAV I/O (PCM8/16/24/32, IEEE Float32/64), windowed-sinc
// resampler, and transactional atomic PCM16 WAV writer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace say_a::fitq2 {

struct WavAudio {
    int sample_rate = 44100;
    std::vector<float> samples; // mono float32 in [-1.0, 1.0]
};

// Reads a RIFF/WAVE file (PCM8/16/24/32, IEEE Float32/64, WAVE_FORMAT_EXTENSIBLE),
// downmixes multi-channel audio to mono float32 in [-1, 1].
WavAudio read_wav_mono_f32(const std::filesystem::path& path);

// Decodes a RIFF/WAVE payload already loaded in memory (zero temp files / zero TOCTOU re-open).
WavAudio read_wav_mono_f32_from_bytes(
    const uint8_t* data,
    size_t size,
    const std::string& label = "<memory>"
);

// Anti-aliased Hann-windowed sinc resampler from src_rate to dst_rate.
std::vector<float> resample_mono_f32(
    const std::vector<float>& input,
    int src_rate,
    int dst_rate
);

// Convenience: reads WAV and resamples to target_sample_rate (default 44100 Hz).
std::vector<float> load_wav_mono_at_rate(
    const std::filesystem::path& path,
    int target_sample_rate = 44100
);

// Convenience: decodes in-memory WAV bytes and resamples to target_sample_rate.
std::vector<float> load_wav_mono_at_rate_from_bytes(
    const uint8_t* data,
    size_t size,
    int target_sample_rate = 44100,
    const std::string& label = "<memory>"
);

// Writes mono float32 samples as PCM16 WAV atomically:
// writes to `<path>.partial.<pid>`, flushes to storage (`FlushFileBuffers` / `fsync`),
// and atomically replaces `<path>` (`MoveFileExW` / `rename`).
void write_wav_pcm16_atomic(
    const std::filesystem::path& path,
    const float* samples,
    size_t num_samples,
    int sample_rate = 44100
);

} // namespace say_a::fitq2
