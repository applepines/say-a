// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure C++20/CUDA Standalone Drama 3 Modded-DAC Audio Codec (44.1 kHz, hop = 2048, 10 RVQ codebooks).
// Zero PyTorch, zero cuDNN, zero cuBLAS, zero FFmpeg; supports GPU FP16/FP32 causal streaming
// AND multi-threaded CPU FP32 causal streaming.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace say_a::fitq2 {

constexpr int kCodecSampleRate = 44100;
constexpr int kCodecHopLength = 2048;
constexpr int kCodecNumCodebooks = 10;
inline constexpr double kCodecFrameMs =
    1000.0 * static_cast<double>(kCodecHopLength) / static_cast<double>(kCodecSampleRate);

enum class CodecDevice {
    Auto, // Use CUDA if healthy & sufficient VRAM, else CPU FP32
    Cuda,
    Cpu,
};

struct CodecLoadOptions {
    CodecDevice device = CodecDevice::Auto;
    int cuda_device = 0;
    bool load_encoder = false; // Load ~789 MiB encoder (needed for voice-cloning reference WAVs)
    bool load_decoder = true;  // Load ~352 MiB FP16 / ~704 MiB FP32 decoder
    bool decode_fp32 = false;  // On GPU: false = FP16 compute + FP32 Snake/RMSNorm (default); true = full FP32
    uint64_t vram_budget_override = 0; // Optional hard VRAM cap respected in Auto mode
    size_t max_encoder_samples = 0;    // Optional hint of max reference WAV length for encoder activation headroom
};

struct EncodedCodes {
    int num_codebooks = kCodecNumCodebooks;
    int num_frames = 0;
    std::vector<int32_t> codes; // [num_codebooks, num_frames] row-major (codes[cb * num_frames + t])
    double encode_ms = 0.0;
};

struct DecodedAudio {
    int sample_rate = kCodecSampleRate;
    std::vector<float> samples; // mono float32 in [-1, 1], length = num_frames * 2048
    double decode_ms = 0.0;
};

class Drama3Codec {
public:
    Drama3Codec();
    ~Drama3Codec();

    Drama3Codec(Drama3Codec&&) noexcept;
    Drama3Codec& operator=(Drama3Codec&&) noexcept;
    Drama3Codec(const Drama3Codec&) = delete;
    Drama3Codec& operator=(const Drama3Codec&) = delete;

    // Loads encoder and/or decoder weights from `drama3_codec.safetensors`.
    void load(const std::filesystem::path& codec_safetensors_path, const CodecLoadOptions& opts = {});

    // Immediately frees encoder weights (~789 MiB VRAM/RAM) after reference WAV encoding.
    void unload_encoder();

    // Frees all weights and scratch buffers.
    void reset();

    bool has_encoder() const noexcept;
    bool has_decoder() const noexcept;
    bool using_cuda() const noexcept;
    int cuda_device() const noexcept;
    std::string device_summary() const;

    // Encodes 44.1 kHz mono float32 PCM into [10, T] RVQ codes (right-pads to multiple of 2048).
    EncodedCodes encode_pcm(const float* pcm, size_t num_samples);

    // Decodes [10, num_frames] row-major RVQ codes into 44.1 kHz mono float32 PCM using
    // stateful causal streaming chunks (default 16 frames = 0.743 s/chunk, low VRAM & TDR-safe).
    DecodedAudio decode_codes(
        const int32_t* codes,
        int num_codebooks,
        int num_frames,
        int chunk_frames = 16
    );

    // Stateful incremental causal streaming decoder (bit-identical to decode_codes()).
    // Call begin_decode_stream(), then decode_stream_chunk() for each [10, T] chunk (T <= max_chunk_frames),
    // then end_decode_stream() to release causal history buffers.
    void begin_decode_stream(int max_chunk_frames = 16);
    DecodedAudio decode_stream_chunk(const int32_t* codes, int num_codebooks, int num_frames);
    void end_decode_stream();

    // Extracts semantic frames from Drama3Engine::generate() output `[rows, frame_cols]` into
    // `[10, T_sem]` row-major int32 codes ready for decode_codes().
    static EncodedCodes extract_semantic_codes(
        const int64_t* frames,
        int num_rows,
        int frame_cols,
        int64_t sem_start,
        int64_t sem_end,
        int num_codebooks = kCodecNumCodebooks
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace say_a::fitq2
