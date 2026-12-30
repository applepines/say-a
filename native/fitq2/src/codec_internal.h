// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Internal shared helpers & backend interfaces for Drama3Codec (GPU CUDA + CPU FP32).
#pragma once

#include "say_a/codec.h"
#include "say_a/safetensors.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace say_a::fitq2::codec_detail {

// Drama 3 Modded-DAC structural constants (verified against drama3_codec.safetensors)
constexpr int kEncStrides[4] = {2, 4, 8, 8};
constexpr int kEncInCh[4]    = {64, 128, 256, 512};
constexpr int kEncOutCh[4]   = {128, 256, 512, 1024};
constexpr int kResDils[3]    = {1, 3, 9};

constexpr int kDecStrides[4] = {8, 8, 4, 2};
constexpr int kDecInCh[4]    = {1536, 768, 384, 192};
constexpr int kDecOutCh[4]   = {768, 384, 192, 96};

constexpr int kLatentDim = 1024;
constexpr int kTransHeads = 16;
constexpr int kTransHeadDim = 64;
constexpr int kTransFfnDim = 3072;
constexpr int kRvqDim = 8;
constexpr int kSemVocab = 4096;
constexpr int kResVocab = 1024;
constexpr int kNumResCodebooks = 9;
constexpr float kRopeBase = 10000.0f;
constexpr float kRmsEps = 1e-5f;
constexpr float kLayerNormEps = 1e-6f;

inline std::vector<float> read_f32_tensor(
    const SafetensorsFile& st,
    const std::string& name,
    const std::vector<int64_t>& expected_shape
) {
    TensorView tv = st.tensor(name);
    if (tv.dtype != "F32") {
        throw std::runtime_error("Codec tensor " + name + " expected F32, got " + tv.dtype);
    }
    if (tv.shape != expected_shape) {
        throw std::runtime_error("Codec tensor " + name + " shape mismatch");
    }
    size_t numel = 1;
    for (int64_t d : expected_shape) numel *= static_cast<size_t>(d);
    if (tv.nbytes != numel * sizeof(float)) {
        throw std::runtime_error("Codec tensor " + name + " byte size mismatch");
    }
    std::vector<float> out(numel);
    std::memcpy(out.data(), tv.data, tv.nbytes);
    return out;
}

// Permute Conv1d [C_out, C_in, K] -> [C_out, K, C_in] for channels-last im2col GEMM.
inline std::vector<float> permute_conv1d_weight(
    const std::vector<float>& w, int C_out, int C_in, int K
) {
    if (K == 1) return w;
    std::vector<float> out(static_cast<size_t>(C_out) * K * C_in);
    for (int co = 0; co < C_out; ++co) {
        for (int ci = 0; ci < C_in; ++ci) {
            for (int kp = 0; kp < K; ++kp) {
                out[(static_cast<size_t>(co) * K + kp) * C_in + ci] =
                    w[(static_cast<size_t>(co) * C_in + ci) * K + kp];
            }
        }
    }
    return out;
}

// Permute ConvTranspose1d [C_in, C_out, K] -> [K * C_out, C_in] for col = X @ W_t^T.
inline std::vector<float> permute_conv_transpose1d_weight(
    const std::vector<float>& w, int C_in, int C_out, int K
) {
    std::vector<float> out(static_cast<size_t>(K) * C_out * C_in);
    for (int ci = 0; ci < C_in; ++ci) {
        for (int co = 0; co < C_out; ++co) {
            for (int p = 0; p < K; ++p) {
                out[(static_cast<size_t>(p) * C_out + co) * C_in + ci] =
                    w[(static_cast<size_t>(ci) * C_out + co) * K + p];
            }
        }
    }
    return out;
}

// L2-normalize codebook rows [V, 8] (matching torch.nn.functional.normalize default eps=1e-12).
inline std::vector<float> l2_normalize_rows(const std::vector<float>& cb, int V, int D = 8) {
    std::vector<float> out(cb.size());
    for (int v = 0; v < V; ++v) {
        const float* src = cb.data() + static_cast<size_t>(v) * D;
        float* dst = out.data() + static_cast<size_t>(v) * D;
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) sq += src[d] * src[d];
        const float denom = std::max(std::sqrt(sq), 1e-12f);
        const float inv = 1.0f / denom;
        for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
    }
    return out;
}

// Exact IEEE754 float32 -> bfloat16 -> float32 rounding (round-to-nearest-even), matching PyTorch `.to(bfloat16)`.
inline float round_to_bf16_f32(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x; // Inf / NaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Exact CausalConv1d output length & left_pad (matching `_CausalConv1d`).
inline void causal_conv1d_dims(int T_in, int K, int stride, int dilation, int& left_pad, int& T_out) noexcept {
    const int eff_k = (K - 1) * dilation + 1;
    left_pad = eff_k - stride;
    if (stride > 1) {
        const double n_frames = static_cast<double>(T_in - eff_k + left_pad) / static_cast<double>(stride) + 1.0;
        const int extra = std::max(0, static_cast<int>(std::ceil(n_frames) - 1.0) * stride - (T_in - eff_k + left_pad));
        T_out = (left_pad + T_in + extra - eff_k) / stride + 1;
    } else {
        T_out = T_in;
    }
}

class ICodecBackend {
public:
    virtual ~ICodecBackend() = default;
    virtual void load(const SafetensorsFile& st, const CodecLoadOptions& opts) = 0;
    virtual void unload_encoder() = 0;
    virtual bool has_encoder() const noexcept = 0;
    virtual bool has_decoder() const noexcept = 0;
    virtual bool is_cuda() const noexcept = 0;
    virtual int cuda_device() const noexcept = 0;
    virtual std::string summary() const = 0;
    virtual EncodedCodes encode_pcm(const float* pcm, size_t num_samples) = 0;
    virtual DecodedAudio decode_codes(
        const int32_t* codes,
        int num_codebooks,
        int num_frames,
        int chunk_frames
    ) = 0;
    virtual void begin_decode_stream(int max_chunk_frames) = 0;
    virtual DecodedAudio decode_stream_chunk(const int32_t* codes, int num_codebooks, int num_frames) = 0;
    virtual void end_decode_stream() = 0;
};

std::unique_ptr<ICodecBackend> create_cuda_codec_backend();
std::unique_ptr<ICodecBackend> create_cpu_codec_backend();

} // namespace say_a::fitq2::codec_detail
