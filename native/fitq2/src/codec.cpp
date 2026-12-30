// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "codec_internal.h"
#include "say_a/cuda_utils.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

namespace say_a::fitq2 {

struct Drama3Codec::Impl {
    std::unique_ptr<codec_detail::ICodecBackend> backend;
    std::filesystem::path codec_path;
    CodecLoadOptions load_opts;
    bool auto_fallback_allowed = false;

    void switch_to_cpu_fallback(const char* stage, const std::exception& cause) {
        std::cerr << "[Drama3Codec] CUDA " << stage << " failed (" << cause.what()
                  << "); falling back cleanly to CPU FP32.\n";
        backend.reset();
        SafetensorsFile st;
        st.open(codec_path);
        CodecLoadOptions cpu_opts = load_opts;
        cpu_opts.device = CodecDevice::Cpu;
        auto cpu = codec_detail::create_cpu_codec_backend();
        cpu->load(st, cpu_opts);
        backend = std::move(cpu);
        auto_fallback_allowed = false;
    }
};

Drama3Codec::Drama3Codec() : impl_(std::make_unique<Impl>()) {}
Drama3Codec::~Drama3Codec() = default;
Drama3Codec::Drama3Codec(Drama3Codec&&) noexcept = default;
Drama3Codec& Drama3Codec::operator=(Drama3Codec&&) noexcept = default;

void Drama3Codec::load(const std::filesystem::path& codec_safetensors_path, const CodecLoadOptions& opts) {
    SafetensorsFile st;
    st.open(codec_safetensors_path);
    impl_->codec_path = codec_safetensors_path;
    impl_->load_opts = opts;
    impl_->auto_fallback_allowed = (opts.device == CodecDevice::Auto);

    bool use_cuda = false;
    if (opts.device == CodecDevice::Cuda) {
        use_cuda = true;
    } else if (opts.device == CodecDevice::Auto) {
        // Data-driven hardware probe: pick CUDA ONLY if GPU has comfortable VRAM headroom
        // (leaving tight/shared 2-5 GiB GPUs 100% free for the 35B LLM + co-tenant cushion; CPU DAC is fast).
        const GpuProbeResult probe = probe_all_gpus(/*allow_cuda_ctx_init=*/false);
        if (probe.status == ProbeStatus::Ready &&
            opts.cuda_device >= 0 &&
            static_cast<size_t>(opts.cuda_device) < probe.gpus.size()) {
            GpuInfo g = probe.gpus[static_cast<size_t>(opts.cuda_device)];
            if (!g.cuda_mem_valid) {
                g = probe_gpu_memory(opts.cuda_device, /*allow_cuda_ctx_init=*/true);
            }
            uint64_t avail = g.safe_available_vram();
            if (opts.vram_budget_override > 0) {
                avail = std::min(avail, opts.vram_budget_override);
            }
            uint64_t need_bytes = 160ULL << 20; // streaming workspace headroom
            if (opts.load_encoder) {
                // P1-C: ~790 MiB weights + 4 simultaneous 64-ch FP32 activation buffers (buf_a, tmp1, tmp2, buf_b)
                // = 4 * 64 * 4 = 1024 B/sample (~43.1 MiB/s) + 160 MiB im2col/transformer scratch!
                const uint64_t enc_samples = opts.max_encoder_samples > 0 ? opts.max_encoder_samples : (30ull * kCodecSampleRate);
                const uint64_t pad = (kCodecHopLength - (enc_samples % kCodecHopLength)) % kCodecHopLength;
                const uint64_t padded = enc_samples + pad;
                const uint64_t act_bytes = padded * 64ull * 4ull * 4ull;
                need_bytes += (950ULL << 20) + act_bytes;
            }
            if (opts.load_decoder) {
                need_bytes += opts.decode_fp32 ? (850ULL << 20) : (480ULL << 20);
                // Preserve GPU VRAM for the LLM on 2-5 GiB GPUs & busy shared GPUs
                if (!opts.load_encoder) {
                    const uint64_t min_for_gpu_dec =
                        (opts.vram_budget_override == 0 && g.has_competing_workload())
                            ? (6500ULL << 20)
                            : (5200ULL << 20);
                    need_bytes = std::max(need_bytes, min_for_gpu_dec);
                }
            }
            if (avail >= need_bytes) {
                use_cuda = true;
            }
        }
    }

    if (use_cuda) {
        try {
            auto backend = codec_detail::create_cuda_codec_backend();
            backend->load(st, opts);
            impl_->backend = std::move(backend);
            return;
        } catch (const std::exception& ex) {
            if (!impl_->auto_fallback_allowed) throw;
            impl_->switch_to_cpu_fallback("load", ex);
            return;
        }
    }

    auto backend = codec_detail::create_cpu_codec_backend();
    backend->load(st, opts);
    impl_->backend = std::move(backend);
    impl_->auto_fallback_allowed = false;
}

void Drama3Codec::unload_encoder() {
    if (impl_ && impl_->backend) {
        impl_->backend->unload_encoder();
        impl_->load_opts.load_encoder = false;
    }
}

void Drama3Codec::reset() {
    if (impl_) impl_->backend.reset();
}

bool Drama3Codec::has_encoder() const noexcept {
    return impl_ && impl_->backend && impl_->backend->has_encoder();
}

bool Drama3Codec::has_decoder() const noexcept {
    return impl_ && impl_->backend && impl_->backend->has_decoder();
}

bool Drama3Codec::using_cuda() const noexcept {
    return impl_ && impl_->backend && impl_->backend->is_cuda();
}

int Drama3Codec::cuda_device() const noexcept {
    return (impl_ && impl_->backend) ? impl_->backend->cuda_device() : -1;
}

std::string Drama3Codec::device_summary() const {
    return (impl_ && impl_->backend) ? impl_->backend->summary() : "unloaded";
}

EncodedCodes Drama3Codec::encode_pcm(const float* pcm, size_t num_samples) {
    if (!impl_ || !impl_->backend) throw std::runtime_error("Drama3Codec not loaded");
    try {
        return impl_->backend->encode_pcm(pcm, num_samples);
    } catch (const std::exception& ex) {
        if (!impl_->auto_fallback_allowed || !impl_->backend->is_cuda()) throw;
        impl_->switch_to_cpu_fallback("encode", ex);
        return impl_->backend->encode_pcm(pcm, num_samples);
    }
}

DecodedAudio Drama3Codec::decode_codes(
    const int32_t* codes,
    int num_codebooks,
    int num_frames,
    int chunk_frames
) {
    if (!impl_ || !impl_->backend) throw std::runtime_error("Drama3Codec not loaded");
    try {
        return impl_->backend->decode_codes(codes, num_codebooks, num_frames, chunk_frames);
    } catch (const std::exception& ex) {
        if (!impl_->auto_fallback_allowed || !impl_->backend->is_cuda()) throw;
        impl_->switch_to_cpu_fallback("decode", ex);
        return impl_->backend->decode_codes(codes, num_codebooks, num_frames, chunk_frames);
    }
}

void Drama3Codec::begin_decode_stream(int max_chunk_frames) {
    if (!impl_ || !impl_->backend) throw std::runtime_error("Drama3Codec not loaded");
    try {
        impl_->backend->begin_decode_stream(max_chunk_frames);
    } catch (const std::exception& ex) {
        if (!impl_->auto_fallback_allowed || !impl_->backend->is_cuda()) throw;
        impl_->switch_to_cpu_fallback("begin_decode_stream", ex);
        impl_->backend->begin_decode_stream(max_chunk_frames);
    }
}

DecodedAudio Drama3Codec::decode_stream_chunk(const int32_t* codes, int num_codebooks, int num_frames) {
    if (!impl_ || !impl_->backend) throw std::runtime_error("Drama3Codec not loaded");
    return impl_->backend->decode_stream_chunk(codes, num_codebooks, num_frames);
}

void Drama3Codec::end_decode_stream() {
    if (impl_ && impl_->backend) {
        impl_->backend->end_decode_stream();
    }
}

EncodedCodes Drama3Codec::extract_semantic_codes(
    const int64_t* frames,
    int num_rows,
    int frame_cols,
    int64_t sem_start,
    int64_t sem_end,
    int num_codebooks
) {
    if (frame_cols < 1 + num_codebooks) {
        throw std::invalid_argument("frame_cols smaller than 1 + num_codebooks");
    }
    std::vector<int> sem_rows;
    sem_rows.reserve(static_cast<size_t>(std::max(0, num_rows)));
    for (int r = 0; r < num_rows; ++r) {
        const int64_t tok = frames[static_cast<size_t>(r) * frame_cols];
        if (tok >= sem_start && tok <= sem_end) {
            sem_rows.push_back(r);
        }
    }
    EncodedCodes out;
    out.num_codebooks = num_codebooks;
    out.num_frames = static_cast<int>(sem_rows.size());
    out.codes.resize(static_cast<size_t>(num_codebooks) * sem_rows.size());
    for (size_t t = 0; t < sem_rows.size(); ++t) {
        const int64_t* row = frames + static_cast<size_t>(sem_rows[t]) * frame_cols;
        for (int cb = 0; cb < num_codebooks; ++cb) {
            out.codes[static_cast<size_t>(cb) * sem_rows.size() + t] = static_cast<int32_t>(row[1 + cb]);
        }
    }
    return out;
}

} // namespace say_a::fitq2
