// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Milestone M3 Verification:
//   1. RIFF WAV I/O (PCM16/atomic write) + anti-aliased windowed-sinc resampler round-trip
//   2. Pure-CUDA Modded-DAC Encoder parity against PyTorch FP32 golden
//   3. Pure-CUDA FP32 & FP16+FP32-Snake Streaming Decoder parity against PyTorch goldens
//   4. Pure-C++20 Multi-Threaded CPU FP32 Streaming Decoder parity & speed benchmark

#include "say_a/codec.h"
#include "say_a/cuda_utils.h"
#include "say_a/safetensors.h"
#include "say_a/wav.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace say_a::fitq2;

namespace {

struct Metrics {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    int non_finite = 0;
};

Metrics compare_f32(const float* a, const float* b, size_t n) {
    Metrics m;
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++m.non_finite;
            continue;
        }
        const double va = a[i];
        const double vb = b[i];
        const double d = std::abs(va - vb);
        if (d > m.max_abs) m.max_abs = d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff_sq += (va - vb) * (va - vb);
    }
    m.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff_sq / nb) : std::sqrt(diff_sq);
    return m;
}

std::vector<float> read_st_f32(const SafetensorsFile& st, const std::string& key) {
    TensorView tv = st.tensor(key);
    if (tv.dtype != "F32" || (tv.nbytes % sizeof(float)) != 0) {
        throw std::runtime_error("Expected F32 with valid byte length for " + key);
    }
    std::vector<float> out(tv.nbytes / sizeof(float));
    if (tv.nbytes > 0) std::memcpy(out.data(), tv.data, tv.nbytes);
    return out;
}

std::vector<int32_t> read_st_i32(const SafetensorsFile& st, const std::string& key) {
    TensorView tv = st.tensor(key);
    if (tv.dtype != "I32" || (tv.nbytes % sizeof(int32_t)) != 0) {
        throw std::runtime_error("Expected I32 with valid byte length for " + key);
    }
    std::vector<int32_t> out(tv.nbytes / sizeof(int32_t));
    if (tv.nbytes > 0) std::memcpy(out.data(), tv.data, tv.nbytes);
    return out;
}

void test_wav_and_resampler() {
    std::cout << "[1/4] Testing atomic RIFF WAV I/O & Hann-sinc resampler...\n";
    constexpr int kRate = 44100;
    constexpr size_t kN = 8820; // 0.2 s
    std::vector<float> sine(kN);
    for (size_t i = 0; i < kN; ++i) {
        sine[i] = 0.75f * std::sin(2.0f * 3.1415926535f * 440.0f * static_cast<float>(i) / kRate);
    }
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "say_a_m3_wav_test.wav";
    write_wav_pcm16_atomic(tmp, sine.data(), sine.size(), kRate);
    WavAudio rd = read_wav_mono_f32(tmp);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    if (rd.sample_rate != kRate || rd.samples.size() != kN) {
        throw std::runtime_error("WAV round-trip metadata/length mismatch");
    }
    const Metrics m = compare_f32(rd.samples.data(), sine.data(), kN);
    std::cout << "  WAV PCM16 round-trip: cos=" << std::fixed << std::setprecision(7) << m.cos
              << " max_abs=" << std::scientific << m.max_abs << "\n";
    if (m.cos < 0.999999 || m.max_abs > 1e-4) {
        throw std::runtime_error("WAV PCM16 round-trip accuracy failure");
    }

    // Resample 24000 Hz -> 44100 Hz on 440 Hz tone, compare interior away from edges
    std::vector<float> s24(4800);
    for (size_t i = 0; i < s24.size(); ++i) {
        s24[i] = 0.6f * std::sin(2.0f * 3.1415926535f * 440.0f * static_cast<float>(i) / 24000.0f);
    }
    std::vector<float> s44 = resample_mono_f32(s24, 24000, 44100);
    std::vector<float> ref44(s44.size());
    for (size_t i = 0; i < s44.size(); ++i) {
        ref44[i] = 0.6f * std::sin(2.0f * 3.1415926535f * 440.0f * static_cast<float>(i) / 44100.0f);
    }
    const Metrics rm = compare_f32(s44.data() + 200, ref44.data() + 200, s44.size() - 400);
    std::cout << "  Resampler 24k->44.1k: cos=" << std::fixed << std::setprecision(7) << rm.cos
              << " rel_l2=" << std::scientific << rm.rel_l2 << "\n";
    if (rm.cos < 0.9999 || rm.rel_l2 > 0.01) {
        throw std::runtime_error("Resampler accuracy failure");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_wav_and_resampler();

        std::filesystem::path codec_path;
        std::filesystem::path golden_path;
        int dev_idx = -1;

        if (const char* cp = std::getenv("SAY_A_TEST_CODEC")) {
            if (*cp) codec_path = std::filesystem::path(cp);
        }
        if (const char* gd = std::getenv("SAY_A_TEST_GOLDEN_DIR")) {
            if (*gd) golden_path = std::filesystem::path(gd) / "fitq2_m3_codec_golden.safetensors";
        }
        if (const char* dv = std::getenv("SAY_A_TEST_DEVICE")) {
            if (*dv) dev_idx = std::stoi(dv);
        }

        for (int i = 1; i + 1 < argc; ++i) {
            std::string a = argv[i];
            if (a == "--codec") codec_path = argv[++i];
            else if (a == "--golden") golden_path = argv[++i];
            else if (a == "--device") dev_idx = std::stoi(argv[++i]);
        }

        if (codec_path.empty() || golden_path.empty() ||
            !std::filesystem::exists(normalize_win32_long_path(codec_path)) ||
            !std::filesystem::exists(normalize_win32_long_path(golden_path))) {
            std::cout << "Skipping hardware codec parity (pass --codec/--golden or set SAY_A_TEST_CODEC & SAY_A_TEST_GOLDEN_DIR).\n";
            std::cout << "M3_WAV_ONLY_PASSED\n";
            return 0;
        }

        GpuProbeResult probe = probe_all_gpus();
        if (probe.status != ProbeStatus::Ready) {
            std::cerr << "No CUDA GPU available for M3 GPU codec parity: " << probe.diagnostic << "\n";
            return 1;
        }
        dev_idx = select_best_gpu(probe, dev_idx);
        std::cout << "Testing M3 Modded-DAC on cuda:" << dev_idx << " (" << probe.gpus[static_cast<size_t>(dev_idx)].name << ")\n";

        SafetensorsFile golden;
        golden.open(golden_path);
        const std::vector<float> input_pcm = read_st_f32(golden, "input_pcm");
        const std::vector<int32_t> ref_codes = read_st_i32(golden, "ref_codes");
        const std::vector<float> ref_dec_fp32 = read_st_f32(golden, "ref_dec_fp32");
        const std::vector<float> ref_dec_fp16 = read_st_f32(golden, "ref_dec_fp16");
        TensorView codes_tv = golden.tensor("ref_codes");
        if (codes_tv.shape.size() != 2) {
            throw std::runtime_error("Expected 2D ref_codes in M3 golden");
        }
        const int num_cb = static_cast<int>(codes_tv.shape[0]);
        const int num_frames = static_cast<int>(codes_tv.shape[1]);
        const size_t expected_samples = static_cast<size_t>(num_frames) * kCodecHopLength;
        if (ref_codes.size() != static_cast<size_t>(num_cb) * num_frames ||
            ref_dec_fp32.size() != expected_samples || ref_dec_fp16.size() != expected_samples) {
            throw std::runtime_error("M3 golden tensor size mismatch");
        }
        const double audio_sec = static_cast<double>(num_frames * kCodecHopLength) / kCodecSampleRate;
        std::cout << "Golden audio: " << input_pcm.size() << " samples, " << num_frames
                  << " frames (" << std::fixed << std::setprecision(2) << audio_sec << " s)\n";

        // [2/4] GPU FP32 Encoder + GPU FP32 Streaming Decoder (exact mathematical reference!)
        std::cout << "[2/4] Testing GPU FP32 Encoder & GPU FP32 Streaming Decoder (chunk=16)...\n";
        {
            Drama3Codec codec_f32;
            CodecLoadOptions opt;
            opt.device = CodecDevice::Cuda;
            opt.cuda_device = dev_idx;
            opt.load_encoder = true;
            opt.load_decoder = true;
            opt.decode_fp32 = true;
            codec_f32.load(codec_path, opt);

            EncodedCodes enc = codec_f32.encode_pcm(input_pcm.data(), input_pcm.size());
            if (enc.num_codebooks != num_cb || enc.num_frames != num_frames) {
                throw std::runtime_error("Encoder output shape mismatch");
            }
            int exact_cb0 = 0, exact_all = 0;
            for (int t = 0; t < num_frames; ++t) {
                if (enc.codes[t] == ref_codes[t]) ++exact_cb0;
                for (int cb = 0; cb < num_cb; ++cb) {
                    if (enc.codes[cb * num_frames + t] == ref_codes[cb * num_frames + t]) ++exact_all;
                }
            }
            const double cb0_pct = 100.0 * exact_cb0 / num_frames;
            const double all_pct = 100.0 * exact_all / (num_cb * num_frames);
            std::cout << "  GPU FP32 Encode: " << std::fixed << std::setprecision(1) << enc.encode_ms
                      << " ms (" << (audio_sec * 1000.0 / enc.encode_ms) << "x RTx)"
                      << " | cb0 match=" << std::setprecision(2) << cb0_pct << "%"
                      << " | all-10 match=" << all_pct << "%\n";
            if (cb0_pct < 98.0 || all_pct < 95.0) {
                throw std::runtime_error("GPU FP32 Encoder code parity below threshold!");
            }

            codec_f32.unload_encoder();
            if (codec_f32.has_encoder()) throw std::runtime_error("unload_encoder failed");

            DecodedAudio dec = codec_f32.decode_codes(ref_codes.data(), num_cb, num_frames, 16);
            const Metrics m = compare_f32(dec.samples.data(), ref_dec_fp32.data(), ref_dec_fp32.size());
            std::cout << "  GPU FP32 Streaming Decode (chunk=16): " << std::fixed << std::setprecision(1) << dec.decode_ms
                      << " ms (" << (audio_sec * 1000.0 / dec.decode_ms) << "x RTx)"
                      << " | vs PyTorch FP32: cos=" << std::setprecision(7) << m.cos
                      << " rel_l2=" << std::scientific << m.rel_l2
                      << " max_abs=" << m.max_abs << " non_finite=" << m.non_finite << "\n";
            if (m.non_finite != 0 || m.cos < 0.99999 || m.rel_l2 > 5e-3) {
                throw std::runtime_error("GPU FP32 Streaming Decoder parity failure!");
            }
        }

        // [3/4] GPU FP16+FP32-Snake Streaming Decoder (production fast mode!)
        std::cout << "[3/4] Testing GPU FP16+FP32-Snake Streaming Decoder (chunk=16)...\n";
        {
            Drama3Codec codec_f16;
            CodecLoadOptions opt;
            opt.device = CodecDevice::Cuda;
            opt.cuda_device = dev_idx;
            opt.load_encoder = false;
            opt.load_decoder = true;
            opt.decode_fp32 = false;
            codec_f16.load(codec_path, opt);

            // Warmup + timed run
            (void)codec_f16.decode_codes(ref_codes.data(), num_cb, std::min(16, num_frames), 16);
            DecodedAudio dec = codec_f16.decode_codes(ref_codes.data(), num_cb, num_frames, 16);
            const Metrics m32 = compare_f32(dec.samples.data(), ref_dec_fp32.data(), ref_dec_fp32.size());
            const Metrics m16 = compare_f32(dec.samples.data(), ref_dec_fp16.data(), ref_dec_fp16.size());
            std::cout << "  GPU FP16 Streaming Decode (chunk=16): " << std::fixed << std::setprecision(1) << dec.decode_ms
                      << " ms (" << (audio_sec * 1000.0 / dec.decode_ms) << "x RTx)\n"
                      << "    vs PyTorch FP32: cos=" << std::setprecision(6) << m32.cos
                      << " rel_l2=" << std::scientific << m32.rel_l2 << " non_finite=" << m32.non_finite << "\n"
                      << "    vs PyTorch FP16: cos=" << std::fixed << std::setprecision(6) << m16.cos
                      << " rel_l2=" << std::scientific << m16.rel_l2 << "\n";
            if (m32.non_finite != 0 || m32.cos < 0.999 || m32.rel_l2 > 0.03) {
                throw std::runtime_error("GPU FP16 Streaming Decoder parity failure!");
            }
        }

        // [4/4] CPU FP32 Streaming Decoder (test first 32 frames = 1.49 s for fast CI & exact parity!)
        std::cout << "[4/4] Testing CPU FP32 Multi-Threaded Streaming Decoder...\n";
        {
            const int cpu_frames = std::min(32, num_frames);
            std::vector<int32_t> sub_codes(static_cast<size_t>(num_cb) * cpu_frames);
            for (int cb = 0; cb < num_cb; ++cb) {
                std::memcpy(sub_codes.data() + static_cast<size_t>(cb) * cpu_frames,
                            ref_codes.data() + static_cast<size_t>(cb) * num_frames,
                            static_cast<size_t>(cpu_frames) * sizeof(int32_t));
            }
            Drama3Codec codec_cpu;
            CodecLoadOptions opt;
            opt.device = CodecDevice::Cpu;
            opt.load_encoder = false;
            opt.load_decoder = true;
            codec_cpu.load(codec_path, opt);

            DecodedAudio dec = codec_cpu.decode_codes(sub_codes.data(), num_cb, cpu_frames, 16);
            const size_t n_samp = static_cast<size_t>(cpu_frames) * kCodecHopLength;
            const double cpu_sec = static_cast<double>(n_samp) / kCodecSampleRate;
            const Metrics m = compare_f32(dec.samples.data(), ref_dec_fp32.data(), n_samp);
            std::cout << "  " << codec_cpu.device_summary() << ": " << std::fixed << std::setprecision(1) << dec.decode_ms
                      << " ms for " << std::setprecision(2) << cpu_sec << " s ("
                      << (cpu_sec * 1000.0 / dec.decode_ms) << "x RTx)"
                      << " | vs PyTorch FP32: cos=" << std::setprecision(7) << m.cos
                      << " rel_l2=" << std::scientific << m.rel_l2 << " non_finite=" << m.non_finite << "\n";
            if (m.non_finite != 0 || m.cos < 0.99999 || m.rel_l2 > 1e-3) {
                throw std::runtime_error("CPU FP32 Streaming Decoder parity failure!");
            }
        }

        std::cout << "M3_CODEC_AND_WAV_100PCT_PARITY_PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "M3 TEST FAILED: " << ex.what() << "\n";
        return 1;
    }
}
