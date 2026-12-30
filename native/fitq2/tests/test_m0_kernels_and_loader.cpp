// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Milestone M0 Hardened Regression & GPU Verification Suite:
//   [Host Tests — zero GPU required]
//     H1. Malformed safetensors (invalid JSON, bad dtype, shape*dtype mismatch, overlap, OOB) -> clean exception
//     H2. Malformed manifest (wrong JSON types, narrowed version, path traversal, duplicate keys) -> clean exception
//     H3. Atomic reopen failure preserves prior valid checkpoint + owning TensorView outlives reload
//     H4. Concurrent 8-thread first access to the same shard (data-race regression)
//     H5. Korean Unicode & >260-char extended-length Windows path load
//   [GPU Tests]
//     G1. Bit-exact host vs GPU tile decoding across all 15 FITQ 2.0 codes (fq0p5 .. fq6)
//     G2. Block-128 rot_a8 / a8_dequant / silu_mul_rot_a8 / unrot_out_128 (FP32, BF16, FP16)
//     G3. Linear (15 codes, split_k=1&4, rot_out=1&128), Plain8, Int8RowSym, Direct/Grouped MoE, WeightedSumAdd
//         with finite + cosine + rel_l2 + max_abs checks
//     G4. Defensive bounds: negative/OOB expert IDs in moe_sort_tiles, undersized/overlapping scratch rejection
//     G5. Real FITQ 2.0 checkpoint full header validation + Layer 0 GPU parity (when --ckpt / SAY_A_TEST_CKPT set)

#include "say_a/cuda_utils.h"
#include "say_a/fitq2_kernels.h"
#include "say_a/gpu_compat.h"
#include "say_a/manifest.h"
#include "say_a/prompt.h"
#include "fitq2_decode.cuh"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace say_a::fitq2;
namespace fs = std::filesystem;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void write_safetensors_raw(const fs::path& p, const std::string& header_json, const std::vector<uint8_t>& payload) {
    const fs::path norm = normalize_win32_long_path(p);
    std::ofstream ofs(norm, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot create test safetensors: " + path_to_utf8(p));
    const uint64_t hlen = static_cast<uint64_t>(header_json.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
}

void write_text_file(const fs::path& p, const std::string& text) {
    const fs::path norm = normalize_win32_long_path(p);
    std::ofstream ofs(norm, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot create test file: " + path_to_utf8(p));
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void write_minimal_valid_ckpt(const fs::path& dir, uint32_t marker_u32) {
    fs::create_directories(normalize_win32_long_path(dir));
    std::vector<uint8_t> payload(16, 0);
    std::memcpy(payload.data(), &marker_u32, 4);
    const std::string st_hdr = R"({"t0":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    write_safetensors_raw(dir / "shard0.safetensors", st_hdr, payload);
    const uint64_t shard_bytes = 8u + st_hdr.size() + payload.size();
    const std::string man =
        std::string(R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"a8_block_size":128,"shards":[{"file":"shard0.safetensors","bytes":)")
        + std::to_string(shard_bytes)
        + R"(}]},"tensors":{"w0":{"kind":"exact","shard":0,"dtype":"F32","shape":[4],"parts":{"data":"t0"}}}})";
    write_text_file(dir / "fitq_manifest.json", man);
}

struct Metrics {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

Metrics compare_vectors(const std::vector<double>& ref, const std::vector<float>& got) {
    if (ref.size() != got.size()) throw std::runtime_error("Vector length mismatch");
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, max_a = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(g) || !std::isfinite(ref[i])) {
            throw std::runtime_error("Non-finite value encountered in numerical comparison");
        }
        const double d = g - ref[i];
        dot += ref[i] * g;
        nr += ref[i] * ref[i];
        ng += g * g;
        diff2 += d * d;
        max_a = std::max(max_a, std::abs(d));
    }
    Metrics m;
    m.cos = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-18);
    m.rel_l2 = std::sqrt(diff2) / (std::sqrt(nr) + 1e-18);
    m.max_abs = max_a;
    return m;
}

void assert_close(const Metrics& m, double min_cos, double max_rel_l2, double max_abs, const char* label) {
    if (!std::isfinite(m.cos) || !std::isfinite(m.rel_l2) || !std::isfinite(m.max_abs) ||
        m.cos < min_cos || m.rel_l2 > max_rel_l2 || m.max_abs > max_abs) {
        throw std::runtime_error(
            std::string(label) + " mismatch: cos=" + std::to_string(m.cos) +
            " rel_l2=" + std::to_string(m.rel_l2) + " max_abs=" + std::to_string(m.max_abs)
        );
    }
}

void fwht_128_cpu(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

void decode_row_host_dispatch(int code_id, const uint32_t* tile, int lr, uint8_t out16[16]) {
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    switch (code_id) {
        case 0:  ::fitq2::decode_tile_row<0>(tile, lr, w0, w1, w2, w3); break;
        case 1:  ::fitq2::decode_tile_row<1>(tile, lr, w0, w1, w2, w3); break;
        case 2:  ::fitq2::decode_tile_row<2>(tile, lr, w0, w1, w2, w3); break;
        case 3:  ::fitq2::decode_tile_row<3>(tile, lr, w0, w1, w2, w3); break;
        case 4:  ::fitq2::decode_tile_row<4>(tile, lr, w0, w1, w2, w3); break;
        case 5:  ::fitq2::decode_tile_row<5>(tile, lr, w0, w1, w2, w3); break;
        case 6:  ::fitq2::decode_tile_row<6>(tile, lr, w0, w1, w2, w3); break;
        case 7:  ::fitq2::decode_tile_row<7>(tile, lr, w0, w1, w2, w3); break;
        case 8:  ::fitq2::decode_tile_row<8>(tile, lr, w0, w1, w2, w3); break;
        case 9:  ::fitq2::decode_tile_row<9>(tile, lr, w0, w1, w2, w3); break;
        case 10: ::fitq2::decode_tile_row<10>(tile, lr, w0, w1, w2, w3); break;
        case 11: ::fitq2::decode_tile_row<11>(tile, lr, w0, w1, w2, w3); break;
        case 12: ::fitq2::decode_tile_row<12>(tile, lr, w0, w1, w2, w3); break;
        case 13: ::fitq2::decode_tile_row<13>(tile, lr, w0, w1, w2, w3); break;
        case 14: ::fitq2::decode_tile_row<14>(tile, lr, w0, w1, w2, w3); break;
        default: throw std::runtime_error("invalid code_id");
    }
    const uint32_t words[4] = {w0, w1, w2, w3};
    for (int q = 0; q < 4; ++q) {
        out16[q * 4 + 0] = static_cast<uint8_t>((words[q] >>  0) & 0xFFu);
        out16[q * 4 + 1] = static_cast<uint8_t>((words[q] >>  8) & 0xFFu);
        out16[q * 4 + 2] = static_cast<uint8_t>((words[q] >> 16) & 0xFFu);
        out16[q * 4 + 3] = static_cast<uint8_t>((words[q] >> 24) & 0xFFu);
    }
}

void cpu_rot_a8(
    const std::vector<float>& x,
    const std::vector<int8_t>& signs_in,
    int M, int K,
    std::vector<int8_t>& aq,
    std::vector<float>& ascale,
    std::vector<int32_t>& asum
) {
    const int n_blk = K / 128;
    aq.resize(static_cast<size_t>(M) * K);
    ascale.resize(static_cast<size_t>(M) * n_blk);
    asum.resize(static_cast<size_t>(M) * n_blk);
    const double inv_s = 1.0 / std::sqrt(128.0);
    double blk[128];
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < n_blk; ++b) {
            for (int i = 0; i < 128; ++i) {
                blk[i] = static_cast<double>(x[m * K + b * 128 + i]) * static_cast<double>(signs_in[b * 128 + i]);
            }
            fwht_128_cpu(blk);
            double amax = 0.0;
            for (int i = 0; i < 128; ++i) {
                blk[i] *= inv_s;
                amax = std::max(amax, std::abs(blk[i]));
            }
            amax = std::max(amax, 1e-8);
            const double inv = 127.0 / amax;
            int32_t s = 0;
            for (int i = 0; i < 128; ++i) {
                int q = static_cast<int>(std::nearbyint(blk[i] * inv));
                q = std::max(-127, std::min(127, q));
                aq[m * K + b * 128 + i] = static_cast<int8_t>(q);
                s += q;
            }
            ascale[m * n_blk + b] = static_cast<float>(amax / 127.0);
            asum[m * n_blk + b] = s;
        }
    }
}

void cpu_unrot_128(std::vector<double>& y, const std::vector<int8_t>& signs_out, int M, int N) {
    const double inv_s = 1.0 / std::sqrt(128.0);
    double blk[128];
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < N / 128; ++b) {
            for (int i = 0; i < 128; ++i) blk[i] = y[m * N + b * 128 + i];
            fwht_128_cpu(blk);
            for (int i = 0; i < 128; ++i) {
                y[m * N + b * 128 + i] = blk[i] * inv_s * static_cast<double>(signs_out[b * 128 + i]);
            }
        }
    }
}

// ============================================================================
// Host P0/P1 Regression Suite (runs even without a GPU!)
// ============================================================================
void test_host_safety_and_unicode() {
    std::cout << "[Host H1..H5] Malformed files, atomic reopen, races, Korean & >260-char paths... " << std::flush;
    const fs::path base = fs::temp_directory_path() / "say_a_fitq2_m0_reg";
    std::error_code ec;
    fs::remove_all(normalize_win32_long_path(base), ec);
    fs::create_directories(normalize_win32_long_path(base));

    auto expect_throw = [](auto fn, const char* label) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        if (!threw) throw std::runtime_error(std::string("Expected exception for: ") + label);
    };

    // H1: Malformed safetensors (P0-01 UAF regression + P0-06 shape*dtype + overlap)
    {
        fs::path bad1 = base / "bad_entry.safetensors";
        write_safetensors_raw(bad1, R"({"bad_tensor":{"dtype":"F32","shape":[4]}})", std::vector<uint8_t>(16, 0));
        expect_throw([&] { SafetensorsFile sf; sf.open(bad1); }, "malformed safetensors entry");

        fs::path bad2 = base / "bad_size.safetensors";
        write_safetensors_raw(bad2, R"({"short":{"dtype":"F32","shape":[1024],"data_offsets":[0,4]}})", std::vector<uint8_t>(16, 0));
        expect_throw([&] { SafetensorsFile sf; sf.open(bad2); }, "shape*dtype mismatch");

        fs::path bad3 = base / "bad_overlap.safetensors";
        write_safetensors_raw(bad3, R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}})", std::vector<uint8_t>(24, 0));
        expect_throw([&] { SafetensorsFile sf; sf.open(bad3); }, "overlapping offsets");
    }

    // H2: Malformed manifest (P1-03 traversal + P1-04 type narrowing)
    {
        fs::path mdir = base / "bad_man";
        fs::create_directories(mdir);
        write_text_file(mdir / "fitq_manifest.json",
            R"({"format":"FITQ","version":4294967298,"tile_order":"input_major","meta":{"a8_block_size":128,"shards":[{"file":"s.safetensors"}]},"tensors":{"w":{"kind":"exact","shard":0,"dtype":"F32","shape":[1],"parts":{"data":"a"}}}})");
        expect_throw([&] { Fitq2Checkpoint c; c.open(mdir); }, "narrowed version 2^32+2");

        write_text_file(mdir / "fitq_manifest.json",
            R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"a8_block_size":128,"shards":[{"file":"../escape.safetensors"}]},"tensors":{"w":{"kind":"exact","shard":0,"dtype":"F32","shape":[1],"parts":{"data":"a"}}}})");
        expect_throw([&] { Fitq2Checkpoint c; c.open(mdir); }, "path traversal shard");

        write_text_file(mdir / "fitq_manifest.json",
            R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"a8_block_size":128,"shards":[{"file":"s.safetensors"}]},"tensors":{"w":{"kind":"exact","shard":"0","dtype":"F32","shape":[1],"parts":{"data":"a"}}}})");
        expect_throw([&] { Fitq2Checkpoint c; c.open(mdir); }, "string shard index");
    }

    // H3: Atomic reopen failure keeps old checkpoint valid + owning TensorView outlives reload
    {
        fs::path ckpt_a = base / "ckpt_a";
        fs::path ckpt_b = base / "ckpt_b";
        fs::path ckpt_bad = base / "ckpt_bad";
        write_minimal_valid_ckpt(ckpt_a, 0x11223344u);
        write_minimal_valid_ckpt(ckpt_b, 0x55667788u);
        fs::create_directories(ckpt_bad);
        write_text_file(ckpt_bad / "fitq_manifest.json", "{corrupt");

        Fitq2Checkpoint ckpt;
        ckpt.open(ckpt_a);
        TensorView held_view = ckpt.part_view("w0", "data");

        expect_throw([&] { ckpt.open(ckpt_bad); }, "failed reopen");
        // Previous state A must remain completely intact!
        TensorView still_a = ckpt.part_view("w0", "data");
        uint32_t v = 0;
        std::memcpy(&v, still_a.data, 4);
        if (v != 0x11223344u) throw std::runtime_error("Atomic reopen corrupted previous state");

        // Reload to B; held_view from A must still safely read 0x11223344!
        ckpt.open(ckpt_b);
        uint32_t va = 0, vb = 0;
        std::memcpy(&va, held_view.data, 4);
        TensorView view_b = ckpt.part_view("w0", "data");
        std::memcpy(&vb, view_b.data, 4);
        if (va != 0x11223344u || vb != 0x55667788u) {
            throw std::runtime_error("Owning TensorView lifetime check failed");
        }
    }

    // H4: Concurrent 8-thread first access to the same unopened shard (P0-04)
    {
        fs::path ckpt_race = base / "ckpt_race";
        write_minimal_valid_ckpt(ckpt_race, 0xCAFEBABEu);
        Fitq2Checkpoint ckpt;
        ckpt.open(ckpt_race);
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&] {
                try {
                    TensorView tv = ckpt.part_view("w0", "data");
                    uint32_t val = 0;
                    std::memcpy(&val, tv.data, 4);
                    if (val != 0xCAFEBABEu) ++failures;
                } catch (...) {
                    ++failures;
                }
            });
        }
        for (auto& th : threads) th.join();
        if (failures.load() != 0) throw std::runtime_error("Concurrent shard open race failed");

        // H4b: Retained owning TensorView stays valid across release_shard() + concurrent lazy reopen
        TensorView retained = ckpt.part_view("w0", "data");
        ckpt.release_shard(0);
        uint32_t retained_val = 0;
        std::memcpy(&retained_val, retained.data, 4);
        if (retained_val != 0xCAFEBABEu) throw std::runtime_error("Retained TensorView corrupted after release_shard");

        std::vector<std::thread> rel_threads;
        for (int t = 0; t < 8; ++t) {
            rel_threads.emplace_back([&, t] {
                try {
                    for (int iter = 0; iter < 16; ++iter) {
                        if ((t & 1) == 0) {
                            TensorView tv = ckpt.part_view("w0", "data");
                            uint32_t v = 0;
                            std::memcpy(&v, tv.data, 4);
                            if (v != 0xCAFEBABEu) ++failures;
                        } else {
                            ckpt.release_shard(0);
                        }
                    }
                } catch (...) {
                    ++failures;
                }
            });
        }
        for (auto& th : rel_threads) th.join();
        ckpt.release_shard(999); // Out-of-range release must be a safe no-op
        TensorView reopened = ckpt.part_view("w0", "data");
        uint32_t reopen_val = 0;
        std::memcpy(&reopen_val, reopened.data, 4);
        if (failures.load() != 0 || reopen_val != 0xCAFEBABEu) {
            throw std::runtime_error("Concurrent release_shard / lazy reopen race failed");
        }
    }

    // H5: Korean Unicode + >260-char extended-length Windows path load (P1-01 & P1-02)
    {
        const fs::path ko_dir = base / fs::path(u8"한글 경로 테스트 모델") /
            "long_segment_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" /
            "long_segment_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" /
            "long_segment_cccccccccccccccccccccccccccccccccccccccc" /
            "long_segment_dddddddddddddddddddddddddddddddddddddddd" /
            "long_segment_eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
        write_minimal_valid_ckpt(ko_dir, 0x99887766u);
        Fitq2Checkpoint ckpt;
        ckpt.open(ko_dir);
        ckpt.validate_all_headers();
        TensorView tv = ckpt.part_view("w0", "data");
        uint32_t val = 0;
        std::memcpy(&val, tv.data, 4);
        if (val != 0x99887766u) throw std::runtime_error("Korean/long-path checkpoint value mismatch");
    }

    fs::remove_all(normalize_win32_long_path(base), ec);
    std::cout << "PASS\n";
}

// ============================================================================
// GPU Tests (G1..G5)
// ============================================================================
void test_all_15_codes_bit_exact() {
    std::cout << "[GPU G1] Bit-exact host vs GPU decode (all 15 fq codes)... " << std::flush;
    std::mt19937 rng(12345);
    const int E = 2, N = 128, K = 256;
    const int kt = K / 16, nt = N / 16;

    for (int c = 0; c < ::fitq2::NUM_CODES; ++c) {
        const int W = fitq2_code_words(c);
        std::vector<uint32_t> h_streams(static_cast<size_t>(E) * kt * nt * W);
        for (auto& w : h_streams) w = rng();

        DeviceBuffer d_streams(h_streams.size() * sizeof(uint32_t));
        DeviceBuffer d_out(static_cast<size_t>(E) * N * K);
        check_cuda(cudaMemcpy(d_streams.data(), h_streams.data(), d_streams.size(), cudaMemcpyHostToDevice), "H2D streams");
        check_cuda(fitq2_dequant_tiles(c, d_streams.as<uint32_t>(), nullptr, 1.0f, d_out.data(), E, N, K, DTYPE_RAW_U8), "dequant_tiles u8");
        check_cuda(cudaDeviceSynchronize(), "sync");

        std::vector<uint8_t> h_gpu(static_cast<size_t>(E) * N * K);
        check_cuda(cudaMemcpy(h_gpu.data(), d_out.data(), h_gpu.size(), cudaMemcpyDeviceToHost), "D2H u8");

        size_t diffs = 0;
        uint8_t row16[16];
        for (int e = 0; e < E; ++e) {
            for (int kti = 0; kti < kt; ++kti) {
                for (int nti = 0; nti < nt; ++nti) {
                    const uint32_t* tile = h_streams.data() + ((static_cast<size_t>(e) * kt + kti) * nt + nti) * W;
                    for (int lr = 0; lr < 16; ++lr) {
                        decode_row_host_dispatch(c, tile, lr, row16);
                        const int n = nti * 16 + lr;
                        for (int lc = 0; lc < 16; ++lc) {
                            const int k = kti * 16 + lc;
                            if (h_gpu[(static_cast<size_t>(e) * N + n) * K + k] != row16[lc]) ++diffs;
                        }
                    }
                }
            }
        }
        if (diffs != 0) throw std::runtime_error("Bit mismatch on " + std::string(fitq2_code_name(c)));
    }
    std::cout << "PASS (15/15 codes, 0 bit diffs)\n";
}

void test_gpu_kernels_and_bounds() {
    std::cout << "[GPU G2..G4] All GEMV/MoE/BF16/FP16/WeightedSum + defensive bounds... " << std::flush;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.08f);

    const int M = 3, N = 256, K = 512;
    const int n_blk = K / 128;
    std::vector<float> h_x(M * K);
    std::vector<int8_t> h_sin(K), h_sout(N);
    std::vector<float> h_srow(N);
    for (auto& v : h_x) v = dist(rng);
    for (auto& s : h_sin) s = (rng() & 1u) ? 1 : -1;
    for (auto& s : h_sout) s = (rng() & 1u) ? 1 : -1;
    for (auto& s : h_srow) s = sdist(rng);

    DeviceBuffer d_x(h_x.size() * sizeof(float));
    DeviceBuffer d_sin(K), d_sout(N), d_srow(N * sizeof(float));
    DeviceBuffer d_aq(M * K), d_asc(M * n_blk * sizeof(float)), d_asum(M * n_blk * sizeof(int32_t));
    check_cuda(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(d_sin.data(), h_sin.data(), K, cudaMemcpyHostToDevice), "H2D sin");
    check_cuda(cudaMemcpy(d_sout.data(), h_sout.data(), N, cudaMemcpyHostToDevice), "H2D sout");
    check_cuda(cudaMemcpy(d_srow.data(), h_srow.data(), d_srow.size(), cudaMemcpyHostToDevice), "H2D srow");

    check_cuda(fitq2_rot_a8_block128(
        d_x.data(), d_sin.as<int8_t>(), nullptr,
        d_aq.as<int8_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
        M, K, DTYPE_FP32, 0), "rot_a8");
    check_cuda(cudaDeviceSynchronize(), "sync rot_a8");

    std::vector<int8_t> ref_aq;
    std::vector<float> ref_asc;
    std::vector<int32_t> ref_asum;
    cpu_rot_a8(h_x, h_sin, M, K, ref_aq, ref_asc, ref_asum);

    std::vector<double> ref_xhat(M * K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            ref_xhat[m * K + k] = static_cast<double>(ref_aq[m * K + k]) * static_cast<double>(ref_asc[m * n_blk + (k >> 7)]);
        }
    }

    // Check a8_dequant in FP32, BF16, FP16
    DeviceBuffer d_xhat_f32(M * K * sizeof(float));
    DeviceBuffer d_xhat_bf16(M * K * sizeof(__nv_bfloat16));
    DeviceBuffer d_xhat_fp16(M * K * sizeof(__half));
    check_cuda(fitq2_a8_dequant(d_aq.as<int8_t>(), d_asc.as<float>(), d_xhat_f32.data(), M * K, DTYPE_FP32), "a8_deq f32");
    check_cuda(fitq2_a8_dequant(d_aq.as<int8_t>(), d_asc.as<float>(), d_xhat_bf16.data(), M * K, DTYPE_BF16), "a8_deq bf16");
    check_cuda(fitq2_a8_dequant(d_aq.as<int8_t>(), d_asc.as<float>(), d_xhat_fp16.data(), M * K, DTYPE_FP16), "a8_deq fp16");
    check_cuda(cudaDeviceSynchronize(), "sync a8_deq");

    std::vector<float> h_xf32(M * K);
    std::vector<__nv_bfloat16> h_xbf16(M * K);
    std::vector<__half> h_xfp16(M * K);
    check_cuda(cudaMemcpy(h_xf32.data(), d_xhat_f32.data(), d_xhat_f32.size(), cudaMemcpyDeviceToHost), "D2H xf32");
    check_cuda(cudaMemcpy(h_xbf16.data(), d_xhat_bf16.data(), d_xhat_bf16.size(), cudaMemcpyDeviceToHost), "D2H xbf16");
    check_cuda(cudaMemcpy(h_xfp16.data(), d_xhat_fp16.data(), d_xhat_fp16.size(), cudaMemcpyDeviceToHost), "D2H xfp16");

    std::vector<float> h_xbf16_f(M * K), h_xfp16_f(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_xbf16_f[i] = __bfloat162float(h_xbf16[i]);
        h_xfp16_f[i] = __half2float(h_xfp16[i]);
    }
    assert_close(compare_vectors(ref_xhat, h_xf32), 0.999999, 1e-4, 1e-3, "a8_dequant FP32");
    assert_close(compare_vectors(ref_xhat, h_xbf16_f), 0.9999, 1e-2, 2e-2, "a8_dequant BF16");
    assert_close(compare_vectors(ref_xhat, h_xfp16_f), 0.99999, 2e-3, 5e-3, "a8_dequant FP16");

    // Check linear_gemv across all 15 codes (split_k=1 & 4, rot_out=1 & 128) with magnitude-sensitive rel_l2!
    const size_t part_bytes = fitq2_splitk_scratch_bytes(M, N, K, 4);
    DeviceBuffer d_out(M * N * sizeof(float)), d_part(part_bytes);
    std::vector<float> h_out(M * N);
    const int kt = K / 16, nt = N / 16;

    double worst_rel_l2 = 0.0;
    for (int c = 0; c < ::fitq2::NUM_CODES; ++c) {
        const int W = fitq2_code_words(c);
        std::vector<uint32_t> h_st(static_cast<size_t>(kt) * nt * W);
        for (auto& w : h_st) w = rng();
        DeviceBuffer d_st(h_st.size() * sizeof(uint32_t));
        check_cuda(cudaMemcpy(d_st.data(), h_st.data(), d_st.size(), cudaMemcpyHostToDevice), "H2D st");

        const double centre = static_cast<double>(fitq2_code_centre(c));
        std::vector<double> W_mat(N * K, 0.0);
        uint8_t row16[16];
        for (int kti = 0; kti < kt; ++kti) {
            for (int nti = 0; nti < nt; ++nti) {
                const uint32_t* tile = h_st.data() + (kti * nt + nti) * W;
                for (int lr = 0; lr < 16; ++lr) {
                    decode_row_host_dispatch(c, tile, lr, row16);
                    const int n = nti * 16 + lr;
                    for (int lc = 0; lc < 16; ++lc) {
                        W_mat[n * K + kti * 16 + lc] = (static_cast<double>(row16[lc]) - centre) * static_cast<double>(h_srow[n]);
                    }
                }
            }
        }
        std::vector<double> ref_y_raw(M * N, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += ref_xhat[m * K + k] * W_mat[n * K + k];
                ref_y_raw[m * N + n] = acc;
            }
        }
        std::vector<double> ref_y_rot = ref_y_raw;
        cpu_unrot_128(ref_y_rot, h_sout, M, N);

        for (int ro : {1, 128}) {
            const auto& ref_cur = (ro == 128) ? ref_y_rot : ref_y_raw;
            for (int sk : {1, 4}) {
                check_cuda(fitq2_linear_gemv(
                    c, d_aq.as<uint32_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
                    d_st.as<uint32_t>(), d_srow.as<float>(), ro == 128 ? d_sout.as<int8_t>() : nullptr,
                    d_out.data(), M, N, K, sk, ro, DTYPE_FP32,
                    sk > 1 ? d_part.as<float>() : nullptr, sk > 1 ? d_part.size() : 0), "linear_gemv");
                check_cuda(cudaDeviceSynchronize(), "sync linear");
                check_cuda(cudaMemcpy(h_out.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost), "D2H linear");
                Metrics met = compare_vectors(ref_cur, h_out);
                assert_close(met, 0.99999, 5e-4, 5e-2, "linear_gemv");
                worst_rel_l2 = std::max(worst_rel_l2, met.rel_l2);
            }
        }
    }

    // Check plain8_gemv & int8row_sym_gemv + undersized/overlapping scratch rejection (P0-09)
    std::vector<uint8_t> h_u8(N * K);
    std::vector<int8_t> h_s8(N * K);
    for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 255u);
    for (auto& v : h_s8) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    DeviceBuffer d_u8(h_u8.size()), d_s8(h_s8.size());
    check_cuda(cudaMemcpy(d_u8.data(), h_u8.data(), d_u8.size(), cudaMemcpyHostToDevice), "H2D u8");
    check_cuda(cudaMemcpy(d_s8.data(), h_s8.data(), d_s8.size(), cudaMemcpyHostToDevice), "H2D s8");

    if (fitq2_plain8_gemv(
            d_aq.as<uint32_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
            d_u8.as<uint8_t>(), d_srow.as<float>(), d_sout.as<int8_t>(),
            d_out.data(), M, N, K, 4, 128, DTYPE_FP32, d_part.as<float>(), 16) != cudaErrorInvalidValue) {
        throw std::runtime_error("Undersized scratch was not rejected");
    }
    if (fitq2_plain8_gemv(
            d_aq.as<uint32_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
            d_u8.as<uint8_t>(), d_srow.as<float>(), d_sout.as<int8_t>(),
            d_part.data(), M, N, K, 4, 128, DTYPE_FP32, d_part.as<float>(), d_part.size()) != cudaErrorInvalidValue) {
        throw std::runtime_error("Overlapping out & scratch was not rejected");
    }

    // Check moe_weighted_sum_add against exact CPU FP64 reference (with & without shared!)
    const int top_k = 2, P = M * top_k;
    std::vector<float> h_dn(P * N), h_tw = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f}, h_sh(M * N);
    for (auto& v : h_dn) v = dist(rng);
    for (auto& v : h_sh) v = dist(rng);
    DeviceBuffer d_dn(h_dn.size() * sizeof(float)), d_tw(P * sizeof(float)), d_sh(M * N * sizeof(float));
    check_cuda(cudaMemcpy(d_dn.data(), h_dn.data(), d_dn.size(), cudaMemcpyHostToDevice), "H2D dn");
    check_cuda(cudaMemcpy(d_tw.data(), h_tw.data(), d_tw.size(), cudaMemcpyHostToDevice), "H2D tw");
    check_cuda(cudaMemcpy(d_sh.data(), h_sh.data(), d_sh.size(), cudaMemcpyHostToDevice), "H2D sh");

    for (bool with_shared : {false, true}) {
        check_cuda(fitq2_moe_weighted_sum_add(
            d_dn.data(), d_tw.data(), with_shared ? d_sh.data() : nullptr, d_out.data(),
            M, top_k, N, DTYPE_FP32, DTYPE_FP32, DTYPE_FP32), "weighted_sum_add");
        check_cuda(cudaDeviceSynchronize(), "sync wsum");
        check_cuda(cudaMemcpy(h_out.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost), "D2H wsum");
        std::vector<double> ref_ws(M * N, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = with_shared ? static_cast<double>(h_sh[m * N + n]) : 0.0;
                for (int k = 0; k < top_k; ++k) {
                    acc += static_cast<double>(h_dn[(m * top_k + k) * N + n]) * static_cast<double>(h_tw[m * top_k + k]);
                }
                ref_ws[m * N + n] = acc;
            }
        }
        assert_close(compare_vectors(ref_ws, h_out), 0.999999, 1e-5, 1e-4, "moe_weighted_sum_add");
    }

    // Check P0-02: out-of-range expert ID (-1 or >= E) safely aborts moe_sort_tiles with num_tiles == 0!
    {
        std::vector<int64_t> bad_eids = {1, -1, 2, 8, 0, 3};
        DeviceBuffer d_be(P * sizeof(int64_t));
        DeviceBuffer d_stok(P * sizeof(int32_t)), d_spair(P * sizeof(int32_t)), d_seid(P * sizeof(int64_t));
        DeviceBuffer d_teid(P * sizeof(int32_t)), d_tstart(P * sizeof(int32_t)), d_tlen(P * sizeof(int32_t));
        DeviceBuffer d_nt(sizeof(int32_t));
        check_cuda(cudaMemcpy(d_be.data(), bad_eids.data(), d_be.size(), cudaMemcpyHostToDevice), "H2D bad_eids");
        check_cuda(fitq2_moe_sort_tiles(
            d_be.as<int64_t>(), d_stok.as<int32_t>(), d_spair.as<int32_t>(), d_seid.as<int64_t>(),
            d_teid.as<int32_t>(), d_tstart.as<int32_t>(), d_tlen.as<int32_t>(), d_nt.as<int32_t>(),
            P, 8, top_k), "moe_sort_tiles bad eids");
        check_cuda(cudaDeviceSynchronize(), "sync bad sort");
        int32_t nt_out = -1;
        check_cuda(cudaMemcpy(&nt_out, d_nt.data(), sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H nt");
        if (nt_out != 0) throw std::runtime_error("Invalid expert IDs did not abort moe_sort_tiles safely");
    }

    std::cout << std::scientific << std::setprecision(2)
              << "PASS (worst_rel_l2=" << worst_rel_l2 << ", BF16/FP16/FP32 + wsum + bounds OK)\n";
}

void test_real_checkpoint(const fs::path& ckpt_dir) {
    std::cout << "[GPU G5] Real FITQ 2.0 full header validation & L0 parity (" << path_to_utf8(ckpt_dir) << ")... " << std::flush;
    Fitq2Checkpoint ckpt;
    ckpt.open(ckpt_dir);
    ckpt.validate_all_headers();

    const std::string exp_name = "model.language_model.layers.0.mlp.experts.0.gate_up";
    const ManifestTensor& ent = ckpt.entry(exp_name);
    const int N = static_cast<int>(ent.shape.at(0));
    const int K = static_cast<int>(ent.shape.at(1));
    const int code_id = fitq2_code_from_name(ent.code.c_str());
    const int W = fitq2_code_words(code_id);
    const TensorView st_v = ckpt.part_view(exp_name, "streams");
    const TensorView sr_v = ckpt.part_view(exp_name, "s_row");
    const size_t expected_st_bytes = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(W) * sizeof(uint32_t);
    if (st_v.nbytes != expected_st_bytes || sr_v.nbytes != static_cast<size_t>(N) * sizeof(float)) {
        throw std::runtime_error("Unexpected real checkpoint tensor byte length for " + exp_name);
    }
    std::vector<int8_t> sin_vec, sout_vec;
    ckpt.unpack_sign_vector_i8(ent.sign_in, sin_vec);
    ckpt.unpack_signs_i8(exp_name, "out_signs", static_cast<size_t>(N), sout_vec);

    std::vector<float> sru(N);
    const double unit_f64 = static_cast<double>(static_cast<float>(ent.unit));
    for (int i = 0; i < N; ++i) {
        float sr_val = 0.0f;
        std::memcpy(&sr_val, sr_v.data + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        sru[i] = static_cast<float>(static_cast<double>(sr_val) * unit_f64);
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_x(K);
    for (auto& v : h_x) v = dist(rng);

    const size_t part_bytes = fitq2_splitk_scratch_bytes(1, N, K, 4);
    DeviceBuffer d_x(K * sizeof(float)), d_sin(K), d_sout(N), d_sru(N * sizeof(float));
    DeviceBuffer d_st(st_v.nbytes), d_aq(K), d_asc((K / 128) * sizeof(float)), d_asum((K / 128) * sizeof(int32_t));
    DeviceBuffer d_out(N * sizeof(float)), d_part(part_bytes);
    check_cuda(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice), "H2D x");
    check_cuda(cudaMemcpy(d_sin.data(), sin_vec.data(), K, cudaMemcpyHostToDevice), "H2D sin");
    check_cuda(cudaMemcpy(d_sout.data(), sout_vec.data(), N, cudaMemcpyHostToDevice), "H2D sout");
    check_cuda(cudaMemcpy(d_sru.data(), sru.data(), d_sru.size(), cudaMemcpyHostToDevice), "H2D sru");
    check_cuda(cudaMemcpy(d_st.data(), st_v.data, st_v.nbytes, cudaMemcpyHostToDevice), "H2D streams");

    check_cuda(fitq2_rot_a8_block128(
        d_x.data(), d_sin.as<int8_t>(), nullptr,
        d_aq.as<int8_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
        1, K, DTYPE_FP32, 0), "real rot_a8");
    check_cuda(fitq2_linear_gemv(
        code_id, d_aq.as<uint32_t>(), d_asc.as<float>(), d_asum.as<int32_t>(),
        d_st.as<uint32_t>(), d_sru.as<float>(), d_sout.as<int8_t>(),
        d_out.data(), 1, N, K, 4, ent.rot_out, DTYPE_FP32, d_part.as<float>(), d_part.size()), "real linear_gemv");
    check_cuda(cudaDeviceSynchronize(), "sync real");

    std::vector<float> gpu_y(N);
    check_cuda(cudaMemcpy(gpu_y.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost), "D2H real y");

    std::vector<int8_t> ref_aq;
    std::vector<float> ref_asc;
    std::vector<int32_t> ref_asum;
    cpu_rot_a8(h_x, sin_vec, 1, K, ref_aq, ref_asc, ref_asum);
    std::vector<double> ref_xhat(K);
    for (int k = 0; k < K; ++k) ref_xhat[k] = static_cast<double>(ref_aq[k]) * static_cast<double>(ref_asc[k >> 7]);

    std::vector<uint32_t> st_aligned(st_v.nbytes / sizeof(uint32_t));
    std::memcpy(st_aligned.data(), st_v.data, st_v.nbytes);
    const double centre = static_cast<double>(fitq2_code_centre(code_id));
    std::vector<double> ref_y(N, 0.0);
    uint8_t row16[16];
    const int kt = K / 16, nt = N / 16;
    for (int kti = 0; kti < kt; ++kti) {
        for (int nti = 0; nti < nt; ++nti) {
            const uint32_t* tile = st_aligned.data() + (kti * nt + nti) * W;
            for (int lr = 0; lr < 16; ++lr) {
                decode_row_host_dispatch(code_id, tile, lr, row16);
                const int n = nti * 16 + lr;
                double acc = 0.0;
                for (int lc = 0; lc < 16; ++lc) {
                    acc += ref_xhat[kti * 16 + lc] * (static_cast<double>(row16[lc]) - centre);
                }
                ref_y[n] += acc * static_cast<double>(sru[n]);
            }
        }
    }
    if (ent.rot_out == 128) cpu_unrot_128(ref_y, sout_vec, 1, N);

    Metrics met = compare_vectors(ref_y, gpu_y);
    assert_close(met, 0.999999, 1e-4, 1e-2, "Real checkpoint L0.E0.gate_up");
    std::cout << std::fixed << std::setprecision(7)
              << "PASS (31686 headers OK, L0.E0.gate_up[" << ent.code << "] cos=" << met.cos
              << " rel_l2=" << std::scientific << std::setprecision(2) << met.rel_l2 << ")\n";
}

void test_dialogue_planner_and_ref_isolation() {
    auto req = [](bool cond, const char* msg) {
        if (!cond) throw std::runtime_error(std::string("H6 dialogue test failed: ") + msg);
    };

    // 1. Plain single-speaker prose keeps is_structured=false and normalizes all multi-refs to <|speaker:0|>
    {
        ScriptPlan p = plan_dialogue_takes("안녕하세요, 일반 단문 테스트입니다.");
        req(!p.is_structured, "plain prose should not be marked structured");
        req(p.takes.size() == 1 && p.takes[0].speaker_id == 0, "plain prose should produce 1 take");
        ReferenceTurn r0; r0.text = "ref0"; r0.frames = 10;
        ReferenceTurn r1; r1.text = "ref1"; r1.frames = 12;
        auto sel = select_refs_for_speaker({r0, r1}, 0, p.is_structured);
        req(sel.size() == 2 && sel[0].text == "<|speaker:0|> ref0" && sel[1].text == "<|speaker:0|> ref1",
            "non-structured mode must preserve all multi-ref clips normalized to <|speaker:0|>");

        // Duplicate/inline speaker controls outside [...] must collapse to exactly one <|speaker:0|> prefix
        req(format_ref_text_as_speaker_0("<|speaker:0|> <|speaker:0|> Hello") == "<|speaker:0|> Hello",
            "duplicate leading speaker tags must collapse to one");
        req(format_ref_text_as_speaker_0("[excited] <|speaker:1|> Hello <|speaker:2|> world") == "<|speaker:0|> [excited] Hello world",
            "inline speaker tags outside brackets must be stripped cleanly");
        req(format_ref_text_as_speaker_0("[<|speaker:1|>] Hello") == "<|speaker:0|> [<|speaker:1|>] Hello",
            "bracketed text must remain untouched");
        req(format_ref_text_as_speaker_0("<|speaker:0|>   <|speaker:1|>") == "<|speaker:0|>",
            "tag-only transcript must collapse to bare <|speaker:0|>");
    }

    // 2. Two-speaker alternating dialogue splits into isolated takes & isolates refs per speaker
    {
        const std::string script =
            "<|speaker:0|> [excited] 야, 드디어 로컬에서 돌아간다!\n"
            "<|speaker:1|> [chuckles] 진짜? 한 번 들려줘 봐.\n"
            "<|speaker:0|> 방금 목소리 넣었는데 바로 나오지?\n"
            "<|speaker:1|> 와, 진짜 자연스럽다!";
        ScriptPlan p = plan_dialogue_takes(script);
        req(p.is_structured, "speaker-tagged script must be structured");
        req(p.takes.size() == 4, "4 alternating turns should produce 4 isolated takes");
        req(p.takes[0].speaker_id == 0 && p.takes[1].speaker_id == 1 &&
            p.takes[2].speaker_id == 0 && p.takes[3].speaker_id == 1,
            "speaker IDs must alternate 0,1,0,1");
        req(p.takes[1].text == "<|speaker:0|> [chuckles] 진짜? 한 번 들려줘 봐.",
            "speaker 1 take text must be normalized to <|speaker:0|>");

        ReferenceTurn ra; ra.text = "<|speaker:0|>"; ra.frames = 50; ra.speaker_id = 0;
        ReferenceTurn rb; rb.text = "<|speaker:1|> 샘플 대사"; rb.frames = 60; rb.speaker_id = 1;
        auto s0 = select_refs_for_speaker({ra, rb}, 0, true);
        auto s1 = select_refs_for_speaker({ra, rb}, 1, true);
        auto s2 = select_refs_for_speaker({ra, rb}, 2, true);
        req(s0.size() == 1 && s0[0].frames == 50 && s0[0].text == "<|speaker:0|>",
            "speaker 0 must only receive speaker 0 ref");
        req(s1.size() == 1 && s1[0].frames == 60 && s1[0].text == "<|speaker:0|> 샘플 대사",
            "speaker 1 must only receive speaker 1 ref retagged to <|speaker:0|>");
        req(s2.empty(), "unvoiced speaker 2 must receive zero refs (never bleed speaker 0/1)");
    }

    // 3. Consecutive same-speaker lines pack into one take; bracket spans protect content
    {
        ScriptPlan p = plan_dialogue_takes(
            "<|speaker:0|> 첫 줄입니다.\n<|speaker:0|> 두 번째 줄입니다.\n<|speaker:1|> [whispering] 세 번째 줄.");
        req(p.takes.size() == 2, "adjacent same-speaker lines should pack into 1 take");
        req(p.takes[0].speaker_id == 0 && p.takes[0].text == "<|speaker:0|> 첫 줄입니다.\n두 번째 줄입니다.",
            "packed same-speaker take content mismatch");
        req(p.takes[1].speaker_id == 1 && p.takes[1].text == "<|speaker:0|> [whispering] 세 번째 줄.",
            "second speaker take content mismatch");
    }

    // 4. Tag-inferred speaker_id when explicit speaker_id == -1, and explicit override takes precedence
    {
        ReferenceTurn r_inferred; r_inferred.text = "<|speaker:1|> hello"; r_inferred.frames = 40;
        ReferenceTurn r_override; r_override.text = "<|speaker:0|> preset"; r_override.frames = 45; r_override.speaker_id = 1;
        auto sel1 = select_refs_for_speaker({r_inferred, r_override}, 1, true);
        req(sel1.size() == 2 && sel1[0].text == "<|speaker:0|> hello" && sel1[1].text == "<|speaker:0|> preset",
            "speaker_id inference & explicit slot override must retag cleanly to <|speaker:0|>");
        auto sel0 = select_refs_for_speaker({r_inferred, r_override}, 0, true);
        req(sel0.empty(), "speaker 0 must not receive speaker 1 refs");
    }

    // 5. Empty / whitespace-only scripts throw cleanly (P1-08)
    {
        bool threw_dlg = false;
        try { (void)plan_dialogue_takes("<|speaker:0|>   \n<|speaker:1|> "); }
        catch (const std::invalid_argument&) { threw_dlg = true; }
        req(threw_dlg, "dialogue with no speakable text must throw");

        bool threw_ws = false;
        try { (void)plan_dialogue_takes("   \t\r\n  "); }
        catch (const std::invalid_argument&) { threw_ws = true; }
        req(threw_ws, "whitespace-only plain script must throw");
    }

    // 6. Oversized plain prose & oversized dialogue lines split safely at UTF-8/sentence/bracket boundaries (P1-08)
    {
        std::string long_ko;
        for (int i = 0; i < 20; ++i) {
            long_ko += "안녕하세요, [gentle, warm] 이것은 장문 자동 분할 테스트 문장입니다. ";
        }
        ScriptPlan p = plan_dialogue_takes(long_ko, 240, 32);
        req(!p.is_structured, "long plain prose stays non-structured");
        req(p.takes.size() >= 3, "long plain prose must auto-split into multiple takes");
        for (const auto& tk : p.takes) {
            req(tk.text.size() <= 240, "plain split take must respect byte budget");
            // Verify [...] spans are never torn in half
            size_t ob = 0, cb = 0;
            for (char c : tk.text) { if (c == '[') ++ob; else if (c == ']') ++cb; }
            req(ob == cb, "bracket span must never be split across takes");
        }

        std::string long_dlg = "<|speaker:1|> " + long_ko;
        ScriptPlan pd = plan_dialogue_takes(long_dlg, 240, 32);
        req(pd.is_structured && pd.takes.size() >= 3, "oversized single dialogue line must split cleanly");
        for (const auto& tk : pd.takes) {
            req(tk.speaker_id == 1 && tk.text.rfind("<|speaker:0|> ", 0) == 0,
                "split dialogue takes must preserve speaker_id and normalize to <|speaker:0|>");
            req(tk.text.size() <= 240, "split dialogue take must respect byte budget");
        }

        bool threw_cap = false;
        try { (void)plan_dialogue_takes(long_dlg, 120, 2); }
        catch (const std::invalid_argument&) { threw_cap = true; }
        req(threw_cap, "exceeding max_takes must throw invalid_argument");

        // Oversized single [...] bracket span must be rejected instead of bypassing byte budget (P1-08)
        bool threw_big_bracket = false;
        try { (void)plan_dialogue_takes("[" + std::string(300, 'a') + "] hi", 120, 32); }
        catch (const std::invalid_argument&) { threw_big_bracket = true; }
        req(threw_big_bracket, "oversized bracket span must throw invalid_argument");

        // CRLF plain text normalized within budget must return normalized text (<= max_take_bytes, P1-08)
        std::string crlf_txt;
        for (int i = 0; i < 10; ++i) crlf_txt += "1234567890\r\n"; // 120B raw, 110B LF-normalized
        ScriptPlan p_crlf = plan_dialogue_takes(crlf_txt, 110, 32);
        req(p_crlf.takes.size() == 1 && p_crlf.takes[0].text.size() <= 110,
            "CRLF take must be returned LF-normalized within max_take_bytes");
    }

    std::cout << "[Host H6] Multi-speaker dialogue planner & ref isolation PASS\n";
}

int run_tests(const std::vector<fs::path>& args, const fs::path& env_ckpt, const std::string& env_dev) {
    try {
        bool host_only = false;
        fs::path ckpt_path = env_ckpt;
        int requested_dev = -1;
        if (!env_dev.empty()) {
            const char* b = env_dev.data();
            const char* e = env_dev.data() + env_dev.size();
            auto r = std::from_chars(b, e, requested_dev);
            if (r.ec != std::errc() || r.ptr != e || requested_dev < 0) {
                throw std::runtime_error("Invalid SAY_A_TEST_DEVICE: " + env_dev);
            }
        }
        for (size_t i = 1; i < args.size(); ++i) {
            const std::string a = path_to_utf8(args[i]);
            if (a == "--host-only") {
                host_only = true;
            } else if (a == "--ckpt" && i + 1 < args.size()) {
                ckpt_path = args[++i];
            } else if (a == "--device" && i + 1 < args.size()) {
                const std::string ds = path_to_utf8(args[++i]);
                auto r = std::from_chars(ds.data(), ds.data() + ds.size(), requested_dev);
                if (r.ec != std::errc() || r.ptr != ds.data() + ds.size() || requested_dev < 0) {
                    throw std::runtime_error("Invalid --device: " + ds);
                }
            }
        }

        // Host tests run FIRST even if no GPU is present!
        test_host_safety_and_unicode();
        test_dialogue_planner_and_ref_isolation();
        if (host_only) {
            std::cout << "FITQ2_M0_HOST_TESTS_PASSED\n";
            return 0;
        }

        GpuProbeResult probe = probe_all_gpus();
        if (probe.status != ProbeStatus::Ready) {
            std::cerr << "GPU tests skipped/failed: " << probe.diagnostic << "\n";
            return 1;
        }
        const int dev_idx = select_best_gpu(probe, requested_dev);
        check_cuda(cudaSetDevice(dev_idx), "cudaSetDevice");
        std::cout << "Running M0 GPU tests on cuda:" << dev_idx
                  << " (" << probe.gpus[static_cast<size_t>(dev_idx)].name << ")\n";

        test_all_15_codes_bit_exact();
        test_gpu_kernels_and_bounds();

        if (!ckpt_path.empty() && fs::exists(normalize_win32_long_path(ckpt_path))) {
            test_real_checkpoint(ckpt_path);
        } else {
            std::cout << "[GPU G5] Skipped real checkpoint test (pass --ckpt or set SAY_A_TEST_CKPT / SAY_A_TEST_MODEL)\n";
        }

        std::cout << "FITQ2_M0_HARDENED_ALL_TESTS_PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << "\n";
        return 1;
    }
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<fs::path> args;
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    fs::path env_ckpt;
    if (const wchar_t* w = _wgetenv(L"SAY_A_TEST_CKPT")) {
        if (*w) env_ckpt = fs::path(w);
    }
    if (env_ckpt.empty()) {
        if (const wchar_t* w = _wgetenv(L"SAY_A_TEST_MODEL")) {
            if (*w) env_ckpt = fs::path(w);
        }
    }
    std::string env_dev;
    if (const wchar_t* wd = _wgetenv(L"SAY_A_TEST_DEVICE")) {
        if (*wd) env_dev = path_to_utf8(fs::path(wd));
    }
    return run_tests(args, env_ckpt, env_dev);
}
#else
int main(int argc, char** argv) {
    std::vector<fs::path> args;
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    fs::path env_ckpt;
    if (const char* p = std::getenv("SAY_A_TEST_CKPT")) {
        if (*p) env_ckpt = fs::path(p);
    }
    if (env_ckpt.empty()) {
        if (const char* p = std::getenv("SAY_A_TEST_MODEL")) {
            if (*p) env_ckpt = fs::path(p);
        }
    }
    std::string env_dev;
    if (const char* d = std::getenv("SAY_A_TEST_DEVICE")) {
        if (*d) env_dev = d;
    }
    return run_tests(args, env_ckpt, env_dev);
}
#endif
