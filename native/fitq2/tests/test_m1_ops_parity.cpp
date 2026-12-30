// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// M1-B Parity Suite:
//   - All pure-CUDA Drama 3 layer math ops (Zero cuBLAS, Zero Triton, Zero PyTorch)
//   - Full real Layer 0 (Gated DeltaNet + 256-expert MoE + Shared) prefill T=16 + decode T=1
//   - Full real Layer 3 (Full GQA Attn + 256-expert MoE + Shared) prefill T=16 + decode T=1
//   - Verified against golden tensors across both plain8-core and packed-core checkpoints

#include "say_a/config.h"
#include "say_a/cuda_utils.h"
#include "say_a/fitq2_kernels.h"
#include "say_a/gpu_compat.h"
#include "say_a/manifest.h"
#include "say_a/ops.h"
#include "say_a/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace say_a::fitq2;
namespace fs = std::filesystem;

namespace {

#define CHECK_CUDA(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _e = (expr);                                                         \
        if (_e != cudaSuccess) {                                                         \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e) + " at " #expr); \
        }                                                                                \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                            \
    do {                                                                                 \
        if (!(cond)) throw std::runtime_error(std::string("ASSERT FAILED: ") + (msg));   \
    } while (0)

size_t view_numel(const TensorView& v) {
    size_t n = 1;
    for (int64_t d : v.shape) n *= static_cast<size_t>(d);
    return n;
}

void copy_h2d(DeviceBuffer& dst, const void* src, size_t nbytes) {
    if (dst.size() < nbytes) CHECK_CUDA(dst.allocate(nbytes));
    if (nbytes > 0) CHECK_CUDA(cudaMemcpy(dst.data(), src, nbytes, cudaMemcpyHostToDevice));
}

DeviceBuffer upload_view(const TensorView& v) {
    DeviceBuffer buf;
    copy_h2d(buf, v.data, v.nbytes);
    return buf;
}

std::vector<float> view_to_f32(const TensorView& v);

DeviceBuffer upload_view_as_f32(const TensorView& v) {
    auto f32 = view_to_f32(v);
    DeviceBuffer buf;
    copy_h2d(buf, f32.data(), f32.size() * sizeof(float));
    return buf;
}

struct ParityStats {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    bool all_finite = true;
};

float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float fp16_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

template <typename T>
T read_unaligned(const uint8_t* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

std::vector<float> view_to_f32(const TensorView& v) {
    size_t n = view_numel(v);
    std::vector<float> out(n);
    if (v.dtype == "F32") {
        CHECK_TRUE(v.nbytes == n * sizeof(float), "F32 byte size mismatch");
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == "BF16") {
        CHECK_TRUE(v.nbytes == n * sizeof(uint16_t), "BF16 byte size mismatch");
        for (size_t i = 0; i < n; ++i) {
            out[i] = bf16_to_f32(read_unaligned<uint16_t>(v.data + i * sizeof(uint16_t)));
        }
    } else if (v.dtype == "F16") {
        CHECK_TRUE(v.nbytes == n * sizeof(uint16_t), "F16 byte size mismatch");
        for (size_t i = 0; i < n; ++i) {
            out[i] = fp16_to_f32(read_unaligned<uint16_t>(v.data + i * sizeof(uint16_t)));
        }
    } else {
        throw std::runtime_error("Unsupported golden dtype: " + v.dtype);
    }
    return out;
}

std::vector<float> dev_to_f32(const void* d_ptr, size_t n, int dtype) {
    std::vector<float> out(n);
    if (dtype == DTYPE_FP32) {
        CHECK_CUDA(cudaMemcpy(out.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        std::vector<uint16_t> raw(n);
        CHECK_CUDA(cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            out[i] = (dtype == DTYPE_BF16) ? bf16_to_f32(raw[i]) : fp16_to_f32(raw[i]);
        }
    }
    return out;
}

ParityStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    CHECK_TRUE(got.size() == ref.size(), "size mismatch in compare_f32");
    ParityStats st;
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = got[i], r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            st.all_finite = false;
            return st;
        }
        double dg = g, dr = r;
        dot += dg * dr;
        ng += dg * dg;
        nr += dr * dr;
        double d = dg - dr;
        diff2 += d * d;
        st.max_abs = std::max(st.max_abs, std::abs(d));
    }
    st.cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    st.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    return st;
}

void assert_parity(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref,
                   double min_cos, double max_rel_l2) {
    ParityStats st = compare_f32(got, ref);
    double ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) { ng += double(got[i]) * got[i]; nr += double(ref[i]) * ref[i]; }
    std::cout << "  " << label << ": cos=" << st.cos << " rel_l2=" << st.rel_l2
              << " max_abs=" << st.max_abs
              << " norm_ratio=" << (nr > 0 ? std::sqrt(ng / nr) : 1.0)
              << (st.all_finite ? "" : " [NON-FINITE!]") << "\n";
    CHECK_TRUE(st.all_finite, label + " produced NaN/Inf");
    CHECK_TRUE(st.cos >= min_cos, label + " cosine below threshold");
    CHECK_TRUE(st.rel_l2 <= max_rel_l2, label + " rel_l2 above threshold");
}

int pick_test_gpu(int requested) {
    GpuProbeResult probe = probe_all_gpus();
    CHECK_TRUE(probe.status == ProbeStatus::Ready, "CUDA unavailable: " + probe.diagnostic);
    const int dev = select_best_gpu(probe, requested);
    const auto& g = probe.gpus[static_cast<size_t>(dev)];
    std::cout << "[M1-B] Using GPU " << dev << ": " << g.name
              << " (sm_" << g.major << g.minor << ")\n";
    return dev;
}

// ===========================================================================
// Minimal Unified FITQ2 Linear Helper (plain8 or packed)
// ===========================================================================
struct TestFitq2Linear {
    std::string kind;
    int code_id = -1;
    int N = 0;
    int K = 0;
    int rot_in = 1;
    int rot_out = 1;
    float unit = 1.0f;
    DeviceBuffer u8_or_streams;
    DeviceBuffer s_row;
    DeviceBuffer s_row_unit;
    DeviceBuffer signs_in;
    DeviceBuffer signs_out;

    void forward(const void* x, void* y, int M, int dtype, DeviceBuffer& scratch) const {
        const int n_blk = K / 128;
        DeviceBuffer a_q, a_sc, a_sum;
        CHECK_CUDA(a_q.allocate(static_cast<size_t>(M) * K));
        CHECK_CUDA(a_sc.allocate(static_cast<size_t>(M) * n_blk * sizeof(float)));
        CHECK_CUDA(a_sum.allocate(static_cast<size_t>(M) * n_blk * sizeof(int32_t)));
        CHECK_CUDA(fitq2_rot_a8_block128(
            x, signs_in.as<int8_t>(), nullptr,
            a_q.as<int8_t>(), a_sc.as<float>(), a_sum.as<int32_t>(),
            M, K, dtype, 0));

        if (M <= 16) {
            int split_k = 1;
            int grid_n = (N + 127) >> 7;
            int grid_m = (M <= 2) ? 1 : ((M + 3) >> 2);
            if (grid_n * grid_m < 108) {
                for (int cand : {8, 4, 2}) {
                    if (cand <= n_blk && n_blk >= cand * 2 && grid_n * grid_m * cand <= 432) {
                        split_k = cand;
                        break;
                    }
                }
            }
            size_t need = fitq2_splitk_scratch_bytes(M, N, K, split_k);
            if (scratch.size() < need) CHECK_CUDA(scratch.allocate(need));

            if (kind == "plain8") {
                CHECK_CUDA(fitq2_plain8_gemv(
                    a_q.as<uint32_t>(), a_sc.as<float>(), a_sum.as<int32_t>(),
                    u8_or_streams.as<uint8_t>(), s_row.as<float>(), signs_out.as<int8_t>(),
                    y, M, N, K, split_k, rot_out, dtype,
                    need ? scratch.as<float>() : nullptr, need));
            } else {
                CHECK_CUDA(fitq2_linear_gemv(
                    code_id,
                    a_q.as<uint32_t>(), a_sc.as<float>(), a_sum.as<int32_t>(),
                    u8_or_streams.as<uint32_t>(), s_row_unit.as<float>(), signs_out.as<int8_t>(),
                    y, M, N, K, split_k, rot_out, dtype,
                    need ? scratch.as<float>() : nullptr, need));
            }
        } else {
            DeviceBuffer x_hat, w_tilde, y_tilde;
            CHECK_CUDA(x_hat.allocate(static_cast<size_t>(M) * K * 2));
            CHECK_CUDA(w_tilde.allocate(static_cast<size_t>(N) * K * 2));
            CHECK_CUDA(y_tilde.allocate(static_cast<size_t>(M) * N * 2));
            CHECK_CUDA(fitq2_a8_dequant(a_q.as<int8_t>(), a_sc.as<float>(), x_hat.data(), static_cast<size_t>(M) * K, dtype));
            if (kind == "plain8") {
                CHECK_CUDA(fitq2_dequant_plain8(u8_or_streams.as<uint8_t>(), s_row.as<float>(), w_tilde.data(), N, K, dtype));
            } else {
                CHECK_CUDA(fitq2_dequant_tiles(code_id, u8_or_streams.as<uint32_t>(), s_row.as<float>(), unit, w_tilde.data(), 1, N, K, dtype));
            }
            CHECK_CUDA(ops_dense_linear(x_hat.data(), w_tilde.data(), nullptr, y_tilde.data(), M, N, K, dtype, dtype));
            if (rot_out == 128) {
                CHECK_CUDA(fitq2_unrot_out_128(y_tilde.data(), signs_out.as<int8_t>(), nullptr, y, M, N, kInvSqrt128, dtype, dtype, 0));
            } else {
                CHECK_CUDA(cudaMemcpy(y, y_tilde.data(), static_cast<size_t>(M) * N * 2, cudaMemcpyDeviceToDevice));
            }
        }
    }
};

TestFitq2Linear load_test_linear(const Fitq2Checkpoint& ckpt, const std::string& name) {
    const auto& ent = ckpt.entry(name);
    TestFitq2Linear lin;
    lin.kind = ent.kind;
    lin.N = static_cast<int>(ent.shape[0]);
    lin.K = static_cast<int>(ent.shape[1]);
    lin.rot_in = ent.rot_in;
    lin.rot_out = ent.rot_out;
    lin.unit = static_cast<float>(ent.unit);
    if (ent.kind == "packed") {
        lin.code_id = fitq2_code_from_name(ent.code.c_str());
        CHECK_TRUE(lin.code_id >= 0, "unknown code: " + ent.code);
        lin.u8_or_streams = upload_view(ckpt.part_view(name, "streams"));
    } else if (ent.kind == "plain8") {
        lin.u8_or_streams = upload_view(ckpt.part_view(name, "u8"));
    } else {
        throw std::runtime_error("Unsupported linear kind: " + ent.kind);
    }
    auto sr = ckpt.part_view(name, "s_row");
    CHECK_TRUE(sr.nbytes == static_cast<size_t>(lin.N) * sizeof(float), "s_row byte size mismatch for " + name);
    lin.s_row = upload_view(sr);
    if (ent.kind == "packed") {
        std::vector<float> sru(lin.N);
        for (int i = 0; i < lin.N; ++i) {
            const float sr_i = read_unaligned<float>(sr.data + static_cast<size_t>(i) * sizeof(float));
            sru[i] = static_cast<float>(static_cast<double>(sr_i) * static_cast<double>(lin.unit));
        }
        copy_h2d(lin.s_row_unit, sru.data(), sru.size() * sizeof(float));
    }
    if (lin.rot_in > 1 && !ent.sign_in.empty()) {
        std::vector<int8_t> si;
        ckpt.unpack_sign_vector_i8(ent.sign_in, si);
        copy_h2d(lin.signs_in, si.data(), si.size());
    }
    if (lin.rot_out > 1) {
        std::vector<int8_t> so;
        ckpt.unpack_signs_i8(name, "out_signs", static_cast<size_t>(lin.N), so);
        copy_h2d(lin.signs_out, so.data(), so.size());
    }
    return lin;
}

struct TestMoE {
    int E = 256, H = 2048, I = 512, top_k = 8;
    int gu_code_id = -1, dn_code_id = -1;
    int gu_rot_out = 128, dn_rot_out = 128;
    bool gu_per_expert_in = false;
    bool dn_per_expert_in = false;
    DeviceBuffer gate_w, sgate_w;
    TestFitq2Linear sh_g, sh_u, sh_dn;
    DeviceBuffer gu_streams, gu_sru, gu_so, gu_si;
    DeviceBuffer dn_streams, dn_sru, dn_so, dn_si;

    void load(const Fitq2Checkpoint& ckpt, int li) {
        std::string lp = "model.language_model.layers." + std::to_string(li);
        gate_w = upload_view(ckpt.part_view(lp + ".mlp.gate.weight", "data"));
        sgate_w = upload_view(ckpt.part_view(lp + ".mlp.shared_expert_gate.weight", "data"));
        sh_g = load_test_linear(ckpt, lp + ".mlp.shared_expert.gate_proj.weight");
        sh_u = load_test_linear(ckpt, lp + ".mlp.shared_expert.up_proj.weight");
        sh_dn = load_test_linear(ckpt, lp + ".mlp.shared_expert.down_proj.weight");

        auto pack_proj = [&](const std::string& proj, int& code_id, int& rot_out, bool& per_exp,
                             DeviceBuffer& d_st, DeviceBuffer& d_sru, DeviceBuffer& d_so, DeviceBuffer& d_si) {
            std::string e0n = lp + ".mlp.experts.0." + proj;
            const auto& e0 = ckpt.entry(e0n);
            code_id = fitq2_code_from_name(e0.code.c_str());
            rot_out = e0.rot_out;
            int N = static_cast<int>(e0.shape[0]);
            int K = static_cast<int>(e0.shape[1]);
            int W = fitq2_code_words(code_id);
            size_t st_words_per_exp = static_cast<size_t>(K / 16) * (N / 16) * W;

            std::vector<uint32_t> all_st(static_cast<size_t>(E) * st_words_per_exp);
            std::vector<float> all_sru(static_cast<size_t>(E) * N);
            std::vector<int8_t> all_so(static_cast<size_t>(E) * N);
            std::string first_sk = e0.sign_in;
            per_exp = false;

            std::vector<int8_t> tmp_so;
            for (int e = 0; e < E; ++e) {
                std::string tn = lp + ".mlp.experts." + std::to_string(e) + "." + proj;
                const auto& ent = ckpt.entry(tn);
                CHECK_TRUE(ent.kind == "packed" && ent.code == e0.code && ent.rot_out == rot_out &&
                           ent.shape.size() == 2 && ent.shape[0] == N && ent.shape[1] == K,
                           "Inconsistent expert metadata for " + tn);
                if (ent.sign_in != first_sk) per_exp = true;
                auto sv = ckpt.part_view(tn, "streams");
                CHECK_TRUE(sv.nbytes == st_words_per_exp * sizeof(uint32_t), "streams byte size mismatch for " + tn);
                std::memcpy(all_st.data() + static_cast<size_t>(e) * st_words_per_exp, sv.data, sv.nbytes);
                auto sr = ckpt.part_view(tn, "s_row");
                CHECK_TRUE(sr.nbytes == static_cast<size_t>(N) * sizeof(float), "s_row byte size mismatch for " + tn);
                float uf = static_cast<float>(ent.unit);
                for (int i = 0; i < N; ++i) {
                    const float sr_i = read_unaligned<float>(sr.data + static_cast<size_t>(i) * sizeof(float));
                    all_sru[static_cast<size_t>(e) * N + i] = static_cast<float>(static_cast<double>(sr_i) * static_cast<double>(uf));
                }
                if (rot_out > 1) {
                    ckpt.unpack_signs_i8(tn, "out_signs", static_cast<size_t>(N), tmp_so);
                    std::memcpy(all_so.data() + static_cast<size_t>(e) * N, tmp_so.data(), N);
                }
            }
            copy_h2d(d_st, all_st.data(), all_st.size() * 4);
            copy_h2d(d_sru, all_sru.data(), all_sru.size() * 4);
            if (rot_out > 1) copy_h2d(d_so, all_so.data(), all_so.size());

            if (!per_exp && !first_sk.empty()) {
                std::vector<int8_t> si;
                ckpt.unpack_sign_vector_i8(first_sk, si);
                copy_h2d(d_si, si.data(), si.size());
            } else {
                std::vector<int8_t> all_si(static_cast<size_t>(E) * K, 1);
                std::vector<int8_t> tmp_si;
                for (int e = 0; e < E; ++e) {
                    std::string tn = lp + ".mlp.experts." + std::to_string(e) + "." + proj;
                    const auto& ent = ckpt.entry(tn);
                    if (!ent.sign_in.empty()) {
                        ckpt.unpack_sign_vector_i8(ent.sign_in, tmp_si);
                        std::memcpy(all_si.data() + static_cast<size_t>(e) * K, tmp_si.data(), K);
                    }
                }
                copy_h2d(d_si, all_si.data(), all_si.size());
            }
        };

        pack_proj("gate_up", gu_code_id, gu_rot_out, gu_per_expert_in, gu_streams, gu_sru, gu_so, gu_si);
        pack_proj("down", dn_code_id, dn_rot_out, dn_per_expert_in, dn_streams, dn_sru, dn_so, dn_si);
    }

    void forward(const void* x, void* out, int M, int dtype, DeviceBuffer& scratch) const {
        const int P = M * top_k;
        DeviceBuffer r_logits, topk_w, topk_ids;
        CHECK_CUDA(r_logits.allocate(static_cast<size_t>(M) * E * 2));
        CHECK_CUDA(topk_w.allocate(static_cast<size_t>(P) * 2));
        CHECK_CUDA(topk_ids.allocate(static_cast<size_t>(P) * sizeof(int64_t)));
        CHECK_CUDA(ops_dense_linear(x, gate_w.data(), nullptr, r_logits.data(), M, E, H, dtype, dtype));
        CHECK_CUDA(ops_moe_router_topk(r_logits.data(), topk_w.data(), topk_ids.as<int64_t>(), M, E, top_k, dtype));

        // Shared expert
        DeviceBuffer sg_out, su_out, sh_mid, sh_dn_out, sh_gate;
        CHECK_CUDA(sg_out.allocate(static_cast<size_t>(M) * I * 2));
        CHECK_CUDA(su_out.allocate(static_cast<size_t>(M) * I * 2));
        CHECK_CUDA(sh_mid.allocate(static_cast<size_t>(M) * I * 2));
        CHECK_CUDA(sh_dn_out.allocate(static_cast<size_t>(M) * H * 2));
        CHECK_CUDA(sh_gate.allocate(static_cast<size_t>(M) * 2));
        sh_g.forward(x, sg_out.data(), M, dtype, scratch);
        sh_u.forward(x, su_out.data(), M, dtype, scratch);
        CHECK_CUDA(ops_silu_mul_pair(sg_out.data(), su_out.data(), sh_mid.data(), M, I, dtype));
        sh_dn.forward(sh_mid.data(), sh_dn_out.data(), M, dtype, scratch);
        CHECK_CUDA(ops_dense_linear(x, sgate_w.data(), nullptr, sh_gate.data(), M, 1, H, dtype, dtype));
        CHECK_CUDA(ops_mul_sigmoid_scalar_gate(sh_dn_out.data(), sh_gate.data(), sh_dn_out.data(), M, H, dtype));

        // Routed MoE
        DeviceBuffer x_aq, x_sc, x_sum;
        CHECK_CUDA(x_aq.allocate(static_cast<size_t>(M) * H));
        CHECK_CUDA(x_sc.allocate(static_cast<size_t>(M) * (H / 128) * 4));
        CHECK_CUDA(x_sum.allocate(static_cast<size_t>(M) * (H / 128) * 4));
        CHECK_CUDA(fitq2_rot_a8_block128(x, gu_si.as<int8_t>(), nullptr,
            x_aq.as<int8_t>(), x_sc.as<float>(), x_sum.as<int32_t>(), M, H, dtype, 0));

        DeviceBuffer gu_out, mid_aq, mid_sc, mid_sum, dn_out;
        CHECK_CUDA(gu_out.allocate(static_cast<size_t>(P) * (2 * I) * 2));
        CHECK_CUDA(mid_aq.allocate(static_cast<size_t>(P) * I));
        CHECK_CUDA(mid_sc.allocate(static_cast<size_t>(P) * (I / 128) * 4));
        CHECK_CUDA(mid_sum.allocate(static_cast<size_t>(P) * (I / 128) * 4));
        CHECK_CUDA(dn_out.allocate(static_cast<size_t>(P) * H * 2));

        if (M == 1) {
            size_t need = fitq2_splitk_scratch_bytes(P, 2 * I, H, 2);
            if (scratch.size() < need) CHECK_CUDA(scratch.allocate(need));
            CHECK_CUDA(fitq2_moe_gemv(
                gu_code_id, x_aq.as<uint32_t>(), x_sc.as<float>(), x_sum.as<int32_t>(),
                topk_ids.as<int64_t>(), gu_streams.as<uint32_t>(), gu_sru.as<float>(), gu_so.as<int8_t>(),
                gu_out.data(), P, 2 * I, H, top_k, 2, gu_rot_out, dtype, scratch.as<float>(), need));
            CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
                gu_out.data(), dn_si.as<int8_t>(), dn_per_expert_in ? topk_ids.as<int64_t>() : nullptr,
                mid_aq.as<int8_t>(), mid_sc.as<float>(), mid_sum.as<int32_t>(),
                P, I, dtype, dn_per_expert_in ? 1 : 0));
            size_t need2 = fitq2_splitk_scratch_bytes(P, H, I, 2);
            if (scratch.size() < need2) CHECK_CUDA(scratch.allocate(need2));
            CHECK_CUDA(fitq2_moe_gemv(
                dn_code_id, mid_aq.as<uint32_t>(), mid_sc.as<float>(), mid_sum.as<int32_t>(),
                topk_ids.as<int64_t>(), dn_streams.as<uint32_t>(), dn_sru.as<float>(), dn_so.as<int8_t>(),
                dn_out.data(), P, H, I, 1, 2, dn_rot_out, dtype, scratch.as<float>(), need2));
        } else {
            DeviceBuffer s_tok, s_pair, s_eid, t_eid, t_start, t_len, n_tiles;
            CHECK_CUDA(s_tok.allocate(P * sizeof(int32_t)));
            CHECK_CUDA(s_pair.allocate(P * sizeof(int32_t)));
            CHECK_CUDA(s_eid.allocate(P * sizeof(int64_t)));
            int max_tiles = E + P;
            CHECK_CUDA(t_eid.allocate(max_tiles * sizeof(int32_t)));
            CHECK_CUDA(t_start.allocate(max_tiles * sizeof(int32_t)));
            CHECK_CUDA(t_len.allocate(max_tiles * sizeof(int32_t)));
            CHECK_CUDA(n_tiles.allocate(sizeof(int32_t)));

            CHECK_CUDA(fitq2_moe_sort_tiles(
                topk_ids.as<int64_t>(), s_tok.as<int32_t>(), s_pair.as<int32_t>(), s_eid.as<int64_t>(),
                t_eid.as<int32_t>(), t_start.as<int32_t>(), t_len.as<int32_t>(), n_tiles.as<int32_t>(),
                P, E, top_k));
            int grid_y = std::min(256, max_tiles);
            CHECK_CUDA(fitq2_moe_grouped_gemv(
                gu_code_id, x_aq.as<uint32_t>(), x_sc.as<float>(), x_sum.as<int32_t>(),
                s_tok.as<int32_t>(), t_eid.as<int32_t>(), t_start.as<int32_t>(), t_len.as<int32_t>(), n_tiles.as<int32_t>(),
                gu_streams.as<uint32_t>(), gu_sru.as<float>(), gu_so.as<int8_t>(),
                gu_out.data(), 2 * I, H, gu_rot_out, dtype, 1, grid_y));
            CHECK_CUDA(fitq2_silu_mul_rot_a8_block128(
                gu_out.data(), dn_si.as<int8_t>(), dn_per_expert_in ? s_eid.as<int64_t>() : nullptr,
                mid_aq.as<int8_t>(), mid_sc.as<float>(), mid_sum.as<int32_t>(),
                P, I, dtype, dn_per_expert_in ? 1 : 0));
            CHECK_CUDA(fitq2_moe_grouped_gemv(
                dn_code_id, mid_aq.as<uint32_t>(), mid_sc.as<float>(), mid_sum.as<int32_t>(),
                s_pair.as<int32_t>(), t_eid.as<int32_t>(), t_start.as<int32_t>(), t_len.as<int32_t>(), n_tiles.as<int32_t>(),
                dn_streams.as<uint32_t>(), dn_sru.as<float>(), dn_so.as<int8_t>(),
                dn_out.data(), H, I, dn_rot_out, dtype, 0, grid_y));
        }

        CHECK_CUDA(fitq2_moe_weighted_sum_add(dn_out.data(), topk_w.data(), sh_dn_out.data(), out, M, top_k, H, dtype, dtype, dtype));
    }
};

void run_primitive_tests(const SafetensorsFile& g) {
    std::cout << "\n[P1..P6] Primitive CUDA Ops Parity\n";

    struct DtSpec { const char* name; int code; size_t elem; double min_cos; double max_rel; };
    const DtSpec dts[] = {
        {"bf16", DTYPE_BF16, 2, 0.9999, 1.0e-2},
        {"fp16", DTYPE_FP16, 2, 0.99999, 2.0e-3},
        {"fp32", DTYPE_FP32, 4, 0.9999999, 1.0e-5},
    };
    for (const auto& ds : dts) {
        std::string tn = ds.name;
        {
            auto x = upload_view(g.tensor("gemv_s_" + tn + "_x"));
            auto w = upload_view(g.tensor("gemv_s_" + tn + "_w"));
            auto b = upload_view(g.tensor("gemv_s_" + tn + "_b"));
            auto ref = view_to_f32(g.tensor("gemv_s_" + tn + "_y"));
            DeviceBuffer y; CHECK_CUDA(y.allocate(2 * 32 * ds.elem));
            CHECK_CUDA(ops_dense_linear(x.data(), w.data(), b.data(), y.data(), 2, 32, 2048, ds.code, ds.code));
            CHECK_CUDA(cudaDeviceSynchronize());
            assert_parity("gemv_small_" + tn, dev_to_f32(y.data(), 2 * 32, ds.code), ref, ds.min_cos, ds.max_rel);
        }
        {
            auto x = upload_view(g.tensor("gemv_g_" + tn + "_x"));
            auto w = upload_view(g.tensor("gemv_g_" + tn + "_w"));
            auto ref = view_to_f32(g.tensor("gemv_g_" + tn + "_y"));
            DeviceBuffer y; CHECK_CUDA(y.allocate(2 * 256 * ds.elem));
            CHECK_CUDA(ops_dense_linear(x.data(), w.data(), nullptr, y.data(), 2, 256, 2048, ds.code, ds.code));
            CHECK_CUDA(cudaDeviceSynchronize());
            assert_parity("gemv_gen_" + tn, dev_to_f32(y.data(), 2 * 256, ds.code), ref, ds.min_cos, ds.max_rel);
        }
        {
            auto x = upload_view(g.tensor("gemm_" + tn + "_x"));
            auto w = upload_view(g.tensor("gemm_" + tn + "_w"));
            auto b = upload_view(g.tensor("gemm_" + tn + "_b"));
            auto ref = view_to_f32(g.tensor("gemm_" + tn + "_y"));
            DeviceBuffer y; CHECK_CUDA(y.allocate(37 * 144 * ds.elem));
            CHECK_CUDA(ops_dense_linear(x.data(), w.data(), b.data(), y.data(), 37, 144, 256, ds.code, ds.code));
            CHECK_CUDA(cudaDeviceSynchronize());
            assert_parity("gemm_" + tn, dev_to_f32(y.data(), 37 * 144, ds.code), ref, ds.min_cos, ds.max_rel);
        }
    }

    // RMSNorm & GatedRMSNorm (strided z)
    {
        auto x = upload_view(g.tensor("rmsnorm_x"));
        auto w = upload_view(g.tensor("rmsnorm_w"));
        DeviceBuffer y_zc, y_ord;
        CHECK_CUDA(y_zc.allocate(16 * 2048 * 2));
        CHECK_CUDA(y_ord.allocate(16 * 2048 * 2));
        CHECK_CUDA(ops_rmsnorm(x.data(), w.data(), y_zc.data(), 16, 2048, 1e-6f, true, DTYPE_BF16, DTYPE_BF16));
        CHECK_CUDA(ops_rmsnorm(x.data(), w.data(), y_ord.data(), 16, 2048, 1e-6f, false, DTYPE_BF16, DTYPE_BF16));
        CHECK_CUDA(cudaDeviceSynchronize());
        assert_parity("rmsnorm_zc", dev_to_f32(y_zc.data(), 16 * 2048, DTYPE_BF16), view_to_f32(g.tensor("rmsnorm_y_zc")), 0.99999, 5e-3);
        assert_parity("rmsnorm_ord", dev_to_f32(y_ord.data(), 16 * 2048, DTYPE_BF16), view_to_f32(g.tensor("rmsnorm_y_ord")), 0.99999, 5e-3);
    }
    {
        auto x = upload_view(g.tensor("gnorm_x"));
        auto qkvz = upload_view(g.tensor("gnorm_qkvz"));
        auto w = upload_view(g.tensor("gnorm_w"));
        DeviceBuffer y; CHECK_CUDA(y.allocate(4 * 32 * 128 * 2));
        const auto* z_ptr = qkvz.as<uint16_t>() + 8192;
        CHECK_CUDA(ops_gated_rmsnorm(x.as<float>(), z_ptr, w.data(), y.data(), 4, 32, 128, 12288, 1e-6f, DTYPE_BF16));
        CHECK_CUDA(cudaDeviceSynchronize());
        assert_parity("gated_rmsnorm_strided", dev_to_f32(y.data(), 4 * 32 * 128, DTYPE_BF16), view_to_f32(g.tensor("gnorm_y")), 0.99999, 5e-3);
    }

    // RoPE split-half & interleaved
    {
        auto x_sh = upload_view(g.tensor("rope_x"));
        auto x_il = upload_view(g.tensor("rope_x"));
        CHECK_CUDA(ops_apply_rope_bthd(x_sh.data(), nullptr, 5, 2, 8, 16, 256, 64, 10000000.0f, false, DTYPE_BF16));
        CHECK_CUDA(ops_apply_rope_bthd(x_il.data(), nullptr, 5, 2, 8, 16, 256, 64, 10000000.0f, true, DTYPE_BF16));
        CHECK_CUDA(cudaDeviceSynchronize());
        assert_parity("rope_split_half", dev_to_f32(x_sh.data(), 2 * 8 * 16 * 256, DTYPE_BF16), view_to_f32(g.tensor("rope_y_sh")), 0.99999, 5e-3);
        assert_parity("rope_interleaved", dev_to_f32(x_il.data(), 2 * 8 * 16 * 256, DTYPE_BF16), view_to_f32(g.tensor("rope_y_il")), 0.99999, 5e-3);
    }

    // MoE Router Top-8
    {
        auto logits = upload_view(g.tensor("router_logits"));
        DeviceBuffer tw, tids;
        CHECK_CUDA(tw.allocate(16 * 8 * 2));
        CHECK_CUDA(tids.allocate(16 * 8 * sizeof(int64_t)));
        CHECK_CUDA(ops_moe_router_topk(logits.data(), tw.data(), tids.as<int64_t>(), 16, 256, 8, DTYPE_BF16));
        CHECK_CUDA(cudaDeviceSynchronize());
        assert_parity("router_topk_w", dev_to_f32(tw.data(), 16 * 8, DTYPE_BF16), view_to_f32(g.tensor("router_w")), 0.99999, 5e-3);
        std::vector<int64_t> got_ids(16 * 8);
        CHECK_CUDA(cudaMemcpy(got_ids.data(), tids.data(), 16 * 8 * sizeof(int64_t), cudaMemcpyDeviceToHost));
        auto ref_v = g.tensor("router_ids");
        CHECK_TRUE(ref_v.dtype == "I64" && ref_v.nbytes == 16u * 8u * sizeof(int64_t), "router_ids layout mismatch");
        std::vector<int64_t> ref_ids(16 * 8);
        std::memcpy(ref_ids.data(), ref_v.data, ref_v.nbytes);
        std::vector<float> logits_f32 = view_to_f32(g.tensor("router_logits"));
        int exact_mismatches = 0;
        int tie_diffs = 0;
        for (int m = 0; m < 16; ++m) {
            for (int k = 0; k < 8; ++k) {
                int64_t gi = got_ids[m * 8 + k];
                int64_t ri = ref_ids[m * 8 + k];
                if (gi != ri) {
                    if (logits_f32[m * 256 + gi] == logits_f32[m * 256 + ri]) {
                        ++tie_diffs;
                    } else {
                        ++exact_mismatches;
                    }
                }
            }
        }
        std::cout << "  router_topk_ids: true_mismatches=" << exact_mismatches
                  << "/128 (exact_bf16_ties=" << tie_diffs << ")\n";
        CHECK_TRUE(exact_mismatches == 0, "router topk expert IDs mismatch on non-tie");
    }

    // Audio Tower helpers
    {
        auto cb_tbl = upload_view(g.tensor("tw_cb_tbl"));
        auto emb_tbl = upload_view(g.tensor("tw_emb_tbl"));
        auto frames = upload_view(g.tensor("tw_frames"));
        auto text_emb = upload_view(g.tensor("tw_text_emb"));
        auto hidden = upload_view(g.tensor("tw_hidden"));
        auto enorm_w = upload_view(g.tensor("tw_enorm_w"));
        auto hnorm_w = upload_view(g.tensor("tw_hnorm_w"));

        DeviceBuffer bb_y, unseen_y, eh_y, codes_c0, main_tok;
        CHECK_CUDA(bb_y.allocate(4 * 2048 * 2));
        CHECK_CUDA(unseen_y.allocate(4 * 2048 * 2));
        CHECK_CUDA(eh_y.allocate(4 * 4096 * 2));
        CHECK_CUDA(ops_tower_embed_backbone(frames.as<int64_t>(), text_emb.data(), cb_tbl.data(), bb_y.data(),
            4, 2048, 11, 4096, 1, 248099, 252194, DTYPE_BF16));
        CHECK_CUDA(ops_tower_unseen_embed(frames.as<int64_t>(), cb_tbl.data(), unseen_y.data(),
            4, 2048, 11, 10, 4096, 1, 248099, 252194, DTYPE_BF16));

        std::vector<int64_t> h_c0 = {17, 0, 4095, 0};
        std::vector<int64_t> h_mt = {248099 + 17, 248046, 248099 + 4095, 198};
        copy_h2d(codes_c0, h_c0.data(), h_c0.size() * sizeof(int64_t));
        copy_h2d(main_tok, h_mt.data(), h_mt.size() * sizeof(int64_t));
        CHECK_CUDA(ops_tower_prep_eh(codes_c0.as<int64_t>(), main_tok.as<int64_t>(), emb_tbl.data(), unseen_y.data(),
            hidden.data(), enorm_w.data(), hnorm_w.data(), eh_y.data(),
            4, 4096, 2048, 248099, 252194, 1e-6f, DTYPE_BF16));
        CHECK_CUDA(cudaDeviceSynchronize());

        assert_parity("tower_embed_backbone", dev_to_f32(bb_y.data(), 4 * 2048, DTYPE_BF16), view_to_f32(g.tensor("tw_emb_bb_y")), 0.99999, 5e-3);
        assert_parity("tower_unseen_embed", dev_to_f32(unseen_y.data(), 4 * 2048, DTYPE_BF16), view_to_f32(g.tensor("tw_unseen_y")), 0.99999, 5e-3);
        assert_parity("tower_prep_eh", dev_to_f32(eh_y.data(), 4 * 4096, DTYPE_BF16), view_to_f32(g.tensor("tw_eh_y")), 0.99999, 5e-3);
    }

    // Top-K / Top-P GPU Sampler
    {
        const int V = 4099;
        std::vector<float> h_logits(V, -10.0f);
        h_logits[1234] = 10.0f;
        h_logits[77] = 8.0f;
        h_logits[4098] = 6.0f;
        DeviceBuffer d_logits, d_out, d_step;
        copy_h2d(d_logits, h_logits.data(), V * sizeof(float));
        CHECK_CUDA(d_out.allocate(sizeof(int64_t)));
        int32_t step0 = 5;
        copy_h2d(d_step, &step0, sizeof(int32_t));

        CHECK_CUDA(ops_sample_top_k_top_p(d_logits.data(), d_out.as<int64_t>(), d_step.as<int32_t>(), nullptr, 42, 101, 1, V, 0.0f, 30, 0.95f, DTYPE_FP32));
        int64_t got_g = -1;
        CHECK_CUDA(cudaMemcpy(&got_g, d_out.data(), sizeof(int64_t), cudaMemcpyDeviceToHost));
        CHECK_TRUE(got_g == 1234, "greedy sampler failed");

        for (int s = 0; s < 32; ++s) {
            copy_h2d(d_step, &s, sizeof(int32_t));
            CHECK_CUDA(ops_sample_top_k_top_p(d_logits.data(), d_out.as<int64_t>(), d_step.as<int32_t>(), nullptr, 42, 101, 1, V, 1.0f, 3, 1.0f, DTYPE_FP32));
            int64_t tok = -1;
            CHECK_CUDA(cudaMemcpy(&tok, d_out.data(), sizeof(int64_t), cudaMemcpyDeviceToHost));
            CHECK_TRUE(tok == 1234 || tok == 77 || tok == 4098, "top-k=3 escaped support");
        }
        std::cout << "  gpu_sampler: greedy=1234 & top_k=3 support (32/32) PASS\n";
    }
}

void run_real_layer_tests(const SafetensorsFile& g, const std::string& tag, const fs::path& ckpt_dir) {
    std::cout << "\n[Real L0+L3] " << tag << " (" << ckpt_dir.filename().string() << ")\n";
    Fitq2Checkpoint ckpt;
    ckpt.open(ckpt_dir);
    Drama3Config cfg = Drama3Config::load_from_file(ckpt_dir / "config.json");
    DeviceBuffer scratch;

    auto x_pre = upload_view(g.tensor("real_x_prefill")); // [1, 16, 2048] bf16
    auto x_dec = upload_view(g.tensor("real_x_decode"));  // [1, 1, 2048] bf16
    const int H = cfg.text.hidden_size;

    // -----------------------------------------------------------------
    // Layer 0: Gated DeltaNet + 256-expert MoE + Shared Expert
    // -----------------------------------------------------------------
    {
        std::string lp = "model.language_model.layers.0";
        auto in_ln = upload_view(ckpt.part_view(lp + ".input_layernorm.weight", "data"));
        auto post_ln = upload_view(ckpt.part_view(lp + ".post_attention_layernorm.weight", "data"));
        auto w_a = upload_view(ckpt.part_view(lp + ".linear_attn.in_proj_a.weight", "data"));
        auto w_b = upload_view(ckpt.part_view(lp + ".linear_attn.in_proj_b.weight", "data"));
        auto w_conv = upload_view(ckpt.part_view(lp + ".linear_attn.conv1d.weight", "data"));
        auto A_log = upload_view_as_f32(ckpt.part_view(lp + ".linear_attn.A_log", "data"));
        auto dt_bias = upload_view_as_f32(ckpt.part_view(lp + ".linear_attn.dt_bias", "data"));
        auto gnorm_w = upload_view(ckpt.part_view(lp + ".linear_attn.norm.weight", "data"));

        auto in_qkv = load_test_linear(ckpt, lp + ".linear_attn.in_proj_qkv.weight");
        auto in_z = load_test_linear(ckpt, lp + ".linear_attn.in_proj_z.weight");
        auto out_proj = load_test_linear(ckpt, lp + ".linear_attn.out_proj.weight");
        TestMoE moe;
        moe.load(ckpt, 0);

        DeviceBuffer conv_state, ssm_state;
        CHECK_CUDA(conv_state.allocate(8192 * 3 * 2));
        CHECK_CUDA(cudaMemset(conv_state.data(), 0, conv_state.size()));
        CHECK_CUDA(ssm_state.allocate(32 * 128 * 128 * sizeof(float)));
        CHECK_CUDA(cudaMemset(ssm_state.data(), 0, ssm_state.size()));

        auto run_l0 = [&](const DeviceBuffer& x_in, int T, DeviceBuffer& y_out) {
            DeviceBuffer h, qkv, z, a_buf, b_buf, g_buf, beta_buf, qkv_act, dn_y, y_norm, attn_out, x_mid, x_mid_norm, moe_out;
            CHECK_CUDA(h.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(qkv.allocate(static_cast<size_t>(T) * 8192 * 2));
            CHECK_CUDA(z.allocate(static_cast<size_t>(T) * 4096 * 2));
            CHECK_CUDA(a_buf.allocate(static_cast<size_t>(T) * 32 * 2));
            CHECK_CUDA(b_buf.allocate(static_cast<size_t>(T) * 32 * 2));
            CHECK_CUDA(g_buf.allocate(static_cast<size_t>(T) * 32 * sizeof(float)));
            CHECK_CUDA(beta_buf.allocate(static_cast<size_t>(T) * 32 * sizeof(float)));
            CHECK_CUDA(qkv_act.allocate(static_cast<size_t>(T) * 8192 * 2));
            CHECK_CUDA(dn_y.allocate(static_cast<size_t>(T) * 4096 * sizeof(float)));
            CHECK_CUDA(y_norm.allocate(static_cast<size_t>(T) * 4096 * 2));
            CHECK_CUDA(attn_out.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(x_mid.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(x_mid_norm.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(moe_out.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(y_out.allocate(static_cast<size_t>(T) * H * 2));

            CHECK_CUDA(ops_rmsnorm(x_in.data(), in_ln.data(), h.data(), T, H, 1e-6f, true, DTYPE_BF16, DTYPE_BF16));
            in_qkv.forward(h.data(), qkv.data(), T, DTYPE_BF16, scratch);
            in_z.forward(h.data(), z.data(), T, DTYPE_BF16, scratch);
            CHECK_CUDA(ops_dense_linear(h.data(), w_a.data(), nullptr, a_buf.data(), T, 32, H, DTYPE_BF16, DTYPE_BF16));
            CHECK_CUDA(ops_dense_linear(h.data(), w_b.data(), nullptr, b_buf.data(), T, 32, H, DTYPE_BF16, DTYPE_BF16));
            CHECK_CUDA(ops_deltanet_gates(a_buf.data(), b_buf.data(), A_log.as<float>(), dt_bias.as<float>(), g_buf.as<float>(), beta_buf.as<float>(), T, 32, DTYPE_BF16));
            if (T == 1) {
                CHECK_CUDA(ops_causal_conv1d_step_silu(qkv.data(), 8192, w_conv.data(), conv_state.data(), qkv_act.data(), 1, 8192, DTYPE_BF16));
            } else {
                CHECK_CUDA(ops_causal_conv1d_prefill_silu(qkv.data(), 8192, w_conv.data(), conv_state.data(), qkv_act.data(), 1, T, 8192, DTYPE_BF16));
            }
            CHECK_CUDA(ops_deltanet_recurrent(qkv_act.data(), g_buf.as<float>(), beta_buf.as<float>(), ssm_state.as<float>(), dn_y.as<float>(), 1, T, 16, 32, 128, 128, DTYPE_BF16));
            CHECK_CUDA(ops_gated_rmsnorm(dn_y.as<float>(), z.data(), gnorm_w.data(), y_norm.data(), T, 32, 128, 0, 1e-6f, DTYPE_BF16));
            out_proj.forward(y_norm.data(), attn_out.data(), T, DTYPE_BF16, scratch);
            CHECK_CUDA(ops_residual_add(x_in.data(), attn_out.data(), x_mid.data(), static_cast<size_t>(T) * H, DTYPE_BF16));

            CHECK_CUDA(ops_rmsnorm(x_mid.data(), post_ln.data(), x_mid_norm.data(), T, H, 1e-6f, true, DTYPE_BF16, DTYPE_BF16));
            moe.forward(x_mid_norm.data(), moe_out.data(), T, DTYPE_BF16, scratch);
            CHECK_CUDA(ops_residual_add(x_mid.data(), moe_out.data(), y_out.data(), static_cast<size_t>(T) * H, DTYPE_BF16));
        };

        DeviceBuffer y_pre, y_dec;
        run_l0(x_pre, 16, y_pre);
        run_l0(x_dec, 1, y_dec);
        CHECK_CUDA(cudaDeviceSynchronize());

        assert_parity(tag + "_L0_prefill_T16", dev_to_f32(y_pre.data(), 16 * H, DTYPE_BF16), view_to_f32(g.tensor(tag + "_l0_pre_y")), 0.9999, 3.0e-2);
        assert_parity(tag + "_L0_decode_T1", dev_to_f32(y_dec.data(), H, DTYPE_BF16), view_to_f32(g.tensor(tag + "_l0_dec_y")), 0.9999, 3.0e-2);
        assert_parity(tag + "_L0_conv_state", dev_to_f32(conv_state.data(), 8192 * 3, DTYPE_BF16), view_to_f32(g.tensor(tag + "_l0_conv_state")), 0.9999, 1.5e-2);
        assert_parity(tag + "_L0_ssm_state", dev_to_f32(ssm_state.data(), 32 * 128 * 128, DTYPE_FP32), view_to_f32(g.tensor(tag + "_l0_ssm_state")), 0.9999, 1.5e-2);
    }

    // -----------------------------------------------------------------
    // Layer 3: Full GQA Attention + 256-expert MoE + Shared Expert
    // -----------------------------------------------------------------
    {
        std::string lp = "model.language_model.layers.3";
        auto in_ln = upload_view(ckpt.part_view(lp + ".input_layernorm.weight", "data"));
        auto post_ln = upload_view(ckpt.part_view(lp + ".post_attention_layernorm.weight", "data"));
        auto q_norm_w = upload_view(ckpt.part_view(lp + ".self_attn.q_norm.weight", "data"));
        auto k_norm_w = upload_view(ckpt.part_view(lp + ".self_attn.k_norm.weight", "data"));

        auto q_proj = load_test_linear(ckpt, lp + ".self_attn.q_proj.weight");
        auto k_proj = load_test_linear(ckpt, lp + ".self_attn.k_proj.weight");
        auto v_proj = load_test_linear(ckpt, lp + ".self_attn.v_proj.weight");
        auto o_proj = load_test_linear(ckpt, lp + ".self_attn.o_proj.weight");
        TestMoE moe;
        moe.load(ckpt, 3);

        const int cap = 64;
        DeviceBuffer k_cache, v_cache, pos_gpu;
        CHECK_CUDA(k_cache.allocate(2 * cap * 256 * 2));
        CHECK_CUDA(v_cache.allocate(2 * cap * 256 * 2));
        CHECK_CUDA(cudaMemset(k_cache.data(), 0, k_cache.size()));
        CHECK_CUDA(cudaMemset(v_cache.data(), 0, v_cache.size()));
        CHECK_CUDA(pos_gpu.allocate(sizeof(int64_t)));

        auto run_l3 = [&](const DeviceBuffer& x_in, int T, int64_t start_pos, DeviceBuffer& y_out) {
            DeviceBuffer h, q_raw, k_raw, v_raw, q_prepped, attn_raw, attn_gated, attn_out, x_mid, x_mid_norm, moe_out;
            CHECK_CUDA(h.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(q_raw.allocate(static_cast<size_t>(T) * 8192 * 2));
            CHECK_CUDA(k_raw.allocate(static_cast<size_t>(T) * 512 * 2));
            CHECK_CUDA(v_raw.allocate(static_cast<size_t>(T) * 512 * 2));
            CHECK_CUDA(q_prepped.allocate(static_cast<size_t>(T) * 4096 * 2));
            CHECK_CUDA(attn_raw.allocate(static_cast<size_t>(T) * 4096 * 2));
            CHECK_CUDA(attn_gated.allocate(static_cast<size_t>(T) * 4096 * 2));
            CHECK_CUDA(attn_out.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(x_mid.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(x_mid_norm.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(moe_out.allocate(static_cast<size_t>(T) * H * 2));
            CHECK_CUDA(y_out.allocate(static_cast<size_t>(T) * H * 2));

            CHECK_CUDA(ops_rmsnorm(x_in.data(), in_ln.data(), h.data(), T, H, 1e-6f, true, DTYPE_BF16, DTYPE_BF16));
            q_proj.forward(h.data(), q_raw.data(), T, DTYPE_BF16, scratch);
            k_proj.forward(h.data(), k_raw.data(), T, DTYPE_BF16, scratch);
            v_proj.forward(h.data(), v_raw.data(), T, DTYPE_BF16, scratch);

            const int64_t* pos_p = nullptr;
            if (T == 1) {
                copy_h2d(pos_gpu, &start_pos, sizeof(int64_t));
                pos_p = pos_gpu.as<int64_t>();
            }
            CHECK_CUDA(ops_qkv_prep_rope_scatter(
                q_raw.data(), 8192, k_raw.data(), 512, v_raw.data(), 512,
                q_norm_w.data(), k_norm_w.data(),
                q_prepped.data(), k_cache.data(), v_cache.data(),
                pos_p, start_pos, 1, T, 16, 2, cap, 256, 64, 10000000.0f, 1e-6f,
                true, false, DTYPE_BF16));

            if (T == 1) {
                CHECK_CUDA(ops_gqa_decode_attn(q_prepped.data(), k_cache.data(), v_cache.data(), pos_p, attn_raw.data(), 1, 16, 2, cap, 256, DTYPE_BF16));
            } else {
                CHECK_CUDA(ops_gqa_prefill_attn(q_prepped.data(), nullptr, nullptr, k_cache.data(), v_cache.data(), attn_raw.data(), 1, T, static_cast<int>(start_pos), 16, 2, cap, 256, DTYPE_BF16));
            }
            CHECK_CUDA(ops_attn_output_gate(attn_raw.data(), q_raw.data(), attn_gated.data(), T, 16, 256, 8192, true, DTYPE_BF16));
            o_proj.forward(attn_gated.data(), attn_out.data(), T, DTYPE_BF16, scratch);
            CHECK_CUDA(ops_residual_add(x_in.data(), attn_out.data(), x_mid.data(), static_cast<size_t>(T) * H, DTYPE_BF16));

            CHECK_CUDA(ops_rmsnorm(x_mid.data(), post_ln.data(), x_mid_norm.data(), T, H, 1e-6f, true, DTYPE_BF16, DTYPE_BF16));
            moe.forward(x_mid_norm.data(), moe_out.data(), T, DTYPE_BF16, scratch);
            CHECK_CUDA(ops_residual_add(x_mid.data(), moe_out.data(), y_out.data(), static_cast<size_t>(T) * H, DTYPE_BF16));
        };

        DeviceBuffer y_pre, y_dec;
        run_l3(x_pre, 16, 0, y_pre);
        run_l3(x_dec, 1, 16, y_dec);
        CHECK_CUDA(cudaDeviceSynchronize());

        assert_parity(tag + "_L3_prefill_T16", dev_to_f32(y_pre.data(), 16 * H, DTYPE_BF16), view_to_f32(g.tensor(tag + "_l3_pre_y")), 0.9999, 3.0e-2);
        assert_parity(tag + "_L3_decode_T1", dev_to_f32(y_dec.data(), H, DTYPE_BF16), view_to_f32(g.tensor(tag + "_l3_dec_y")), 0.9999, 3.0e-2);

        std::vector<float> k_full = dev_to_f32(k_cache.data(), 2 * cap * 256, DTYPE_BF16);
        std::vector<float> v_full = dev_to_f32(v_cache.data(), 2 * cap * 256, DTYPE_BF16);
        std::vector<float> k_sl(2 * 17 * 256), v_sl(2 * 17 * 256);
        for (int h = 0; h < 2; ++h) {
            std::memcpy(k_sl.data() + h * 17 * 256, k_full.data() + h * cap * 256, 17 * 256 * sizeof(float));
            std::memcpy(v_sl.data() + h * 17 * 256, v_full.data() + h * cap * 256, 17 * 256 * sizeof(float));
        }
        assert_parity(tag + "_L3_k_cache_0..16", k_sl, view_to_f32(g.tensor(tag + "_l3_k_cache")), 0.9999, 1.5e-2);
        assert_parity(tag + "_L3_v_cache_0..16", v_sl, view_to_f32(g.tensor(tag + "_l3_v_cache")), 0.9999, 1.5e-2);
    }
}

void run_fused_rmsnorm_rot_a8_parity_tests() {
    std::cout << "\n[P7] 1-Pass Fused RMSNorm + Rot128 + A8 Bit-Exact Parity Tests (NWARPS=4 & NWARPS=8)\n";
    struct Case { int M; int D; int dtype; int add_one; const char* tag; };
    const Case cases[] = {
        {1,  2048, DTYPE_BF16, 1, "bf16_M1_D2048_zc"},
        {64, 2048, DTYPE_BF16, 1, "bf16_M64_D2048_zc"},
        {1,  2048, DTYPE_FP16, 1, "fp16_M1_D2048_zc"},
        {64, 2048, DTYPE_FP16, 0, "fp16_M64_D2048_ord"},
        {4,   128, DTYPE_BF16, 1, "bf16_M4_D128_nw4"},
        {4,   256, DTYPE_FP16, 1, "fp16_M4_D256_nw4"},
        {4,   512, DTYPE_BF16, 1, "bf16_M4_D512_zc"},
        {4,  3072, DTYPE_BF16, 1, "bf16_M4_D3072_nw8"},
        {4,  3072, DTYPE_FP16, 1, "fp16_M4_D3072_nw8"},
    };
    auto f32_to_dt = [](float v, int dtype) -> uint16_t {
        if (dtype == DTYPE_BF16) {
            __nv_bfloat16 b = __float2bfloat16(v);
            uint16_t u = 0; std::memcpy(&u, &b, 2); return u;
        }
        __half h = __float2half(std::clamp(v, -65504.0f, 65504.0f));
        uint16_t u = 0; std::memcpy(&u, &h, 2); return u;
    };

    for (const auto& c : cases) {
        const size_t n_el = static_cast<size_t>(c.M) * static_cast<size_t>(c.D);
        const size_t n_blk = static_cast<size_t>(c.M) * static_cast<size_t>(c.D / 128);
        std::vector<uint16_t> h_x(n_el), h_w(static_cast<size_t>(c.D));
        std::vector<int8_t> h_s(static_cast<size_t>(c.D));
        uint64_t rng = 0x123456789abcdef0ull ^ static_cast<uint64_t>(c.D * 31 + c.M * 7 + c.dtype);
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t r = rng * 0x2545F4914F6CDD1Dull;
            return (static_cast<float>(r & 0xFFFFu) / 32768.0f - 1.0f) * 2.5f;
        };
        for (size_t i = 0; i < n_el; ++i) h_x[i] = f32_to_dt(next_f(), c.dtype);
        for (int i = 0; i < c.D; ++i) {
            h_w[static_cast<size_t>(i)] = f32_to_dt(next_f() * 0.25f, c.dtype);
            h_s[static_cast<size_t>(i)] = (next_f() >= 0.0f) ? int8_t{1} : int8_t{-1};
        }

        DeviceBuffer d_x, d_x_inplace, d_w, d_s;
        copy_h2d(d_x, h_x.data(), n_el * 2);
        copy_h2d(d_x_inplace, h_x.data(), n_el * 2);
        copy_h2d(d_w, h_w.data(), static_cast<size_t>(c.D) * 2);
        copy_h2d(d_s, h_s.data(), static_cast<size_t>(c.D));

        // 1. Unfused reference: ops_rmsnorm -> fitq2_rot_a8_block128
        DeviceBuffer d_y_ref, d_aq_ref, d_sc_ref, d_su_ref;
        CHECK_CUDA(d_y_ref.allocate(n_el * 2));
        CHECK_CUDA(d_aq_ref.allocate(n_el));
        CHECK_CUDA(d_sc_ref.allocate(n_blk * sizeof(float)));
        CHECK_CUDA(d_su_ref.allocate(n_blk * sizeof(int32_t)));
        CHECK_CUDA(ops_rmsnorm(d_x.data(), d_w.data(), d_y_ref.data(), c.M, c.D, 1e-6f, c.add_one != 0, c.dtype, c.dtype));
        CHECK_CUDA(fitq2_rot_a8_block128(
            d_y_ref.data(), d_s.as<int8_t>(), nullptr,
            d_aq_ref.as<int8_t>(), d_sc_ref.as<float>(), d_su_ref.as<int32_t>(),
            c.M, c.D, c.dtype, 0));

        // 2. Fused with y_opt != nullptr
        DeviceBuffer d_y_got, d_aq_got, d_sc_got, d_su_got;
        CHECK_CUDA(d_y_got.allocate(n_el * 2));
        CHECK_CUDA(d_aq_got.allocate(n_el));
        CHECK_CUDA(d_sc_got.allocate(n_blk * sizeof(float)));
        CHECK_CUDA(d_su_got.allocate(n_blk * sizeof(int32_t)));
        CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
            d_x.data(), d_w.data(), d_s.as<int8_t>(), d_y_got.data(),
            d_aq_got.as<int8_t>(), d_sc_got.as<float>(), d_su_got.as<int32_t>(),
            c.M, c.D, 1e-6f, c.add_one, c.dtype));

        // 3. Fused with y_opt == nullptr (FullAttn write-skip path)
        DeviceBuffer d_aq_null, d_sc_null, d_su_null;
        CHECK_CUDA(d_aq_null.allocate(n_el));
        CHECK_CUDA(d_sc_null.allocate(n_blk * sizeof(float)));
        CHECK_CUDA(d_su_null.allocate(n_blk * sizeof(int32_t)));
        CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
            d_x.data(), d_w.data(), d_s.as<int8_t>(), nullptr,
            d_aq_null.as<int8_t>(), d_sc_null.as<float>(), d_su_null.as<int32_t>(),
            c.M, c.D, 1e-6f, c.add_one, c.dtype));

        // 4. Fused in-place (y_opt == x)
        DeviceBuffer d_aq_ip, d_sc_ip, d_su_ip;
        CHECK_CUDA(d_aq_ip.allocate(n_el));
        CHECK_CUDA(d_sc_ip.allocate(n_blk * sizeof(float)));
        CHECK_CUDA(d_su_ip.allocate(n_blk * sizeof(int32_t)));
        CHECK_CUDA(fitq2_rmsnorm_rot_a8_block128(
            d_x_inplace.data(), d_w.data(), d_s.as<int8_t>(), d_x_inplace.data(),
            d_aq_ip.as<int8_t>(), d_sc_ip.as<float>(), d_su_ip.as<int32_t>(),
            c.M, c.D, 1e-6f, c.add_one, c.dtype));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> y_ref(n_el), y_got(n_el), y_ip(n_el);
        std::vector<int8_t> aq_ref(n_el), aq_got(n_el), aq_null(n_el), aq_ip(n_el);
        std::vector<float> sc_ref(n_blk), sc_got(n_blk), sc_null(n_blk), sc_ip(n_blk);
        std::vector<int32_t> su_ref(n_blk), su_got(n_blk), su_null(n_blk), su_ip(n_blk);

        CHECK_CUDA(cudaMemcpy(y_ref.data(), d_y_ref.data(), n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(y_got.data(), d_y_got.data(), n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(y_ip.data(), d_x_inplace.data(), n_el * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(aq_ref.data(), d_aq_ref.data(), n_el, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(aq_got.data(), d_aq_got.data(), n_el, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(aq_null.data(), d_aq_null.data(), n_el, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(aq_ip.data(), d_aq_ip.data(), n_el, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc_ref.data(), d_sc_ref.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc_got.data(), d_sc_got.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc_null.data(), d_sc_null.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc_ip.data(), d_sc_ip.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(su_ref.data(), d_su_ref.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(su_got.data(), d_su_got.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(su_null.data(), d_su_null.data(), n_blk * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(su_ip.data(), d_su_ip.data(), n_blk * 4, cudaMemcpyDeviceToHost));

        // Null-y and in-place MUST be 100% bit-identical to y_opt != nullptr!
        CHECK_TRUE(aq_got == aq_null && sc_got == sc_null && su_got == su_null,
                   std::string(c.tag) + ": y_opt=nullptr diverged from y_opt!=nullptr!");
        CHECK_TRUE(y_got == y_ip && aq_got == aq_ip && sc_got == sc_ip && su_got == su_ip,
                   std::string(c.tag) + ": in-place y_opt==x diverged!");

        size_t y_bit_diffs = 0;
        size_t aq_diffs = 0;
        size_t sc_bit_diffs = 0;
        size_t su_diffs = 0;
        for (size_t i = 0; i < n_el; ++i) {
            if (y_ref[i] != y_got[i]) ++y_bit_diffs;
            if (aq_ref[i] != aq_got[i]) ++aq_diffs;
        }
        for (size_t i = 0; i < n_blk; ++i) {
            uint32_t b_ref = 0, b_got = 0;
            std::memcpy(&b_ref, &sc_ref[i], sizeof(uint32_t));
            std::memcpy(&b_got, &sc_got[i], sizeof(uint32_t));
            if (b_ref != b_got) ++sc_bit_diffs;
            if (su_ref[i] != su_got[i]) ++su_diffs;
        }
        std::cout << "  fused_" << c.tag << ": y_bit_diffs=" << y_bit_diffs << "/" << n_el
                  << " | aq_diffs=" << aq_diffs << "/" << n_el
                  << " | sc_bit_diffs=" << sc_bit_diffs << "/" << n_blk
                  << " | su_diffs=" << su_diffs << "/" << n_blk << "\n";
        // Strict 100% bit-exact parity across ALL FOUR outputs (y_opt, a_q, a_scale, a_sum)!
        CHECK_TRUE(y_bit_diffs == 0, std::string(c.tag) + ": y_opt was not bit-exact vs ops_rmsnorm");
        CHECK_TRUE(aq_diffs == 0, std::string(c.tag) + ": a_q was not bit-exact vs unfused ops_rmsnorm+rot_a8");
        CHECK_TRUE(sc_bit_diffs == 0, std::string(c.tag) + ": a_scale was not bit-exact vs unfused ops_rmsnorm+rot_a8");
        CHECK_TRUE(su_diffs == 0, std::string(c.tag) + ": a_sum was not bit-exact vs unfused ops_rmsnorm+rot_a8");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int req_dev = -1;
        fs::path golden_path;
        fs::path model_primary;
        fs::path model_213;

        if (const char* gd = std::getenv("SAY_A_TEST_GOLDEN_DIR")) {
            if (*gd) golden_path = fs::path(gd) / "fitq2_m1_ops_golden.safetensors";
        }
        if (const char* m1 = std::getenv("SAY_A_TEST_MODEL")) {
            if (*m1) model_primary = fs::path(m1);
        }
        if (const char* m2 = std::getenv("SAY_A_TEST_MODEL_213")) {
            if (*m2) model_213 = fs::path(m2);
        }
        if (const char* dv = std::getenv("SAY_A_TEST_DEVICE")) {
            if (*dv) req_dev = std::stoi(dv);
        }

        for (int i = 1; i + 1 < argc; ++i) {
            std::string a = argv[i];
            if (a == "--device") req_dev = std::stoi(argv[++i]);
            else if (a == "--golden") golden_path = argv[++i];
            else if (a == "--model") model_primary = argv[++i];
            else if (a == "--model-213") model_213 = argv[++i];
        }

        if (golden_path.empty() || !fs::exists(normalize_win32_long_path(golden_path))) {
            std::cout << "Skipping M1-B ops parity (pass --golden <safetensors> or set SAY_A_TEST_GOLDEN_DIR)\n";
            return 0;
        }

        int dev = pick_test_gpu(req_dev);
        CudaDeviceGuard guard(dev);

        SafetensorsFile golden;
        golden.open(golden_path);

        run_fused_rmsnorm_rot_a8_parity_tests();
        run_primitive_tests(golden);
        if (!model_primary.empty() && fs::exists(normalize_win32_long_path(model_primary))) {
            run_real_layer_tests(golden, "c273", model_primary);
        }
        if (!model_213.empty() && fs::exists(normalize_win32_long_path(model_213))) {
            run_real_layer_tests(golden, "c213", model_213);
        }

        std::cout << "\nM1B_CUDA_OPS_AND_REAL_LAYER0_3_PARITY_PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
