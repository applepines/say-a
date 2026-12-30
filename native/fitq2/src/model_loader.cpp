// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/gpu_compat.h"
#include "say_a/model.h"
#include "say_a/ops.h"
#include "say_a/prompt.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace say_a::fitq2 {
namespace {

#define MODEL_CHECK_CUDA(expr)                                                            \
    do {                                                                                  \
        cudaError_t _e = (expr);                                                          \
        if (_e != cudaSuccess) {                                                          \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e) \
                                     + " at " #expr);                                     \
        }                                                                                 \
    } while (0)

size_t view_numel(const TensorView& v) {
    size_t n = 1;
    for (int64_t d : v.shape) n *= static_cast<size_t>(d);
    return n;
}

float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_bits(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

float f16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

uint16_t f32_to_f16_bits(float f) {
    // P1-07: Clamp finite values to FP16 max range while preserving NaN for error detection
    if (!std::isnan(f)) {
        f = std::clamp(f, -65504.0f, 65504.0f);
    }
    __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template <typename T>
inline T read_unaligned(const uint8_t* ptr) noexcept {
    T val{};
    std::memcpy(&val, ptr, sizeof(T));
    return val;
}

void copy_h2d(DeviceBuffer& dst, const void* src, size_t nbytes, cudaStream_t stream = nullptr) {
    if (dst.size() < nbytes) MODEL_CHECK_CUDA(dst.allocate(nbytes));
    if (nbytes > 0) {
        if (stream) {
            MODEL_CHECK_CUDA(cudaMemcpyAsync(dst.data(), src, nbytes, cudaMemcpyHostToDevice, stream));
        } else {
            MODEL_CHECK_CUDA(cudaMemcpy(dst.data(), src, nbytes, cudaMemcpyHostToDevice));
        }
    }
}

std::vector<float> tensor_view_to_f32(const TensorView& v) {
    size_t n = view_numel(v);
    std::vector<float> out(n);
    if (v.dtype == "F32") {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) {
            out[i] = bf16_bits_to_f32(read_unaligned<uint16_t>(v.data + i * 2));
        }
    } else if (v.dtype == "F16") {
        for (size_t i = 0; i < n; ++i) {
            out[i] = f16_bits_to_f32(read_unaligned<uint16_t>(v.data + i * 2));
        }
    } else {
        throw std::runtime_error("Unsupported exact tensor dtype for conversion: " + v.dtype);
    }
    return out;
}

void extract_exact_as_dtype_bytes(const TensorView& v, int target_dtype, std::vector<uint8_t>& out) {
    if ((target_dtype == DTYPE_FP32 && v.dtype == "F32") ||
        (target_dtype == DTYPE_BF16 && v.dtype == "BF16") ||
        (target_dtype == DTYPE_FP16 && v.dtype == "F16")) {
        out.assign(v.data, v.data + v.nbytes);
        return;
    }
    auto f32 = tensor_view_to_f32(v);
    if (target_dtype == DTYPE_BF16) {
        out.resize(f32.size() * 2);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_bf16_bits(f32[i]);
    } else if (target_dtype == DTYPE_FP16) {
        out.resize(f32.size() * 2);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_f16_bits(f32[i]);
    } else if (target_dtype == DTYPE_FP32) {
        out.resize(f32.size() * 4);
        std::memcpy(out.data(), f32.data(), out.size());
    } else {
        throw std::runtime_error("Invalid target_dtype in extract_exact_as_dtype_bytes");
    }
}

void store_linear_weight_bytes(
    Fitq2LinearOp& op,
    const void* data,
    size_t nbytes,
    bool offload,
    uint64_t* pinned_budget = nullptr
) {
    if (offload) {
        op.offloaded = true;
        if (pinned_budget && *pinned_budget >= nbytes && nbytes > 0 &&
            op.cpu_weight_pinned.allocate(nbytes) == cudaSuccess) {
            std::memcpy(op.cpu_weight_pinned.data(), data, nbytes);
            *pinned_budget -= nbytes;
            op.cpu_weight_bytes.clear();
            return;
        }
        const auto* p = static_cast<const uint8_t*>(data);
        op.cpu_weight_bytes.assign(p, p + nbytes);
    } else {
        op.offloaded = false;
        copy_h2d(op.weight_buf, data, nbytes);
    }
}

DeviceBuffer upload_exact_as_dtype(const TensorView& v, int target_dtype) {
    DeviceBuffer buf;
    if (target_dtype == DTYPE_FP32) {
        if (v.dtype == "F32") {
            copy_h2d(buf, v.data, v.nbytes);
            return buf;
        }
        auto f32 = tensor_view_to_f32(v);
        copy_h2d(buf, f32.data(), f32.size() * sizeof(float));
        return buf;
    }
    if (target_dtype == DTYPE_BF16) {
        if (v.dtype == "BF16") {
            copy_h2d(buf, v.data, v.nbytes);
            return buf;
        }
        auto f32 = tensor_view_to_f32(v);
        std::vector<uint16_t> dst(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_bf16_bits(f32[i]);
        copy_h2d(buf, dst.data(), dst.size() * 2);
        return buf;
    }
    if (target_dtype == DTYPE_FP16) {
        if (v.dtype == "F16") {
            copy_h2d(buf, v.data, v.nbytes);
            return buf;
        }
        auto f32 = tensor_view_to_f32(v);
        std::vector<uint16_t> dst(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) dst[i] = f32_to_f16_bits(f32[i]);
        copy_h2d(buf, dst.data(), dst.size() * 2);
        return buf;
    }
    throw std::runtime_error("Invalid target_dtype in upload_exact_as_dtype");
}

void convert_f32_to_dtype_bytes(const float* src, size_t n, int target_dtype, std::vector<uint8_t>& out) {
    if (target_dtype == DTYPE_BF16) {
        out.resize(n * 2);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_bits(src[i]);
    } else if (target_dtype == DTYPE_FP16) {
        out.resize(n * 2);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_bits(src[i]);
    } else {
        out.resize(n * 4);
        std::memcpy(out.data(), src, n * 4);
    }
}

// Fast Walsh-Hadamard transform on CPU in FP64 (for unrotating selected rows of lm_head on full ckpts)
void fwht_inplace_f64(double* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = x[i + j];
                double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

std::vector<float> unrotate_rows_plain8_rot_out_1(
    const Fitq2Checkpoint& ckpt,
    const std::string& name,
    const std::vector<int64_t>& row_ids
) {
    const auto& ent = ckpt.entry(name);
    if (ent.kind != "plain8" || ent.rot_out != 1 || ent.shape.size() != 2) {
        throw std::runtime_error(name + ": expected 2D plain8 with rot_out==1 for fast row slicing");
    }
    const int64_t N = ent.shape[0];
    const int64_t K = ent.shape[1];
    const int rot_in = ent.rot_in;
    if (rot_in > 1 && ((rot_in & (rot_in - 1)) != 0 || (K % rot_in) != 0)) {
        throw std::runtime_error(name + ": rot_in must be power-of-two dividing K for FWHT unrotation");
    }

    auto u8_v = ckpt.part_view(name, "u8");
    auto sr_v = ckpt.part_view(name, "s_row");
    if (u8_v.nbytes != static_cast<size_t>(N) * static_cast<size_t>(K) ||
        sr_v.nbytes != static_cast<size_t>(N) * sizeof(float)) {
        throw std::runtime_error(name + ": physical byte length mismatch in plain8 unrotation");
    }
    const uint8_t* u8_p = u8_v.data;

    std::vector<int8_t> sign_in;
    if (rot_in > 1 && !ent.sign_in.empty()) {
        ckpt.unpack_sign_vector_i8(ent.sign_in, sign_in);
        if (static_cast<int64_t>(sign_in.size()) != K) {
            throw std::runtime_error(name + ": sign_in length != K");
        }
    }

    std::vector<float> out(row_ids.size() * static_cast<size_t>(K));
    std::vector<double> row_buf(static_cast<size_t>(K));

    for (size_t ri = 0; ri < row_ids.size(); ++ri) {
        int64_t r = row_ids[ri];
        if (r < 0 || r >= N) throw std::runtime_error("lm_head row index out of range");
        double sc = static_cast<double>(read_unaligned<float>(sr_v.data + static_cast<size_t>(r) * sizeof(float)));
        const uint8_t* urow = u8_p + static_cast<size_t>(r) * K;
        for (int64_t k = 0; k < K; ++k) {
            row_buf[k] = (static_cast<double>(urow[k]) - 128.0) * sc;
        }
        if (rot_in > 1) {
            for (int64_t b = 0; b < K; b += rot_in) {
                fwht_inplace_f64(row_buf.data() + b, rot_in);
            }
            if (!sign_in.empty()) {
                for (int64_t k = 0; k < K; ++k) {
                    row_buf[k] *= static_cast<double>(sign_in[k]);
                }
            }
        }
        float* dst = out.data() + ri * static_cast<size_t>(K);
        for (int64_t k = 0; k < K; ++k) dst[k] = static_cast<float>(row_buf[k]);
    }
    return out;
}

int choose_split_k_linear(int M, int N, int K) noexcept {
    int n_blk = K >> 7;
    if (n_blk <= 1) return 1;
    int grid_n = (N + 127) >> 7;
    int grid_m = (M <= 2) ? 1 : ((M + 3) >> 2);
    int base = grid_n * grid_m;
    if (base >= 108) return 1;
    for (int cand : {8, 4, 2}) {
        if (cand <= n_blk && n_blk >= cand * 2 && base * cand <= 432) return cand;
    }
    return 1;
}

int choose_split_k_int8row(int M, int N, int K) noexcept {
    int n_blk = K >> 7;
    if (n_blk <= 1) return 1;
    int grid_n = (N + 31) >> 5;
    int grid_m = (M <= 4) ? 1 : ((M + 7) >> 3);
    int base = grid_n * grid_m;
    if (base >= 108) return 1;
    for (int cand : {4, 2}) {
        if (cand <= n_blk && n_blk >= cand * 4 && base * cand <= 256) return cand;
    }
    return 1;
}

using SignCache = std::unordered_map<std::string, std::shared_ptr<DeviceBuffer>>;

std::shared_ptr<DeviceBuffer> get_shared_sign_in(
    const Fitq2Checkpoint& ckpt,
    const std::string& sign_key,
    SignCache& cache
) {
    auto it = cache.find(sign_key);
    if (it != cache.end()) return it->second;
    std::vector<int8_t> si;
    ckpt.unpack_sign_vector_i8(sign_key, si);
    auto buf = std::make_shared<DeviceBuffer>();
    copy_h2d(*buf, si.data(), si.size());
    cache.emplace(sign_key, buf);
    return buf;
}

Fitq2LinearOp load_single_linear_op(
    const Fitq2Checkpoint& ckpt,
    const std::string& name,
    int compute_dtype,
    SignCache& sign_cache,
    bool offload = false,
    uint64_t* pinned_budget = nullptr
) {
    const auto& ent = ckpt.entry(name);
    if (ent.shape.size() != 2 || ent.shape[0] <= 0 || ent.shape[1] <= 0) {
        throw std::runtime_error(name + ": expected positive 2D linear weight shape");
    }
    Fitq2LinearOp op;
    op.N = static_cast<int>(ent.shape[0]);
    op.K = static_cast<int>(ent.shape[1]);
    op.rot_in = ent.rot_in;
    op.rot_out = ent.rot_out;
    op.unit = static_cast<float>(ent.unit);

    if (ent.kind == "plain8") {
        op.kind = LinearKind::Plain8;
        auto u8v = ckpt.part_view(name, "u8");
        auto srv = ckpt.part_view(name, "s_row");
        if (u8v.nbytes != static_cast<size_t>(op.N) * op.K || srv.nbytes != static_cast<size_t>(op.N) * sizeof(float)) {
            throw std::runtime_error(name + ": plain8 byte-size mismatch");
        }
        store_linear_weight_bytes(op, u8v.data, u8v.nbytes, offload, pinned_budget);
        copy_h2d(op.s_row, srv.data, srv.nbytes);
        if (op.rot_in > 1 && !ent.sign_in.empty()) {
            op.signs_in = get_shared_sign_in(ckpt, ent.sign_in, sign_cache);
            if (op.signs_in->size() != static_cast<size_t>(op.K)) {
                throw std::runtime_error(name + ": sign_in length != K");
            }
        }
        if (op.rot_out > 1) {
            std::vector<int8_t> so;
            ckpt.unpack_signs_i8(name, "out_signs", static_cast<size_t>(op.N), so);
            copy_h2d(op.signs_out, so.data(), so.size());
        }
        return op;
    }

    if (ent.kind == "packed") {
        op.kind = LinearKind::Packed;
        op.code_id = fitq2_code_from_name(ent.code.c_str());
        if (op.code_id < 0) throw std::runtime_error(name + ": unknown packed code " + ent.code);
        auto st = ckpt.part_view(name, "streams");
        auto sr = ckpt.part_view(name, "s_row");
        const size_t exp_st_b = static_cast<size_t>(op.K / 16) * (op.N / 16) * fitq2_code_words(op.code_id) * sizeof(uint32_t);
        if (st.nbytes != exp_st_b || sr.nbytes != static_cast<size_t>(op.N) * sizeof(float)) {
            throw std::runtime_error(name + ": packed byte-size mismatch");
        }
        store_linear_weight_bytes(op, st.data, st.nbytes, offload, pinned_budget);
        copy_h2d(op.s_row, sr.data, sr.nbytes);
        std::vector<float> sru(op.N);
        for (int i = 0; i < op.N; ++i) {
            const float sv = read_unaligned<float>(sr.data + static_cast<size_t>(i) * sizeof(float));
            sru[i] = static_cast<float>(static_cast<double>(sv) * static_cast<double>(op.unit));
        }
        copy_h2d(op.s_row_unit, sru.data(), sru.size() * sizeof(float));
        if (op.rot_in > 1 && !ent.sign_in.empty()) {
            op.signs_in = get_shared_sign_in(ckpt, ent.sign_in, sign_cache);
            if (op.signs_in->size() != static_cast<size_t>(op.K)) {
                throw std::runtime_error(name + ": sign_in length != K");
            }
        }
        if (op.rot_out > 1) {
            std::vector<int8_t> so;
            ckpt.unpack_signs_i8(name, "out_signs", static_cast<size_t>(op.N), so);
            copy_h2d(op.signs_out, so.data(), so.size());
        }
        return op;
    }

    if (ent.kind == "int8row_sym") {
        op.kind = LinearKind::Int8RowSym;
        auto qv = ckpt.part_view(name, "q");
        store_linear_weight_bytes(op, qv.data, qv.nbytes, offload, pinned_budget);
        auto scv = ckpt.part_view(name, "scale");
        op.s_row = upload_exact_as_dtype(scv, DTYPE_FP32);
        return op;
    }

    if (ent.kind == "exact") {
        op.kind = LinearKind::Exact;
        if (offload) {
            std::vector<uint8_t> raw;
            extract_exact_as_dtype_bytes(ckpt.part_view(name, "data"), compute_dtype, raw);
            store_linear_weight_bytes(op, raw.data(), raw.size(), true, pinned_budget);
        } else {
            op.weight_buf = upload_exact_as_dtype(ckpt.part_view(name, "data"), compute_dtype);
        }
        return op;
    }

    throw std::runtime_error(name + ": unsupported linear kind " + ent.kind);
}

Fitq2LinearOp load_fused_linear_op(
    const Fitq2Checkpoint& ckpt,
    const std::vector<std::string>& names,
    SignCache& sign_cache,
    bool offload = false,
    uint64_t* pinned_budget = nullptr
) {
    const auto& e0 = ckpt.entry(names[0]);
    Fitq2LinearOp op;
    op.K = static_cast<int>(e0.shape[1]);
    op.rot_in = 128;
    op.rot_out = 128;
    op.signs_in = get_shared_sign_in(ckpt, e0.sign_in, sign_cache);
    if (op.signs_in->size() != static_cast<size_t>(op.K)) {
        throw std::runtime_error(names[0] + ": fused sign_in length != K");
    }

    int total_N = 0;
    for (const auto& n : names) total_N += static_cast<int>(ckpt.entry(n).shape[0]);
    op.N = total_N;

    std::vector<float> sr_cat;
    sr_cat.reserve(total_N);
    std::vector<int8_t> so_cat;
    so_cat.reserve(total_N);

    if (e0.kind == "plain8") {
        op.kind = LinearKind::Plain8;
        std::vector<uint8_t> u8_cat;
        u8_cat.reserve(static_cast<size_t>(total_N) * op.K);
        std::vector<int8_t> tmp_so;
        for (const auto& n : names) {
            const auto& e = ckpt.entry(n);
            int Ni = static_cast<int>(e.shape[0]);
            auto u8v = ckpt.part_view(n, "u8");
            auto srv = ckpt.part_view(n, "s_row");
            if (u8v.nbytes != static_cast<size_t>(Ni) * op.K || srv.nbytes != static_cast<size_t>(Ni) * sizeof(float)) {
                throw std::runtime_error(n + ": fused plain8 byte-size mismatch");
            }
            u8_cat.insert(u8_cat.end(), u8v.data, u8v.data + u8v.nbytes);
            for (int i = 0; i < Ni; ++i) {
                sr_cat.push_back(read_unaligned<float>(srv.data + static_cast<size_t>(i) * sizeof(float)));
            }
            ckpt.unpack_signs_i8(n, "out_signs", static_cast<size_t>(Ni), tmp_so);
            so_cat.insert(so_cat.end(), tmp_so.begin(), tmp_so.end());
        }
        store_linear_weight_bytes(op, u8_cat.data(), u8_cat.size(), offload, pinned_budget);
        copy_h2d(op.s_row, sr_cat.data(), sr_cat.size() * sizeof(float));
        copy_h2d(op.signs_out, so_cat.data(), so_cat.size());
        return op;
    }

    if (e0.kind == "packed") {
        op.kind = LinearKind::Packed;
        op.code_id = fitq2_code_from_name(e0.code.c_str());
        op.unit = static_cast<float>(e0.unit);
        const int W = fitq2_code_words(op.code_id);
        const int kt = op.K / 16;
        const int nt_tot = total_N / 16;

        // Concatenate streams along axis=1: [K/16, sum(N_i)/16, W]
        std::vector<uint32_t> st_cat(static_cast<size_t>(kt) * nt_tot * W);
        std::vector<int8_t> tmp_so;
        int nt_off = 0;
        for (const auto& n : names) {
            const auto& e = ckpt.entry(n);
            int Ni = static_cast<int>(e.shape[0]);
            int nti = Ni / 16;
            auto stv = ckpt.part_view(n, "streams");
            const size_t exp_stb = static_cast<size_t>(kt) * nti * W * sizeof(uint32_t);
            if (stv.nbytes != exp_stb) {
                throw std::runtime_error(n + ": fused packed streams byte-size mismatch");
            }
            for (int k = 0; k < kt; ++k) {
                std::memcpy(
                    st_cat.data() + (static_cast<size_t>(k) * nt_tot + nt_off) * W,
                    stv.data + static_cast<size_t>(k) * nti * W * sizeof(uint32_t),
                    static_cast<size_t>(nti) * W * sizeof(uint32_t));
            }
            nt_off += nti;

            auto srv = ckpt.part_view(n, "s_row");
            if (srv.nbytes != static_cast<size_t>(Ni) * sizeof(float)) {
                throw std::runtime_error(n + ": fused packed s_row byte-size mismatch");
            }
            for (int i = 0; i < Ni; ++i) {
                sr_cat.push_back(read_unaligned<float>(srv.data + static_cast<size_t>(i) * sizeof(float)));
            }
            ckpt.unpack_signs_i8(n, "out_signs", static_cast<size_t>(Ni), tmp_so);
            so_cat.insert(so_cat.end(), tmp_so.begin(), tmp_so.end());
        }

        std::vector<float> sru_cat(total_N);
        for (int i = 0; i < total_N; ++i) {
            sru_cat[i] = static_cast<float>(static_cast<double>(sr_cat[i]) * static_cast<double>(op.unit));
        }
        store_linear_weight_bytes(op, st_cat.data(), st_cat.size() * sizeof(uint32_t), offload, pinned_budget);
        copy_h2d(op.s_row, sr_cat.data(), sr_cat.size() * sizeof(float));
        copy_h2d(op.s_row_unit, sru_cat.data(), sru_cat.size() * sizeof(float));
        copy_h2d(op.signs_out, so_cat.data(), so_cat.size());
        return op;
    }

    throw std::runtime_error("load_fused_linear_op: unsupported kind " + e0.kind);
}

Fitq2LinearOp load_tower_w13_op(
    const Fitq2Checkpoint& ckpt,
    const std::string& w1_key,
    const std::string& w3_key,
    int expected_inter,
    int expected_dim,
    int compute_dtype,
    SignCache& sign_cache,
    bool offload = false,
    uint64_t* pinned_budget = nullptr
) {
    const auto& e1 = ckpt.entry(w1_key);
    const auto& e3 = ckpt.entry(w3_key);
    if (e1.shape.size() != 2 || e3.shape.size() != 2 ||
        e1.shape[0] != expected_inter || e3.shape[0] != expected_inter ||
        e1.shape[1] != expected_dim || e3.shape[1] != expected_dim) {
        throw std::runtime_error(w1_key + "/" + w3_key + ": tower W1/W3 shape disagrees with config.json");
    }
    if (can_fuse_manifest_linears(ckpt, {w1_key, w3_key})) {
        return load_fused_linear_op(ckpt, {w1_key, w3_key}, sign_cache, offload, pinned_budget);
    }
    Fitq2LinearOp op;
    int N1 = expected_inter;
    int N3 = expected_inter;
    int K = expected_dim;
    op.N = N1 + N3;
    op.K = K;

    if (e1.kind == "int8row_sym" && e3.kind == "int8row_sym") {
        op.kind = LinearKind::Int8RowSym;
        auto q1 = ckpt.part_view(w1_key, "q");
        auto q3 = ckpt.part_view(w3_key, "q");
        const size_t exp_q = static_cast<size_t>(expected_inter) * static_cast<size_t>(expected_dim);
        if (q1.nbytes != exp_q || q3.nbytes != exp_q) {
            throw std::runtime_error(w1_key + "/" + w3_key + ": int8row_sym q byte-size mismatch");
        }
        std::vector<uint8_t> q_cat;
        q_cat.reserve(q1.nbytes + q3.nbytes);
        q_cat.insert(q_cat.end(), q1.data, q1.data + q1.nbytes);
        q_cat.insert(q_cat.end(), q3.data, q3.data + q3.nbytes);
        store_linear_weight_bytes(op, q_cat.data(), q_cat.size(), offload, pinned_budget);

        auto sc1 = tensor_view_to_f32(ckpt.part_view(w1_key, "scale"));
        auto sc3 = tensor_view_to_f32(ckpt.part_view(w3_key, "scale"));
        if (sc1.size() != static_cast<size_t>(expected_inter) || sc3.size() != static_cast<size_t>(expected_inter)) {
            throw std::runtime_error(w1_key + "/" + w3_key + ": int8row_sym scale count mismatch");
        }
        sc1.insert(sc1.end(), sc3.begin(), sc3.end());
        copy_h2d(op.s_row, sc1.data(), sc1.size() * sizeof(float));
        return op;
    }

    if (e1.kind != "exact" || e3.kind != "exact") {
        throw std::runtime_error(w1_key + "/" + w3_key + ": unsupported mixed or unknown tower W1/W3 kind");
    }

    // Exact fallback
    op.kind = LinearKind::Exact;
    auto f1 = tensor_view_to_f32(ckpt.part_view(w1_key, "data"));
    auto f3 = tensor_view_to_f32(ckpt.part_view(w3_key, "data"));
    const size_t exp_el = static_cast<size_t>(expected_inter) * static_cast<size_t>(expected_dim);
    if (f1.size() != exp_el || f3.size() != exp_el) {
        throw std::runtime_error(w1_key + "/" + w3_key + ": exact weight element count mismatch");
    }
    f1.insert(f1.end(), f3.begin(), f3.end());
    std::vector<uint8_t> raw;
    convert_f32_to_dtype_bytes(f1.data(), f1.size(), compute_dtype, raw);
    store_linear_weight_bytes(op, raw.data(), raw.size(), offload, pinned_budget);
    return op;
}

} // namespace

// ===========================================================================
// LinearScratch & Fitq2LinearOp Forward
// ===========================================================================

LinearScratch::~LinearScratch() {
    if (h_w_ev[0] || h_w_ev[1]) {
        CudaDeviceGuard guard(stage_device_idx >= 0 ? stage_device_idx : 0);
        for (int i = 0; i < 2; ++i) {
            if (h_w_ev[i]) {
                (void)cudaEventDestroy(h_w_ev[i]);
                h_w_ev[i] = nullptr;
            }
            h_w_inflight[i] = false;
        }
    }
}

void LinearScratch::ensure_allocated(const WorkspaceLayout& layout, uint64_t pinned_cap_bytes, int device_idx) {
    const size_t aq_b = static_cast<size_t>(layout.prefill_chunk) * layout.max_proj_K;
    const size_t sc_b = static_cast<size_t>(layout.prefill_chunk) * (layout.max_proj_K / 128) * sizeof(float);
    const size_t xhat_b = static_cast<size_t>(layout.prefill_chunk) * layout.max_proj_K * 2;

    if (a_q.size() < aq_b) MODEL_CHECK_CUDA(a_q.allocate(aq_b));
    if (a_scale.size() < sc_b) MODEL_CHECK_CUDA(a_scale.allocate(sc_b));
    if (a_sum.size() < sc_b) MODEL_CHECK_CUDA(a_sum.allocate(sc_b));
    if (splitk.size() < layout.splitk_bytes) MODEL_CHECK_CUDA(splitk.allocate(layout.splitk_bytes));
    if (x_hat.size() < xhat_b) MODEL_CHECK_CUDA(x_hat.allocate(xhat_b));
    if (layout.w_deq_bytes > 0 && w_deq.size() < layout.w_deq_bytes) {
        MODEL_CHECK_CUDA(w_deq.allocate(layout.w_deq_bytes));
    }
    if (layout.w_stage_bytes > 0) {
        if (w_stage.size() < layout.w_stage_bytes) {
            MODEL_CHECK_CUDA(w_stage.allocate(layout.w_stage_bytes));
        }
        stage_device_idx = (device_idx >= 0) ? device_idx : w_stage.device();
        // Double-buffered pinned host staging fallback for any pageable offloaded weights.
        if (h_w_stage[0].size() == 0 && pinned_cap_bytes >= (8ull << 20)) {
            const size_t chunk_b = static_cast<size_t>(
                std::min<uint64_t>(12ull << 20, std::max<uint64_t>(4ull << 20, pinned_cap_bytes / 8u)));
            if (h_w_stage[0].allocate(chunk_b) == cudaSuccess &&
                h_w_stage[1].allocate(chunk_b) == cudaSuccess &&
                cudaEventCreateWithFlags(&h_w_ev[0], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&h_w_ev[1], cudaEventDisableTiming) == cudaSuccess) {
                h_w_inflight[0] = false;
                h_w_inflight[1] = false;
                h_w_cur = 0;
            } else {
                h_w_stage[0].reset();
                h_w_stage[1].reset();
                for (int i = 0; i < 2; ++i) {
                    if (h_w_ev[i]) { (void)cudaEventDestroy(h_w_ev[i]); h_w_ev[i] = nullptr; }
                }
            }
        }
    }
    if (layout.y_tilde_bytes > 0 && y_tilde.size() < layout.y_tilde_bytes) {
        MODEL_CHECK_CUDA(y_tilde.allocate(layout.y_tilde_bytes));
    }
}

cudaError_t LinearScratch::stage_host_weight(const void* src, size_t nbytes, bool is_pinned, cudaStream_t stream) {
    if (!src || nbytes == 0 || nbytes > w_stage.size()) {
        return cudaErrorMemoryAllocation;
    }
    // Zero-memcpy fast path: direct PCIe hardware DMA straight from pinned offloaded weight buffer!
    if (is_pinned) {
        return cudaMemcpyAsync(w_stage.data(), src, nbytes, cudaMemcpyHostToDevice, stream);
    }
    const size_t chunk_cap = h_w_stage[0].size();
    if (chunk_cap > 0 && h_w_stage[1].size() == chunk_cap && h_w_ev[0] && h_w_ev[1]) {
        const auto* sp = static_cast<const uint8_t*>(src);
        auto* dp = static_cast<uint8_t*>(w_stage.data());
        size_t off = 0;
        while (off < nbytes) {
            const int cur = h_w_cur;
            if (h_w_inflight[cur]) {
                cudaError_t es = cudaEventSynchronize(h_w_ev[cur]);
                if (es != cudaSuccess) return es;
                h_w_inflight[cur] = false;
            }
            const size_t chunk = std::min(chunk_cap, nbytes - off);
            std::memcpy(h_w_stage[cur].data(), sp + off, chunk);
            cudaError_t ec = cudaMemcpyAsync(dp + off, h_w_stage[cur].data(), chunk, cudaMemcpyHostToDevice, stream);
            if (ec != cudaSuccess) return ec;
            cudaError_t er = cudaEventRecord(h_w_ev[cur], stream);
            if (er != cudaSuccess) return er;
            h_w_inflight[cur] = true;
            h_w_cur ^= 1;
            off += chunk;
        }
        return cudaSuccess;
    }
    return cudaMemcpyAsync(w_stage.data(), src, nbytes, cudaMemcpyHostToDevice, stream);
}

cudaError_t Fitq2LinearOp::forward_from_a8(
    const int8_t* a_q,
    const float* a_scale,
    const int32_t* a_sum,
    void* y,
    int M,
    int dtype,
    LinearScratch& scratch,
    cudaStream_t stream
) const {
    if (M == 0) return cudaSuccess;
    constexpr int kPrefillThreshold = 16;

    const void* w_ptr = weight_buf.data();
    if (offloaded) {
        cudaError_t e_cp = scratch.stage_host_weight(cpu_weight_data(), cpu_weight_nbytes(), cpu_weight_is_pinned(), stream);
        if (e_cp != cudaSuccess) return e_cp;
        w_ptr = scratch.w_stage.data();
    }

    if (M <= kPrefillThreshold) {
        int sk = choose_split_k_linear(M, N, K);
        size_t need = fitq2_splitk_scratch_bytes(M, N, K, sk);
        if (need > scratch.splitk.size()) return cudaErrorInvalidValue;
        if (kind == LinearKind::Plain8) {
            return fitq2_plain8_gemv(
                reinterpret_cast<const uint32_t*>(a_q), a_scale, a_sum,
                static_cast<const uint8_t*>(w_ptr), s_row.as<float>(),
                rot_out > 1 ? signs_out.as<int8_t>() : nullptr,
                y, M, N, K, sk, rot_out, dtype,
                need ? scratch.splitk.as<float>() : nullptr, need, stream);
        }
        if (kind == LinearKind::Packed) {
            return fitq2_linear_gemv(
                code_id,
                reinterpret_cast<const uint32_t*>(a_q), a_scale, a_sum,
                static_cast<const uint32_t*>(w_ptr), s_row_unit.as<float>(),
                rot_out > 1 ? signs_out.as<int8_t>() : nullptr,
                y, M, N, K, sk, rot_out, dtype,
                need ? scratch.splitk.as<float>() : nullptr, need, stream);
        }
        return cudaErrorInvalidValue;
    }

    // Prefill path (M > 16): a8_dequant + dequant + Tensor Core WMMA dense GEMM + unrot_out_128!
    // P1-11: Never call cudaMalloc dynamically inside forward() (must stay 100% CUDA-Graph capture safe!).
    size_t elem_b = (dtype == DTYPE_FP32) ? 4 : 2;
    size_t w_need = static_cast<size_t>(N) * K * elem_b;
    if (w_need > scratch.w_deq.size()) return cudaErrorMemoryAllocation;
    size_t yt_need = static_cast<size_t>(M) * N * elem_b;
    if (yt_need > scratch.y_tilde.size()) return cudaErrorMemoryAllocation;

    cudaError_t e = fitq2_a8_dequant(a_q, a_scale, scratch.x_hat.data(), static_cast<size_t>(M) * K, dtype, stream);
    if (e != cudaSuccess) return e;

    if (kind == LinearKind::Plain8) {
        e = fitq2_dequant_plain8(static_cast<const uint8_t*>(w_ptr), s_row.as<float>(), scratch.w_deq.data(), N, K, dtype, stream);
    } else if (kind == LinearKind::Packed) {
        e = fitq2_dequant_tiles(code_id, static_cast<const uint32_t*>(w_ptr), s_row.as<float>(), unit, scratch.w_deq.data(), 1, N, K, dtype, stream);
    } else {
        return cudaErrorInvalidValue;
    }
    if (e != cudaSuccess) return e;

    void* gemm_dst = (rot_out == 128 && signs_out.data()) ? scratch.y_tilde.data() : y;
    e = ops_dense_linear(scratch.x_hat.data(), scratch.w_deq.data(), nullptr, gemm_dst, M, N, K, dtype, dtype, stream);
    if (e != cudaSuccess) return e;

    if (rot_out == 128 && signs_out.data()) {
        return fitq2_unrot_out_128(
            scratch.y_tilde.data(), signs_out.as<int8_t>(), nullptr,
            y, M, N, kInvSqrt128, dtype, dtype, 0, stream);
    }
    return cudaSuccess;
}

cudaError_t Fitq2LinearOp::forward(
    const void* x,
    void* y,
    int M,
    int dtype,
    LinearScratch& scratch,
    cudaStream_t stream
) const {
    if (M == 0) return cudaSuccess;

    auto resolve_weight_ptr = [&](const void*& out_ptr) -> cudaError_t {
        if (!offloaded) {
            out_ptr = weight_buf.data();
            return cudaSuccess;
        }
        cudaError_t e_cp = scratch.stage_host_weight(cpu_weight_data(), cpu_weight_nbytes(), cpu_weight_is_pinned(), stream);
        if (e_cp != cudaSuccess) return e_cp;
        out_ptr = scratch.w_stage.data();
        return cudaSuccess;
    };

    if (kind == LinearKind::Exact) {
        const void* w_ptr = nullptr;
        cudaError_t e = resolve_weight_ptr(w_ptr);
        if (e != cudaSuccess) return e;
        return ops_dense_linear(x, w_ptr, nullptr, y, M, N, K, dtype, dtype, stream);
    }

    if (kind == LinearKind::Int8RowSym) {
        const void* w_ptr = nullptr;
        cudaError_t e = resolve_weight_ptr(w_ptr);
        if (e != cudaSuccess) return e;
        if (M <= 16 && (K % 128) == 0) {
            int sk = choose_split_k_int8row(M, N, K);
            size_t need = fitq2_splitk_scratch_bytes(M, N, K, sk);
            if (need > scratch.splitk.size()) return cudaErrorInvalidValue;
            return fitq2_int8row_sym_gemv(
                x, static_cast<const int8_t*>(w_ptr), s_row.as<float>(), y,
                M, N, K, dtype, sk, dtype,
                need ? scratch.splitk.as<float>() : nullptr, need, stream);
        }
        // Prefill chunked dequant + Tensor Core WMMA GEMM (allocation-free!)
        size_t elem_b = (dtype == DTYPE_FP32) ? 4 : 2;
        size_t w_need = static_cast<size_t>(N) * K * elem_b;
        if (w_need > scratch.w_deq.size()) return cudaErrorMemoryAllocation;
        e = fitq2_dequant_int8row_sym(
            static_cast<const int8_t*>(w_ptr), s_row.as<float>(), scratch.w_deq.data(), N, K, dtype, stream);
        if (e != cudaSuccess) return e;
        return ops_dense_linear(x, scratch.w_deq.data(), nullptr, y, M, N, K, dtype, dtype, stream);
    }

    if (kind == LinearKind::Plain8 || kind == LinearKind::Packed) {
        if (rot_in == 128 && signs_in && signs_in->data()) {
            cudaError_t e = fitq2_rot_a8_block128(
                x, signs_in->as<int8_t>(), nullptr,
                scratch.a_q.as<int8_t>(), scratch.a_scale.as<float>(), scratch.a_sum.as<int32_t>(),
                M, K, dtype, 0, stream);
            if (e != cudaSuccess) return e;
            return forward_from_a8(
                scratch.a_q.as<int8_t>(), scratch.a_scale.as<float>(), scratch.a_sum.as<int32_t>(),
                y, M, dtype, scratch, stream);
        }
        // Unrotated A16 fallback (allocation-free!)
        const void* w_ptr = nullptr;
        cudaError_t e = resolve_weight_ptr(w_ptr);
        if (e != cudaSuccess) return e;
        size_t elem_b = (dtype == DTYPE_FP32) ? 4 : 2;
        size_t w_need = static_cast<size_t>(N) * K * elem_b;
        if (w_need > scratch.w_deq.size()) return cudaErrorMemoryAllocation;
        if (rot_out == 128 && signs_out.data() && static_cast<size_t>(M) * N * elem_b > scratch.y_tilde.size()) {
            return cudaErrorMemoryAllocation;
        }
        e = (kind == LinearKind::Plain8)
            ? fitq2_dequant_plain8(static_cast<const uint8_t*>(w_ptr), s_row.as<float>(), scratch.w_deq.data(), N, K, dtype, stream)
            : fitq2_dequant_tiles(code_id, static_cast<const uint32_t*>(w_ptr), s_row.as<float>(), unit, scratch.w_deq.data(), 1, N, K, dtype, stream);
        if (e != cudaSuccess) return e;
        void* gemm_dst = (rot_out == 128 && signs_out.data()) ? scratch.y_tilde.data() : y;
        e = ops_dense_linear(x, scratch.w_deq.data(), nullptr, gemm_dst, M, N, K, dtype, dtype, stream);
        if (e != cudaSuccess) return e;
        if (rot_out == 128 && signs_out.data()) {
            return fitq2_unrot_out_128(
                scratch.y_tilde.data(), signs_out.as<int8_t>(), nullptr,
                y, M, N, kInvSqrt128, dtype, dtype, 0, stream);
        }
        return cudaSuccess;
    }

    return cudaErrorInvalidValue;
}

// ===========================================================================
// Drama3Model CPU/GPU Embedding Lookup
// ===========================================================================

cudaError_t Drama3Model::embed_tokens_to_gpu(
    const int64_t* ids_host,
    int M,
    void* d_out,
    cudaStream_t stream
) const {
    if (M == 0) return cudaSuccess;
    if (!ids_host || !d_out || M < 0) return cudaErrorInvalidValue;

    if (embed_on_cpu) {
        std::vector<uint16_t> h_out(static_cast<size_t>(M) * embed_dim);
        for (int m = 0; m < M; ++m) {
            int64_t r = ids_host[m];
            if (r < 0) r = 0;
            if (r >= embed_vocab) r = embed_vocab - 1;
            float sc = f16_bits_to_f32(cpu_embed_sc_f16[static_cast<size_t>(r)]);
            const uint8_t* urow = cpu_embed_u8.data() + static_cast<size_t>(r) * embed_dim;
            uint16_t* dst = h_out.data() + static_cast<size_t>(m) * embed_dim;
            if (dtype == DTYPE_BF16) {
                for (int d = 0; d < embed_dim; ++d) {
                    dst[d] = f32_to_bf16_bits((static_cast<float>(urow[d]) - 128.0f) * sc);
                }
            } else {
                for (int d = 0; d < embed_dim; ++d) {
                    dst[d] = f32_to_f16_bits((static_cast<float>(urow[d]) - 128.0f) * sc);
                }
            }
        }
        // Queue H2D on the caller's stream (never default stream 0!) and wait before freeing `h_out`.
        cudaError_t e = cudaMemcpyAsync(d_out, h_out.data(), h_out.size() * 2, cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        return cudaStreamSynchronize(stream);
    }

    DeviceBuffer d_ids;
    cudaError_t e = d_ids.allocate(static_cast<size_t>(M) * sizeof(int64_t));
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(d_ids.data(), ids_host, static_cast<size_t>(M) * sizeof(int64_t), cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return e;

    if (gpu_embed_u8.data()) {
        return ops_embed_int8row_lookup(
            d_ids.as<int64_t>(), gpu_embed_u8.as<uint8_t>(), gpu_embed_sc_f16.as<uint16_t>(),
            d_out, M, embed_vocab, embed_dim, dtype, stream);
    }
    return ops_embed_lookup(d_ids.as<int64_t>(), gpu_embed_exact.data(), d_out, M, embed_vocab, embed_dim, dtype, stream);
}

// ===========================================================================
// Sliding-Window Low-RAM Streaming Model Loader
// ===========================================================================

std::unique_ptr<Drama3Model> load_drama3_model(
    const std::filesystem::path& ckpt_dir,
    const PlanRequest& plan_req,
    LoadProgressFn progress
) {
    auto model = std::make_unique<Drama3Model>();
    {
        Drama3Config cfg = Drama3Config::load_from_file(ckpt_dir / "config.json");
        Fitq2Checkpoint ckpt;
        ckpt.open(ckpt_dir);
        // P0-04: Always validate ALL physical safetensors headers against manifest BEFORE planning/copying!
        ckpt.validate_all_headers();

    if (ckpt.a8_block_size() != 128) {
        throw std::runtime_error("Expected FITQ 2.0 a8_block_size=128, got " + std::to_string(ckpt.a8_block_size()));
    }

    ExecutionPlan plan = plan_execution(cfg, ckpt, plan_req);

    CudaDeviceGuard dev_guard(plan.device_index);
    MODEL_CHECK_CUDA(dev_guard.status());

    model->cfg = cfg;
    model->plan = plan;
    model->dtype = plan.compute_dtype;
    model->embed_on_cpu = plan.embed_on_cpu;

    const int H = cfg.text.hidden_size;
    const int num_layers = cfg.text.num_hidden_layers;
    const int num_experts = cfg.text.num_experts;

    if (progress) progress(0, num_layers, "embeddings_and_heads");

    // 1. Build decode candidate IDs: [EOS, sem_start..sem_end, 198, 252196] (4,099 entries)
    model->candidates_cpu.clear();
    model->candidates_cpu.reserve(1 + cfg.tower.vocab_size + 2);
    model->candidates_cpu.push_back(cfg.eos_token_id);
    for (int64_t tid = cfg.semantic_start_token_id; tid <= cfg.semantic_end_token_id; ++tid) {
        model->candidates_cpu.push_back(tid);
    }
    model->candidates_cpu.push_back(kLineHeadIds[0]);
    model->candidates_cpu.push_back(kLineHeadIds[1]);
    copy_h2d(model->d_candidates, model->candidates_cpu.data(), model->candidates_cpu.size() * sizeof(int64_t));

    // 2. Embeddings + 16 MiB GPU decode candidate cache!
    const std::string emb_name = "model.language_model.embed_tokens.weight";
    const auto& emb_ent = ckpt.entry(emb_name);
    if (emb_ent.shape.size() != 2 || emb_ent.shape[0] != cfg.text.vocab_size || emb_ent.shape[1] != H) {
        throw std::runtime_error("embed_tokens.weight shape disagrees with config.json");
    }
    model->embed_vocab = static_cast<int>(emb_ent.shape[0]);
    model->embed_dim = static_cast<int>(emb_ent.shape[1]);

    if (emb_ent.kind == "int8row") {
        auto u8_v = ckpt.part_view(emb_name, "u8");
        auto sc_v = ckpt.part_view(emb_name, "scale");
        const size_t exp_u8 = static_cast<size_t>(model->embed_vocab) * model->embed_dim;
        const size_t exp_sc = static_cast<size_t>(model->embed_vocab) * sizeof(uint16_t);
        if (u8_v.nbytes != exp_u8 || sc_v.nbytes != exp_sc) {
            throw std::runtime_error("embed_tokens.weight physical byte size mismatch");
        }
        if (model->embed_on_cpu) {
            model->cpu_embed_u8.assign(u8_v.data, u8_v.data + u8_v.nbytes);
            model->cpu_embed_sc_f16.resize(static_cast<size_t>(model->embed_vocab));
            std::memcpy(model->cpu_embed_sc_f16.data(), sc_v.data, exp_sc);
        } else {
            copy_h2d(model->gpu_embed_u8, u8_v.data, u8_v.nbytes);
            copy_h2d(model->gpu_embed_sc_f16, sc_v.data, sc_v.nbytes);
        }
    } else if (emb_ent.kind == "exact") {
        model->embed_on_cpu = false;
        model->gpu_embed_exact = upload_exact_as_dtype(ckpt.part_view(emb_name, "data"), model->dtype);
    } else {
        throw std::runtime_error("Unsupported embed_tokens kind: " + emb_ent.kind);
    }

    // Materialize the 4,099-row GPU decode candidate embedding table (~16.01 MiB!)
    MODEL_CHECK_CUDA(model->d_cand_emb_tbl.allocate(model->candidates_cpu.size() * static_cast<size_t>(H) * 2));
    MODEL_CHECK_CUDA(model->embed_tokens_to_gpu(
        model->candidates_cpu.data(), static_cast<int>(model->candidates_cpu.size()),
        model->d_cand_emb_tbl.data()));

    // 3. Final norm + audio_head / line_head (supports BOTH slim exact AND full lm_head!)
    model->final_norm_w = upload_exact_as_dtype(ckpt.part_view("model.language_model.norm.weight", "data"), model->dtype);

    const size_t n_audio = 1 + static_cast<size_t>(cfg.tower.vocab_size); // 4097
    const size_t n_all = model->candidates_cpu.size();                    // 4099
    if (ckpt.has_slim_audio_heads()) {
        // P0-A: Strictly validate slim audio_head & line_head shapes before upload
        const auto& ah_ent = ckpt.entry("audio_head.weight");
        const auto& lh_ent = ckpt.entry("line_head.weight");
        if (ah_ent.shape.size() != 2 || static_cast<size_t>(ah_ent.shape[0]) != n_audio || ah_ent.shape[1] != H) {
            throw std::runtime_error("audio_head.weight shape disagrees with config.json");
        }
        if (lh_ent.shape.size() != 2 || lh_ent.shape[0] != 2 || lh_ent.shape[1] != H) {
            throw std::runtime_error("line_head.weight shape disagrees with config.json");
        }
        auto ah_f32 = tensor_view_to_f32(ckpt.part_view("audio_head.weight", "data"));
        auto lh_f32 = tensor_view_to_f32(ckpt.part_view("line_head.weight", "data"));
        if (ah_f32.size() != n_audio * static_cast<size_t>(H) || lh_f32.size() != 2u * static_cast<size_t>(H)) {
            throw std::runtime_error("audio_head/line_head element count mismatch");
        }
        std::vector<uint8_t> ah_raw;
        convert_f32_to_dtype_bytes(ah_f32.data(), ah_f32.size(), model->dtype, ah_raw);
        copy_h2d(model->audio_head_w, ah_raw.data(), ah_raw.size());

        ah_f32.insert(ah_f32.end(), lh_f32.begin(), lh_f32.end());
        std::vector<uint8_t> all_raw;
        convert_f32_to_dtype_bytes(ah_f32.data(), ah_f32.size(), model->dtype, all_raw);
        copy_h2d(model->audio_line_head_w, all_raw.data(), all_raw.size());
    } else {
        // P0-A: Strictly validate full lm_head shape against config.json vocab_size & hidden_size!
        const auto& lm_ent = ckpt.entry("lm_head.weight");
        if (lm_ent.shape.size() != 2 || lm_ent.shape[0] != cfg.text.vocab_size || lm_ent.shape[1] != H) {
            throw std::runtime_error("lm_head.weight shape disagrees with config.json (vocab_size, hidden_size)");
        }
        for (int64_t cid : model->candidates_cpu) {
            if (cid < 0 || cid >= lm_ent.shape[0]) {
                throw std::runtime_error("lm_head.weight rows do not cover candidate token_id " + std::to_string(cid));
            }
        }
        std::vector<float> all_f32;
        if (lm_ent.kind == "plain8" && lm_ent.rot_out == 1) {
            all_f32 = unrotate_rows_plain8_rot_out_1(ckpt, "lm_head.weight", model->candidates_cpu);
        } else if (lm_ent.kind == "exact") {
            auto full_v = ckpt.part_view("lm_head.weight", "data");
            auto full_f32 = tensor_view_to_f32(full_v);
            if (full_f32.size() != static_cast<size_t>(lm_ent.shape[0]) * static_cast<size_t>(H)) {
                throw std::runtime_error("lm_head.weight physical element count mismatch");
            }
            all_f32.resize(n_all * static_cast<size_t>(H));
            for (size_t i = 0; i < n_all; ++i) {
                int64_t r = model->candidates_cpu[i];
                std::memcpy(all_f32.data() + i * static_cast<size_t>(H),
                            full_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(H),
                            static_cast<size_t>(H) * sizeof(float));
            }
        } else {
            throw std::runtime_error("Unsupported lm_head kind/rot_out: " + lm_ent.kind);
        }
        if (all_f32.size() != n_all * static_cast<size_t>(H)) {
            throw std::runtime_error("lm_head candidate slice size mismatch");
        }
        std::vector<uint8_t> ah_raw, all_raw;
        convert_f32_to_dtype_bytes(all_f32.data(), n_audio * static_cast<size_t>(H), model->dtype, ah_raw);
        convert_f32_to_dtype_bytes(all_f32.data(), n_all * static_cast<size_t>(H), model->dtype, all_raw);
        copy_h2d(model->audio_head_w, ah_raw.data(), ah_raw.size());
        copy_h2d(model->audio_line_head_w, all_raw.data(), all_raw.size());
    }

    // 4. Audio Tower (4 shared + 9 residual layers + 9 heads + codebook_embeddings)
    if (progress) progress(0, num_layers, "audio_tower");
    SignCache sign_cache;
    uint64_t pinned_offload_rem = plan.pinned_offload_budget_bytes;
    model->tower.codebook_embeddings = upload_exact_as_dtype(
        ckpt.part_view("audio_decoder.codebook_embeddings.weight", "data"), model->dtype);

    auto load_tower_layer = [&](const std::string& pfx, const std::string& emb_sub, bool offload_tw) -> TowerLayerWeights {
        TowerLayerWeights tl;
        tl.embedding = upload_exact_as_dtype(ckpt.part_view(pfx + emb_sub + ".weight", "data"), model->dtype);
        tl.enorm_w = upload_exact_as_dtype(ckpt.part_view(pfx + "enorm.weight", "data"), model->dtype);
        tl.hnorm_w = upload_exact_as_dtype(ckpt.part_view(pfx + "hnorm.weight", "data"), model->dtype);
        const int tw_dim = cfg.tower.dim;
        const int tw_inter = cfg.tower.intermediate_size;
        const int tw_q_dim = cfg.tower.q_dim();
        const int tw_kv_dim = cfg.tower.kv_dim();
        const int tw_qkv_out = (cfg.tower.attention_output_gate ? 2 * tw_q_dim : tw_q_dim) + 2 * tw_kv_dim;
        const int tw_attn_dim = tw_q_dim;

        tl.eh_proj = load_single_linear_op(ckpt, pfx + "eh_proj.weight", model->dtype, sign_cache, offload_tw, &pinned_offload_rem);
        if (tl.eh_proj.N != tw_dim || tl.eh_proj.K != 2 * tw_dim) {
            throw std::runtime_error(pfx + "eh_proj.weight shape disagrees with config.json");
        }
        tl.attn_norm_w = upload_exact_as_dtype(ckpt.part_view(pfx + "transformer_layer.attention_norm.weight", "data"), model->dtype);
        tl.wqkv = load_single_linear_op(ckpt, pfx + "transformer_layer.attention.wqkv.weight", model->dtype, sign_cache, offload_tw, &pinned_offload_rem);
        if (tl.wqkv.N != tw_qkv_out || tl.wqkv.K != tw_dim) {
            throw std::runtime_error(pfx + "wqkv.weight shape disagrees with config.json");
        }
        tl.wo = load_single_linear_op(ckpt, pfx + "transformer_layer.attention.wo.weight", model->dtype, sign_cache, offload_tw, &pinned_offload_rem);
        if (tl.wo.N != tw_dim || tl.wo.K != tw_attn_dim) {
            throw std::runtime_error(pfx + "wo.weight shape disagrees with config.json");
        }
        tl.q_norm_w = upload_exact_as_dtype(ckpt.part_view(pfx + "transformer_layer.attention.q_norm.weight", "data"), model->dtype);
        tl.k_norm_w = upload_exact_as_dtype(ckpt.part_view(pfx + "transformer_layer.attention.k_norm.weight", "data"), model->dtype);
        tl.ffn_norm_w = upload_exact_as_dtype(ckpt.part_view(pfx + "transformer_layer.ffn_norm.weight", "data"), model->dtype);
        tl.w13 = load_tower_w13_op(
            ckpt,
            pfx + "transformer_layer.feed_forward.w1.weight",
            pfx + "transformer_layer.feed_forward.w3.weight",
            tw_inter, tw_dim, model->dtype, sign_cache, offload_tw, &pinned_offload_rem);
        tl.w2 = load_single_linear_op(ckpt, pfx + "transformer_layer.feed_forward.w2.weight", model->dtype, sign_cache, offload_tw, &pinned_offload_rem);
        if (tl.w2.N != tw_dim || tl.w2.K != tw_inter) {
            throw std::runtime_error(pfx + "w2.weight shape disagrees with config.json");
        }
        tl.final_ln_w = upload_exact_as_dtype(ckpt.part_view(pfx + "final_layernorm.weight", "data"), model->dtype);
        return tl;
    };

    model->tower.shared.reserve(cfg.tower.shared_enrichment_layers);
    for (int i = 0; i < cfg.tower.shared_enrichment_layers; ++i) {
        std::string pfx = "audio_decoder_mtp_shared.layers." + std::to_string(i) + ".";
        std::string emb_sub = ckpt.find_tensor(pfx + "semantic_embedding.weight") ? "semantic_embedding" : "codebook_embedding";
        const bool off_tw = (static_cast<size_t>(i) < plan.tower_layer_offloaded.size()) &&
                            plan.tower_layer_offloaded[static_cast<size_t>(i)];
        model->tower.shared.push_back(load_tower_layer(pfx, emb_sub, off_tw));
    }

    int n_res = cfg.tower.num_codebooks - 1;
    model->tower.residual.reserve(n_res);
    model->tower.heads.reserve(n_res);
    for (int i = 0; i < n_res; ++i) {
        std::string pfx = "audio_decoder_mtp.layers." + std::to_string(i) + ".";
        std::string emb_sub = ckpt.find_tensor(pfx + "codebook_embedding.weight") ? "codebook_embedding" : "semantic_embedding";
        const size_t tidx = static_cast<size_t>(cfg.tower.shared_enrichment_layers + i);
        const bool off_tw = (tidx < plan.tower_layer_offloaded.size()) && plan.tower_layer_offloaded[tidx];
        model->tower.residual.push_back(load_tower_layer(pfx, emb_sub, off_tw));
        model->tower.heads.push_back(upload_exact_as_dtype(
            ckpt.part_view("audio_decoder_mtp.heads." + std::to_string(i) + ".weight", "data"), model->dtype));
    }

    // 5. Stream 40 Backbone Layers one-by-one (bounded low CPU staging RAM + multi-threaded expert pack + pinned DMA!)
    model->layers.resize(num_layers);

    const unsigned hw_threads = std::thread::hardware_concurrency();
    const int pack_threads = std::clamp<int>(hw_threads ? static_cast<int>(hw_threads) : 4, 1, 8);

    // Bounded double-buffered pinned staging for fast H2D DMA of resident MoE pools (respects pinned cap!)
    CudaStream load_stream(plan.device_index);
    PinnedBuffer load_pin_a, load_pin_b;
    size_t load_chunk_bytes = 0;
    {
        const uint64_t half_cap = std::min<uint64_t>(16ull << 20, plan.pinned_staging_cap_bytes / 2u);
        if (half_cap >= (2ull << 20)) {
            if (load_pin_a.allocate(static_cast<size_t>(half_cap)) == cudaSuccess &&
                load_pin_b.allocate(static_cast<size_t>(half_cap)) == cudaSuccess) {
                load_chunk_bytes = static_cast<size_t>(half_cap);
            } else {
                load_pin_a.reset();
                load_pin_b.reset();
            }
        }
    }

    auto copy_h2d_streamed = [&](DeviceBuffer& dst, const void* src, size_t nbytes) {
        if (dst.size() < nbytes) MODEL_CHECK_CUDA(dst.allocate(nbytes));
        if (nbytes == 0) return;
        if (load_chunk_bytes == 0 || nbytes < (1ull << 20)) {
            copy_h2d(dst, src, nbytes);
            return;
        }
        const uint8_t* sp = static_cast<const uint8_t*>(src);
        uint8_t* dp = static_cast<uint8_t*>(dst.data());
        size_t off = 0;
        int cur = 0;
        cudaEvent_t ev[2] = {nullptr, nullptr};
        MODEL_CHECK_CUDA(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
        MODEL_CHECK_CUDA(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
        bool in_flight[2] = {false, false};
        try {
            while (off < nbytes) {
                if (in_flight[cur]) {
                    MODEL_CHECK_CUDA(cudaEventSynchronize(ev[cur]));
                    in_flight[cur] = false;
                }
                const size_t chunk = std::min(load_chunk_bytes, nbytes - off);
                uint8_t* pbuf = (cur == 0) ? load_pin_a.as<uint8_t>() : load_pin_b.as<uint8_t>();
                std::memcpy(pbuf, sp + off, chunk);
                MODEL_CHECK_CUDA(cudaMemcpyAsync(dp + off, pbuf, chunk, cudaMemcpyHostToDevice, load_stream.get()));
                MODEL_CHECK_CUDA(cudaEventRecord(ev[cur], load_stream.get()));
                in_flight[cur] = true;
                off += chunk;
                cur ^= 1;
            }
            MODEL_CHECK_CUDA(load_stream.synchronize());
        } catch (...) {
            (void)cudaEventDestroy(ev[0]);
            (void)cudaEventDestroy(ev[1]);
            throw;
        }
        (void)cudaEventDestroy(ev[0]);
        (void)cudaEventDestroy(ev[1]);
    };

    // Reused CPU staging vectors across layers so host RAM never spikes!
    std::vector<uint32_t> stage_st;
    std::vector<float> stage_sru;
    std::vector<int8_t> stage_so;
    std::vector<int8_t> stage_si;
    std::vector<int8_t> tmp_signs;

    // Track the last backbone layer referencing each shard so completed shards can be unmapped
    // immediately (prevents full-checkpoint mmap RssFile accumulation during sequential loading).
    std::vector<int> shard_last_layer(ckpt.num_shards(), -1);
    constexpr const char* kLayerPfx = "model.language_model.layers.";
    const size_t kLayerPfxLen = std::strlen(kLayerPfx);
    for (const auto& t : ckpt.tensors()) {
        if (t.name.compare(0, kLayerPfxLen, kLayerPfx) != 0) continue;
        size_t pos = kLayerPfxLen;
        int li_idx = 0;
        bool has_digits = false;
        while (pos < t.name.size() && t.name[pos] >= '0' && t.name[pos] <= '9') {
            has_digits = true;
            li_idx = li_idx * 10 + (t.name[pos] - '0');
            if (li_idx >= num_layers) break;
            ++pos;
        }
        if (!has_digits || pos >= t.name.size() || t.name[pos] != '.' || li_idx < 0 || li_idx >= num_layers) {
            continue;
        }
        if (t.shard_idx >= 0 && static_cast<size_t>(t.shard_idx) < shard_last_layer.size()) {
            shard_last_layer[static_cast<size_t>(t.shard_idx)] =
                std::max(shard_last_layer[static_cast<size_t>(t.shard_idx)], li_idx);
        }
        if (!t.sign_in.empty()) {
            if (const ManifestTensor* st = ckpt.find_tensor(t.sign_in)) {
                if (st->shard_idx >= 0 && static_cast<size_t>(st->shard_idx) < shard_last_layer.size()) {
                    shard_last_layer[static_cast<size_t>(st->shard_idx)] =
                        std::max(shard_last_layer[static_cast<size_t>(st->shard_idx)], li_idx);
                }
            }
        }
    }
    for (size_t s = 0; s < shard_last_layer.size(); ++s) {
        if (shard_last_layer[s] < 0) ckpt.release_shard(static_cast<int>(s));
    }

    for (int li = 0; li < num_layers; ++li) {
        const auto& lp_plan = plan.layers[li];
        auto& layer = model->layers[li];
        layer.layer_idx = li;
        layer.is_linear_attn = lp_plan.is_linear_attn;

        std::string p = "model.language_model.layers." + std::to_string(li);
        layer.input_ln_w = upload_exact_as_dtype(ckpt.part_view(p + ".input_layernorm.weight", "data"), model->dtype);
        layer.post_attn_ln_w = upload_exact_as_dtype(ckpt.part_view(p + ".post_attention_layernorm.weight", "data"), model->dtype);

        const bool off_core = lp_plan.core_offloaded;
        if (layer.is_linear_attn) {
            auto& la = layer.lin;
            std::string qkv_tn = p + ".linear_attn.in_proj_qkv.weight";
            std::string z_tn = p + ".linear_attn.in_proj_z.weight";
            std::string o_tn = p + ".linear_attn.out_proj.weight";
            la.fused_qkvz = lp_plan.fuse_qkv_or_qkvz;
            if (la.fused_qkvz) {
                la.combined_qkvz = load_fused_linear_op(ckpt, {qkv_tn, z_tn}, sign_cache, off_core, &pinned_offload_rem);
            } else {
                la.in_proj_qkv = load_single_linear_op(ckpt, qkv_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
                la.in_proj_z = load_single_linear_op(ckpt, z_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
            }
            la.out_proj = load_single_linear_op(ckpt, o_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
            la.in_proj_a = upload_exact_as_dtype(ckpt.part_view(p + ".linear_attn.in_proj_a.weight", "data"), model->dtype);
            la.in_proj_b = upload_exact_as_dtype(ckpt.part_view(p + ".linear_attn.in_proj_b.weight", "data"), model->dtype);
            la.conv1d_w = upload_exact_as_dtype(ckpt.part_view(p + ".linear_attn.conv1d.weight", "data"), model->dtype);
            la.A_log = upload_exact_as_dtype(ckpt.part_view(p + ".linear_attn.A_log", "data"), DTYPE_FP32);
            la.dt_bias = upload_exact_as_dtype(ckpt.part_view(p + ".linear_attn.dt_bias", "data"), DTYPE_FP32);
            la.norm_w = upload_exact_as_dtype(ckpt.part_view(p + ".linear_attn.norm.weight", "data"), model->dtype);
        } else {
            auto& sa = layer.attn;
            std::string q_tn = p + ".self_attn.q_proj.weight";
            std::string k_tn = p + ".self_attn.k_proj.weight";
            std::string v_tn = p + ".self_attn.v_proj.weight";
            std::string o_tn = p + ".self_attn.o_proj.weight";
            sa.fused_qkv = lp_plan.fuse_qkv_or_qkvz;
            if (sa.fused_qkv) {
                sa.combined_qkv = load_fused_linear_op(ckpt, {q_tn, k_tn, v_tn}, sign_cache, off_core, &pinned_offload_rem);
            } else {
                sa.q_proj = load_single_linear_op(ckpt, q_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
                sa.k_proj = load_single_linear_op(ckpt, k_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
                sa.v_proj = load_single_linear_op(ckpt, v_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
            }
            sa.o_proj = load_single_linear_op(ckpt, o_tn, model->dtype, sign_cache, off_core, &pinned_offload_rem);
            sa.q_norm_w = upload_exact_as_dtype(ckpt.part_view(p + ".self_attn.q_norm.weight", "data"), model->dtype);
            sa.k_norm_w = upload_exact_as_dtype(ckpt.part_view(p + ".self_attn.k_norm.weight", "data"), model->dtype);
        }

        // MoE + Shared Expert
        auto& moe = layer.moe;
        moe.num_experts = num_experts;
        moe.top_k = cfg.text.num_experts_per_tok;
        moe.hidden = H;
        moe.inter = cfg.text.moe_intermediate_size;
        moe.fused_sh_gu = lp_plan.fuse_shared_gu;
        moe.sh_reuses_moe_a8 = lp_plan.shared_reuses_moe_a8;
        moe.resident = lp_plan.moe_resident;
        moe.lru_slots = lp_plan.moe_lru_slots;

        moe.gate_w = upload_exact_as_dtype(ckpt.part_view(p + ".mlp.gate.weight", "data"), model->dtype);
        moe.sgate_w = upload_exact_as_dtype(ckpt.part_view(p + ".mlp.shared_expert_gate.weight", "data"), model->dtype);

        std::string sh_g = p + ".mlp.shared_expert.gate_proj.weight";
        std::string sh_u = p + ".mlp.shared_expert.up_proj.weight";
        std::string sh_d = p + ".mlp.shared_expert.down_proj.weight";
        if (moe.fused_sh_gu) {
            moe.sh_gu = load_fused_linear_op(ckpt, {sh_g, sh_u}, sign_cache, off_core, &pinned_offload_rem);
        } else {
            moe.sh_g = load_single_linear_op(ckpt, sh_g, model->dtype, sign_cache, off_core, &pinned_offload_rem);
            moe.sh_u = load_single_linear_op(ckpt, sh_u, model->dtype, sign_cache, off_core, &pinned_offload_rem);
        }
        moe.sh_dn = load_single_linear_op(ckpt, sh_d, model->dtype, sign_cache, off_core, &pinned_offload_rem);

        auto pack_experts = [&](const std::string& proj, int expected_N, int expected_K,
                                int& code_id, int& rot_out, bool& per_exp,
                                size_t& words_per_exp_out,
                                DeviceBuffer& d_st, DeviceBuffer& d_sru, DeviceBuffer& d_so,
                                std::vector<uint32_t>& c_st, std::vector<float>& c_sru, std::vector<int8_t>& c_so,
                                std::shared_ptr<DeviceBuffer>* shared_si_out, DeviceBuffer* own_si_out,
                                std::vector<int8_t>* cpu_si_out) {
            std::string e0n = p + ".mlp.experts.0." + proj;
            const auto& e0 = ckpt.entry(e0n);
            if (e0.kind != "packed") {
                throw std::runtime_error(e0n + ": expected kind='packed', got " + e0.kind);
            }
            if (e0.shape.size() != 2 || e0.shape[0] != expected_N || e0.shape[1] != expected_K) {
                throw std::runtime_error(e0n + ": expert shape disagrees with config.json");
            }
            code_id = fitq2_code_from_name(e0.code.c_str());
            if (code_id < 0) throw std::runtime_error(e0n + ": unknown code " + e0.code);
            rot_out = e0.rot_out;
            int N = static_cast<int>(e0.shape[0]);
            int K = static_cast<int>(e0.shape[1]);
            int W = fitq2_code_words(code_id);
            size_t words_per_e = static_cast<size_t>(K / 16) * (N / 16) * W;
            words_per_exp_out = words_per_e;

            stage_st.resize(static_cast<size_t>(num_experts) * words_per_e);
            stage_sru.resize(static_cast<size_t>(num_experts) * N);
            if (rot_out > 1) stage_so.resize(static_cast<size_t>(num_experts) * N);

            std::string first_sk = e0.sign_in;
            std::atomic<bool> per_exp_atomic{false};
            std::mutex err_mtx;
            std::exception_ptr first_err;

            auto pack_range = [&](int e_begin, int e_end) {
                std::vector<int8_t> local_signs;
                try {
                    for (int e = e_begin; e < e_end; ++e) {
                        std::string tn = p + ".mlp.experts." + std::to_string(e) + "." + proj;
                        const auto& ent = ckpt.entry(tn);
                        // P0-06: Strictly validate every expert's shape, rot_in, and physical byte sizes!
                        if (ent.kind != "packed" || ent.code != e0.code || ent.rot_out != rot_out ||
                            ent.rot_in != e0.rot_in || ent.shape != e0.shape) {
                            throw std::runtime_error(tn + ": heterogeneous expert format/shape in layer " + std::to_string(li));
                        }
                        if (ent.sign_in != first_sk) per_exp_atomic.store(true, std::memory_order_relaxed);
                        auto sv = ckpt.part_view(tn, "streams");
                        auto sr = ckpt.part_view(tn, "s_row");
                        if (sv.nbytes != words_per_e * sizeof(uint32_t) || sr.nbytes != static_cast<size_t>(N) * sizeof(float)) {
                            throw std::runtime_error(tn + ": physical expert tensor byte size mismatch");
                        }
                        std::memcpy(stage_st.data() + static_cast<size_t>(e) * words_per_e, sv.data, sv.nbytes);
                        float uf = static_cast<float>(ent.unit);
                        float* dst_sru = stage_sru.data() + static_cast<size_t>(e) * N;
                        for (int i = 0; i < N; ++i) {
                            const float s_val = read_unaligned<float>(sr.data + static_cast<size_t>(i) * sizeof(float));
                            dst_sru[i] = static_cast<float>(static_cast<double>(s_val) * static_cast<double>(uf));
                        }
                        if (rot_out > 1) {
                            ckpt.unpack_signs_i8(tn, "out_signs", static_cast<size_t>(N), local_signs);
                            std::memcpy(stage_so.data() + static_cast<size_t>(e) * N, local_signs.data(), N);
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                }
            };

            const int n_workers = std::min(pack_threads, num_experts);
            if (n_workers <= 1) {
                pack_range(0, num_experts);
            } else {
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_workers - 1));
                const int per_t = (num_experts + n_workers - 1) / n_workers;
                for (int t = 1; t < n_workers; ++t) {
                    int b = t * per_t;
                    int e = std::min(num_experts, b + per_t);
                    if (b < e) workers.emplace_back(pack_range, b, e);
                }
                pack_range(0, std::min(num_experts, per_t));
                for (auto& w : workers) w.join();
            }
            if (first_err) std::rethrow_exception(first_err);
            per_exp = per_exp_atomic.load(std::memory_order_relaxed);

            if (moe.resident) {
                copy_h2d_streamed(d_st, stage_st.data(), stage_st.size() * sizeof(uint32_t));
                copy_h2d(d_sru, stage_sru.data(), stage_sru.size() * sizeof(float));
                if (rot_out > 1) copy_h2d(d_so, stage_so.data(), stage_so.size());
            } else {
                // Keep full expert pool in normal pageable CPU RAM (0 GPU VRAM, 0 pinned RAM bloat!)
                c_st = stage_st;
                c_sru = stage_sru;
                if (rot_out > 1) c_so = stage_so;
            }

            if (!per_exp && !first_sk.empty()) {
                auto shared_buf = get_shared_sign_in(ckpt, first_sk, sign_cache);
                if (shared_buf->size() != static_cast<size_t>(K)) {
                    throw std::runtime_error(e0n + ": shared sign_in vector length != K");
                }
                if (shared_si_out) {
                    *shared_si_out = shared_buf;
                } else if (own_si_out) {
                    ckpt.unpack_sign_vector_i8(first_sk, tmp_signs);
                    if (tmp_signs.size() != static_cast<size_t>(K)) {
                        throw std::runtime_error(e0n + ": sign_in vector length != K");
                    }
                    copy_h2d(*own_si_out, tmp_signs.data(), tmp_signs.size());
                }
            } else {
                stage_si.assign(static_cast<size_t>(num_experts) * K, 1);
                for (int e = 0; e < num_experts; ++e) {
                    std::string tn = p + ".mlp.experts." + std::to_string(e) + "." + proj;
                    const auto& ent = ckpt.entry(tn);
                    if (!ent.sign_in.empty()) {
                        ckpt.unpack_sign_vector_i8(ent.sign_in, tmp_signs);
                        if (tmp_signs.size() != static_cast<size_t>(K)) {
                            throw std::runtime_error(tn + ": per-expert sign_in vector length != K");
                        }
                        std::memcpy(stage_si.data() + static_cast<size_t>(e) * K, tmp_signs.data(), K);
                    }
                }
                if (shared_si_out) {
                    auto buf = std::make_shared<DeviceBuffer>();
                    copy_h2d(*buf, stage_si.data(), stage_si.size());
                    *shared_si_out = buf;
                } else if (own_si_out) {
                    if (moe.resident || !cpu_si_out) {
                        copy_h2d(*own_si_out, stage_si.data(), stage_si.size());
                    } else {
                        *cpu_si_out = stage_si;
                    }
                }
            }
        };

        pack_experts("gate_up", 2 * moe.inter, moe.hidden,
                     moe.gu_code_id, moe.gu_rot_out, moe.gu_per_expert_in,
                     moe.gu_words_per_exp,
                     moe.gu_streams, moe.gu_sru, moe.gu_so,
                     moe.cpu_gu_streams, moe.cpu_gu_sru, moe.cpu_gu_so,
                     &moe.gu_si, nullptr, nullptr);
        if (moe.gu_per_expert_in || !moe.gu_si || !moe.gu_si->data()) {
            throw std::runtime_error(
                "Layer " + std::to_string(li) + ": MoE gate_up experts must share a single sign_in vector");
        }
        pack_experts("down", moe.hidden, moe.inter,
                     moe.dn_code_id, moe.dn_rot_out, moe.dn_per_expert_in,
                     moe.dn_words_per_exp,
                     moe.dn_streams, moe.dn_sru, moe.dn_so,
                     moe.cpu_dn_streams, moe.cpu_dn_sru, moe.cpu_dn_so,
                     nullptr, &moe.dn_si, &moe.cpu_dn_si);

        if (progress) progress(li + 1, num_layers, "backbone_layers");
        for (size_t s = 0; s < shard_last_layer.size(); ++s) {
            if (shard_last_layer[s] == li) ckpt.release_shard(static_cast<int>(s));
        }
    }

    MODEL_CHECK_CUDA(cudaDeviceSynchronize());
    }
    release_unused_host_memory();
    return model;
}

} // namespace say_a::fitq2
