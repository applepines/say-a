// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure-CUDA Drama 3 Modded-DAC Audio Codec Backend (Zero cuDNN, Zero cuBLAS, Zero PyTorch).

#include "codec_internal.h"
#include "say_a/codec_ops.h"
#include "say_a/cuda_utils.h"
#include "say_a/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace say_a::fitq2::codec_detail {
namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Drama3Codec CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

inline size_t dtype_bytes(int dt) noexcept {
    return (dt == DTYPE_FP32) ? 4u : 2u;
}

struct GpuConv1d {
    int in_ch = 0;
    int out_ch = 0;
    int k = 1;
    int stride = 1;
    int dilation = 1;
    int left_pad = 0;
    DeviceBuffer weight; // [out_ch, k * in_ch] (dtype)
    DeviceBuffer bias;   // [out_ch] (dtype)
};

struct GpuDwConv1d {
    int ch = 0;
    int k = 7;
    DeviceBuffer weight; // [ch, k] (dtype)
    DeviceBuffer bias;   // [ch] (dtype)
};

struct GpuTConv1d {
    int in_ch = 0;
    int out_ch = 0;
    int k = 2;
    int stride = 2;
    int trim = 0;
    DeviceBuffer weight; // [k * out_ch, in_ch] (dtype)
    DeviceBuffer bias;   // [out_ch] (for overlap-add) OR [k * out_ch] duplicated (when trim == 0)
};

struct GpuResUnit {
    DeviceBuffer alpha1; // [C] FP32
    GpuConv1d conv1;     // k=7, dil
    DeviceBuffer alpha2; // [C] FP32
    GpuConv1d conv2;     // k=1
};

struct GpuLinear {
    int out_dim = 0;
    int in_dim = 0;
    DeviceBuffer weight; // [out_dim, in_dim] (dtype)
    DeviceBuffer bias;   // [out_dim] (dtype) or empty
};

struct GpuConvNeXt {
    GpuDwConv1d dwconv;
    DeviceBuffer norm_w; // [1024] FP32
    DeviceBuffer norm_b; // [1024] FP32
    GpuLinear pwconv1;   // 1024 -> 4096
    GpuLinear pwconv2;   // 4096 -> 1024
    DeviceBuffer gamma;  // [1024] FP32
};

struct GpuTransLayer {
    DeviceBuffer attn_norm_w; // [1024] FP32
    GpuLinear wqkv;           // 1024 -> 3072
    GpuLinear wo;             // 1024 -> 1024
    DeviceBuffer attn_gamma;  // [1024] FP32
    DeviceBuffer ffn_norm_w;  // [1024] FP32
    GpuLinear w13;            // 1024 -> 6144 ([w1; w3])
    GpuLinear w2;             // 3072 -> 1024
    DeviceBuffer ffn_gamma;   // [1024] FP32
};

struct GpuTransformer {
    int window_size = 128;
    std::vector<GpuTransLayer> layers;
    DeviceBuffer norm_w; // [1024] FP32
};

struct GpuEncBlock {
    GpuResUnit res[3];
    DeviceBuffer snake_alpha; // [in_ch] FP32
    GpuConv1d down_conv;      // in_ch -> out_ch, k=2*s, s=s
    bool has_trans = false;
    GpuTransformer trans;     // block 4 only (4 layers, win=512)
};

struct GpuRvqEncUnit {
    int vocab = 0;
    GpuConv1d in_proj;     // 1024 -> 8, k=1 (FP32)
    GpuConv1d out_proj;    // 8 -> 1024, k=1 (FP32)
    DeviceBuffer cb_raw;   // [vocab, 8] FP32
    DeviceBuffer cb_norm;  // [vocab, 8] FP32
};

struct GpuEncoderWeights {
    GpuConv1d in_conv;        // 1 -> 64, k=7
    GpuEncBlock blocks[4];
    DeviceBuffer out_snake;   // [1024] FP32
    GpuConv1d out_conv;       // 1024 -> 1024, k=3
    GpuConv1d ds_conv[2];     // 1024 -> 1024, k=2, s=2
    GpuConvNeXt ds_cnx[2];
    GpuTransformer pre_mod;   // 8L, win=128
    GpuRvqEncUnit sem_q;      // V=4096
    GpuRvqEncUnit res_q[kNumResCodebooks]; // 9 x V=1024
};

struct GpuRvqDecUnit {
    int vocab = 0;
    DeviceBuffer cb;       // [vocab, 8] (dec_dtype)
    GpuConv1d out_proj;    // 8 -> 1024, k=1 (dec_dtype)
};

struct GpuDecBlock {
    DeviceBuffer snake_alpha; // [in_ch] FP32
    GpuTConv1d tconv;         // in_ch -> out_ch, k=2*s, s=s
    GpuResUnit res[3];
};

struct GpuDecoderWeights {
    GpuRvqDecUnit sem_q;
    GpuRvqDecUnit res_q[kNumResCodebooks];
    GpuTransformer post_mod;  // 8L, win=128
    GpuTConv1d up_tconv[2];   // 1024 -> 1024, k=2, s=2, trim=0
    GpuConvNeXt up_cnx[2];
    GpuConv1d in_conv;        // 1024 -> 1536, k=7
    GpuDecBlock blocks[4];
    DeviceBuffer out_snake;   // [96] FP32
    GpuConv1d out_conv;       // 96 -> 1, k=7
};

class CudaCodecBackend final : public ICodecBackend {
public:
    void load(const SafetensorsFile& st, const CodecLoadOptions& opts) override {
        dev_ = opts.cuda_device;
        dec_dtype_ = opts.decode_fp32 ? DTYPE_FP32 : DTYPE_FP16;
        CudaDeviceGuard guard(dev_);
        cuda_check(guard.status(), "cudaSetDevice");
        stream_ = CudaStream(dev_);

        DeviceBuffer stage_f32;
        auto upload_as = [&](const std::vector<float>& host, int dst_dtype) -> DeviceBuffer {
            const size_t n = host.size();
            const size_t f32_bytes = n * sizeof(float);
            DeviceBuffer out(n * dtype_bytes(dst_dtype), dev_);
            if (dst_dtype == DTYPE_FP32) {
                cuda_check(cudaMemcpyAsync(out.data(), host.data(), f32_bytes, cudaMemcpyHostToDevice, stream_.get()), "H2D f32");
                cuda_check(stream_.synchronize(), "sync H2D f32");
                return out;
            }
            if (stage_f32.size() < f32_bytes) {
                cuda_check(stage_f32.allocate(f32_bytes, dev_), "alloc stage_f32");
            }
            cuda_check(cudaMemcpyAsync(stage_f32.data(), host.data(), f32_bytes, cudaMemcpyHostToDevice, stream_.get()), "H2D stage");
            cuda_check(codec_cast_buffer(stage_f32.data(), out.data(), n, DTYPE_FP32, dst_dtype, stream_.get()), "cast weight");
            cuda_check(stream_.synchronize(), "sync stage cast");
            return out;
        };

        auto load_conv1d = [&](const std::string& pfx, int in_c, int out_c, int k, int s, int dil, int dt) -> GpuConv1d {
            GpuConv1d c;
            c.in_ch = in_c;
            c.out_ch = out_c;
            c.k = k;
            c.stride = s;
            c.dilation = dil;
            c.left_pad = (k - 1) * dil + 1 - s;
            auto w = read_f32_tensor(st, pfx + ".weight", {out_c, in_c, k});
            auto b = read_f32_tensor(st, pfx + ".bias", {out_c});
            auto wp = permute_conv1d_weight(w, out_c, in_c, k);
            c.weight = upload_as(wp, dt);
            c.bias = upload_as(b, dt);
            return c;
        };

        auto load_dwconv = [&](const std::string& pfx, int ch, int k, int dt) -> GpuDwConv1d {
            GpuDwConv1d c;
            c.ch = ch;
            c.k = k;
            auto w = read_f32_tensor(st, pfx + ".weight", {ch, 1, k});
            auto b = read_f32_tensor(st, pfx + ".bias", {ch});
            c.weight = upload_as(w, dt);
            c.bias = upload_as(b, dt);
            return c;
        };

        auto load_tconv = [&](const std::string& pfx, int in_c, int out_c, int k, int s, int dt) -> GpuTConv1d {
            GpuTConv1d c;
            c.in_ch = in_c;
            c.out_ch = out_c;
            c.k = k;
            c.stride = s;
            c.trim = k - s;
            auto w = read_f32_tensor(st, pfx + ".weight", {in_c, out_c, k});
            auto b = read_f32_tensor(st, pfx + ".bias", {out_c});
            auto wp = permute_conv_transpose1d_weight(w, in_c, out_c, k);
            c.weight = upload_as(wp, dt);
            if (c.trim == 0) {
                // Zero-overlap k == s: duplicate bias across k slices for single GEMM!
                std::vector<float> bdup(static_cast<size_t>(k) * out_c);
                for (int p = 0; p < k; ++p) {
                    std::memcpy(bdup.data() + static_cast<size_t>(p) * out_c, b.data(), static_cast<size_t>(out_c) * sizeof(float));
                }
                c.bias = upload_as(bdup, dt);
            } else {
                c.bias = upload_as(b, dt);
            }
            return c;
        };

        auto load_linear = [&](const std::string& pfx, int out_d, int in_d, bool has_bias, int dt) -> GpuLinear {
            GpuLinear l;
            l.out_dim = out_d;
            l.in_dim = in_d;
            auto w = read_f32_tensor(st, pfx + ".weight", {out_d, in_d});
            l.weight = upload_as(w, dt);
            if (has_bias) {
                auto b = read_f32_tensor(st, pfx + ".bias", {out_d});
                l.bias = upload_as(b, dt);
            }
            return l;
        };

        auto load_res = [&](const std::string& pfx, int ch, int dil, int dt) -> GpuResUnit {
            GpuResUnit r;
            r.alpha1 = upload_as(read_f32_tensor(st, pfx + ".block.0.alpha", {1, ch, 1}), DTYPE_FP32);
            r.conv1 = load_conv1d(pfx + ".block.1.conv", ch, ch, 7, 1, dil, dt);
            r.alpha2 = upload_as(read_f32_tensor(st, pfx + ".block.2.alpha", {1, ch, 1}), DTYPE_FP32);
            r.conv2 = load_conv1d(pfx + ".block.3.conv", ch, ch, 1, 1, 1, dt);
            return r;
        };

        auto load_convnext = [&](const std::string& pfx, int dt) -> GpuConvNeXt {
            GpuConvNeXt c;
            c.dwconv = load_dwconv(pfx + ".dwconv.conv", kLatentDim, 7, dt);
            c.norm_w = upload_as(read_f32_tensor(st, pfx + ".norm.weight", {kLatentDim}), DTYPE_FP32);
            c.norm_b = upload_as(read_f32_tensor(st, pfx + ".norm.bias", {kLatentDim}), DTYPE_FP32);
            c.pwconv1 = load_linear(pfx + ".pwconv1", 4 * kLatentDim, kLatentDim, true, dt);
            c.pwconv2 = load_linear(pfx + ".pwconv2", kLatentDim, 4 * kLatentDim, true, dt);
            c.gamma = upload_as(read_f32_tensor(st, pfx + ".gamma", {kLatentDim}), DTYPE_FP32);
            return c;
        };

        auto load_trans = [&](const std::string& pfx, int n_layers, int win, int dt) -> GpuTransformer {
            GpuTransformer tr;
            tr.window_size = win;
            tr.layers.resize(static_cast<size_t>(n_layers));
            for (int l = 0; l < n_layers; ++l) {
                const std::string lp = pfx + ".layers." + std::to_string(l);
                auto& ly = tr.layers[static_cast<size_t>(l)];
                ly.attn_norm_w = upload_as(read_f32_tensor(st, lp + ".attention_norm.weight", {kLatentDim}), DTYPE_FP32);
                ly.wqkv = load_linear(lp + ".attention.wqkv", 3 * kLatentDim, kLatentDim, false, dt);
                ly.wo = load_linear(lp + ".attention.wo", kLatentDim, kLatentDim, false, dt);
                ly.attn_gamma = upload_as(read_f32_tensor(st, lp + ".attention_layer_scale.gamma", {kLatentDim}), DTYPE_FP32);
                ly.ffn_norm_w = upload_as(read_f32_tensor(st, lp + ".ffn_norm.weight", {kLatentDim}), DTYPE_FP32);
                auto w1 = read_f32_tensor(st, lp + ".feed_forward.w1.weight", {kTransFfnDim, kLatentDim});
                auto w3 = read_f32_tensor(st, lp + ".feed_forward.w3.weight", {kTransFfnDim, kLatentDim});
                std::vector<float> w13;
                w13.reserve(w1.size() + w3.size());
                w13.insert(w13.end(), w1.begin(), w1.end());
                w13.insert(w13.end(), w3.begin(), w3.end());
                ly.w13.out_dim = 2 * kTransFfnDim;
                ly.w13.in_dim = kLatentDim;
                ly.w13.weight = upload_as(w13, dt);
                ly.w2 = load_linear(lp + ".feed_forward.w2", kLatentDim, kTransFfnDim, false, dt);
                ly.ffn_gamma = upload_as(read_f32_tensor(st, lp + ".ffn_layer_scale.gamma", {kLatentDim}), DTYPE_FP32);
            }
            tr.norm_w = upload_as(read_f32_tensor(st, pfx + ".norm.weight", {kLatentDim}), DTYPE_FP32);
            return tr;
        };

        if (opts.load_encoder) {
            auto e = std::make_unique<GpuEncoderWeights>();
            e->in_conv = load_conv1d("encoder.block.0.conv", 1, 64, 7, 1, 1, DTYPE_FP32);
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "encoder.block." + std::to_string(b + 1);
                const int ic = kEncInCh[b];
                const int oc = kEncOutCh[b];
                const int s = kEncStrides[b];
                for (int r = 0; r < 3; ++r) {
                    e->blocks[b].res[r] = load_res(bp + ".block." + std::to_string(r), ic, kResDils[r], DTYPE_FP32);
                }
                e->blocks[b].snake_alpha = upload_as(read_f32_tensor(st, bp + ".block.3.alpha", {1, ic, 1}), DTYPE_FP32);
                e->blocks[b].down_conv = load_conv1d(bp + ".block.4.conv", ic, oc, 2 * s, s, 1, DTYPE_FP32);
                if (b == 3) {
                    e->blocks[b].has_trans = true;
                    e->blocks[b].trans = load_trans(bp + ".block.5", 4, 512, DTYPE_FP32);
                }
            }
            e->out_snake = upload_as(read_f32_tensor(st, "encoder.block.5.alpha", {1, kLatentDim, 1}), DTYPE_FP32);
            e->out_conv = load_conv1d("encoder.block.6.conv", kLatentDim, kLatentDim, 3, 1, 1, DTYPE_FP32);
            for (int i = 0; i < 2; ++i) {
                const std::string dp = "quantizer.downsample." + std::to_string(i);
                e->ds_conv[i] = load_conv1d(dp + ".0.conv", kLatentDim, kLatentDim, 2, 2, 1, DTYPE_FP32);
                e->ds_cnx[i] = load_convnext(dp + ".1", DTYPE_FP32);
            }
            e->pre_mod = load_trans("quantizer.pre_module", 8, 128, DTYPE_FP32);

            auto load_rvq_enc = [&](const std::string& pfx, int V) -> GpuRvqEncUnit {
                GpuRvqEncUnit u;
                u.vocab = V;
                u.in_proj = load_conv1d(pfx + ".in_proj", kLatentDim, kRvqDim, 1, 1, 1, DTYPE_FP32);
                u.out_proj = load_conv1d(pfx + ".out_proj", kRvqDim, kLatentDim, 1, 1, 1, DTYPE_FP32);
                auto cb = read_f32_tensor(st, pfx + ".codebook.weight", {V, kRvqDim});
                auto cbn = l2_normalize_rows(cb, V, kRvqDim);
                u.cb_raw = upload_as(cb, DTYPE_FP32);
                u.cb_norm = upload_as(cbn, DTYPE_FP32);
                return u;
            };
            e->sem_q = load_rvq_enc("quantizer.semantic_quantizer.quantizers.0", kSemVocab);
            for (int i = 0; i < kNumResCodebooks; ++i) {
                e->res_q[i] = load_rvq_enc("quantizer.quantizer.quantizers." + std::to_string(i), kResVocab);
            }
            enc_ = std::move(e);
        }

        if (opts.load_decoder) {
            auto d = std::make_unique<GpuDecoderWeights>();
            auto load_rvq_dec = [&](const std::string& pfx, int V) -> GpuRvqDecUnit {
                GpuRvqDecUnit u;
                u.vocab = V;
                auto cb = read_f32_tensor(st, pfx + ".codebook.weight", {V, kRvqDim});
                u.cb = upload_as(cb, dec_dtype_);
                u.out_proj = load_conv1d(pfx + ".out_proj", kRvqDim, kLatentDim, 1, 1, 1, dec_dtype_);
                return u;
            };
            d->sem_q = load_rvq_dec("quantizer.semantic_quantizer.quantizers.0", kSemVocab);
            for (int i = 0; i < kNumResCodebooks; ++i) {
                d->res_q[i] = load_rvq_dec("quantizer.quantizer.quantizers." + std::to_string(i), kResVocab);
            }
            d->post_mod = load_trans("quantizer.post_module", 8, 128, dec_dtype_);
            for (int i = 0; i < 2; ++i) {
                const std::string up = "quantizer.upsample." + std::to_string(i);
                d->up_tconv[i] = load_tconv(up + ".0.conv", kLatentDim, kLatentDim, 2, 2, dec_dtype_);
                d->up_cnx[i] = load_convnext(up + ".1", dec_dtype_);
            }
            d->in_conv = load_conv1d("decoder.model.0.conv", kLatentDim, 1536, 7, 1, 1, dec_dtype_);
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "decoder.model." + std::to_string(b + 1);
                const int ic = kDecInCh[b];
                const int oc = kDecOutCh[b];
                const int s = kDecStrides[b];
                d->blocks[b].snake_alpha = upload_as(read_f32_tensor(st, bp + ".block.0.alpha", {1, ic, 1}), DTYPE_FP32);
                d->blocks[b].tconv = load_tconv(bp + ".block.1.conv", ic, oc, 2 * s, s, dec_dtype_);
                for (int r = 0; r < 3; ++r) {
                    d->blocks[b].res[r] = load_res(bp + ".block." + std::to_string(r + 2), oc, kResDils[r], dec_dtype_);
                }
            }
            d->out_snake = upload_as(read_f32_tensor(st, "decoder.model.5.alpha", {1, 96, 1}), DTYPE_FP32);
            d->out_conv = load_conv1d("decoder.model.6.conv", 96, 1, 7, 1, 1, dec_dtype_);
            dec_ = std::move(d);
        }
    }

    void unload_encoder() override {
        CudaDeviceGuard guard(dev_);
        enc_.reset();
    }

    bool has_encoder() const noexcept override { return enc_ != nullptr; }
    bool has_decoder() const noexcept override { return dec_ != nullptr; }
    bool is_cuda() const noexcept override { return true; }
    int cuda_device() const noexcept override { return dev_; }

    std::string summary() const override {
#if defined(SAY_A_USE_HIP)
        const std::string pfx = "hip:";
#else
        const std::string pfx = "cuda:";
#endif
        return pfx + std::to_string(dev_) +
               " (enc=" + std::string(enc_ ? "fp32" : "off") +
               ", dec=" + std::string(dec_ ? (dec_dtype_ == DTYPE_FP32 ? "fp32" : "fp16+fp32snake") : "off") + ")";
    }

    EncodedCodes encode_pcm(const float* pcm, size_t num_samples) override {
        if (!enc_) throw std::runtime_error("Drama3Codec encoder is not loaded");
        if (num_samples == 0) return {};

        const auto t0 = std::chrono::steady_clock::now();
        CudaDeviceGuard guard(dev_);
        cuda_check(guard.status(), "cudaSetDevice encode");
        cudaStream_t s = stream_.get();

        const size_t pad = (kCodecHopLength - (num_samples % kCodecHopLength)) % kCodecHopLength;
        if (num_samples > static_cast<size_t>(INT32_MAX) - pad) {
            throw std::runtime_error("Audio too long for encoder");
        }
        const size_t T0 = num_samples + pad;

        // Reusable slabbed im2col scratch (~16 MiB cap)
        DeviceBuffer d_col;
        auto ensure_buf = [&](DeviceBuffer& buf, size_t bytes) {
            if (buf.size() < bytes) {
                cuda_check(buf.allocate(bytes, dev_), "alloc codec scratch");
            }
        };

        auto run_conv1d = [&](const GpuConv1d& c, const void* x, int T_in, void* y, int& T_out_ref) {
            int lp = 0;
            causal_conv1d_dims(T_in, c.k, c.stride, c.dilation, lp, T_out_ref);
            if (c.k == 1 && c.stride == 1) {
                constexpr int kSlab = 8192;
                for (int off = 0; off < T_out_ref; off += kSlab) {
                    const int m = std::min(kSlab, T_out_ref - off);
                    const char* xp = static_cast<const char*>(x) + static_cast<size_t>(off) * c.in_ch * 4;
                    char* yp = static_cast<char*>(y) + static_cast<size_t>(off) * c.out_ch * 4;
                    cuda_check(ops_dense_linear(xp, c.weight.data(), c.bias.data(), yp,
                                                m, c.out_ch, c.in_ch, DTYPE_FP32, DTYPE_FP32, s), "enc conv1x1");
                }
                return;
            }
            const int K_gemm = c.k * c.in_ch;
            const int max_slab = std::max(1, std::min(8192, static_cast<int>((16ULL << 20) / (static_cast<size_t>(K_gemm) * 4))));
            ensure_buf(d_col, static_cast<size_t>(std::min(max_slab, T_out_ref)) * K_gemm * 4);
            for (int off = 0; off < T_out_ref; off += max_slab) {
                const int m = std::min(max_slab, T_out_ref - off);
                cuda_check(codec_im2col_1d(x, nullptr, d_col.data(), T_in, c.in_ch, c.k,
                                           c.stride, c.dilation, lp, off, m, DTYPE_FP32, s), "enc im2col");
                char* yp = static_cast<char*>(y) + static_cast<size_t>(off) * c.out_ch * 4;
                cuda_check(ops_dense_linear(d_col.data(), c.weight.data(), c.bias.data(), yp,
                                            m, c.out_ch, K_gemm, DTYPE_FP32, DTYPE_FP32, s), "enc conv gemm");
            }
        };

        auto run_res = [&](const GpuResUnit& r, void* x, void* tmp1, void* tmp2, int T, int C) {
            cuda_check(codec_snake1d(x, r.alpha1.as<float>(), tmp1, T, C, DTYPE_FP32, s), "enc res snake1");
            int tout = 0;
            run_conv1d(r.conv1, tmp1, T, tmp2, tout);
            cuda_check(codec_snake1d(tmp2, r.alpha2.as<float>(), tmp2, T, C, DTYPE_FP32, s), "enc res snake2");
            run_conv1d(r.conv2, tmp2, T, tmp1, tout);
            cuda_check(ops_residual_add(x, tmp1, x, static_cast<size_t>(T) * C, DTYPE_FP32, s), "enc res add");
        };

        auto run_transformer = [&](const GpuTransformer& tr, void* x, int T) {
            DeviceBuffer h(static_cast<size_t>(T) * kLatentDim * 4, dev_);
            DeviceBuffer qkv(static_cast<size_t>(T) * 3 * kLatentDim * 4, dev_);
            DeviceBuffer q(static_cast<size_t>(T) * kLatentDim * 4, dev_);
            DeviceBuffer k(static_cast<size_t>(T) * kLatentDim * 4, dev_);
            DeviceBuffer v(static_cast<size_t>(T) * kLatentDim * 4, dev_);
            DeviceBuffer attn_out(static_cast<size_t>(T) * kLatentDim * 4, dev_);
            DeviceBuffer gu(static_cast<size_t>(T) * 2 * kTransFfnDim * 4, dev_);
            DeviceBuffer mid(static_cast<size_t>(T) * kTransFfnDim * 4, dev_);

            for (const auto& ly : tr.layers) {
                cuda_check(codec_rmsnorm_f32w(x, ly.attn_norm_w.as<float>(), h.data(), T, kLatentDim, kRmsEps, DTYPE_FP32, s), "enc tr norm1");
                cuda_check(ops_dense_linear(h.data(), ly.wqkv.weight.data(), nullptr, qkv.data(),
                                            T, 3 * kLatentDim, kLatentDim, DTYPE_FP32, DTYPE_FP32, s), "enc tr wqkv");
                cuda_check(codec_qkv_rope_split(qkv.data(), q.data(), k.data(), v.data(),
                                                T, kTransHeads, kTransHeadDim, 0, kRopeBase, DTYPE_FP32, s), "enc tr rope");
                cuda_check(codec_sliding_window_attn(q.data(), nullptr, nullptr, k.data(), v.data(), attn_out.data(),
                                                     T, kTransHeads, kTransHeadDim, 0, 0, 0, tr.window_size, DTYPE_FP32, s), "enc tr attn");
                cuda_check(ops_dense_linear(attn_out.data(), ly.wo.weight.data(), nullptr, h.data(),
                                            T, kLatentDim, kLatentDim, DTYPE_FP32, DTYPE_FP32, s), "enc tr wo");
                cuda_check(codec_layerscale_res_add(x, h.data(), ly.attn_gamma.as<float>(), x, T, kLatentDim, DTYPE_FP32, s), "enc tr ls1");

                cuda_check(codec_rmsnorm_f32w(x, ly.ffn_norm_w.as<float>(), h.data(), T, kLatentDim, kRmsEps, DTYPE_FP32, s), "enc tr norm2");
                cuda_check(ops_dense_linear(h.data(), ly.w13.weight.data(), nullptr, gu.data(),
                                            T, 2 * kTransFfnDim, kLatentDim, DTYPE_FP32, DTYPE_FP32, s), "enc tr w13");
                cuda_check(ops_silu_mul_split(gu.data(), mid.data(), T, kTransFfnDim, DTYPE_FP32, s), "enc tr silu");
                cuda_check(ops_dense_linear(mid.data(), ly.w2.weight.data(), nullptr, h.data(),
                                            T, kLatentDim, kTransFfnDim, DTYPE_FP32, DTYPE_FP32, s), "enc tr w2");
                cuda_check(codec_layerscale_res_add(x, h.data(), ly.ffn_gamma.as<float>(), x, T, kLatentDim, DTYPE_FP32, s), "enc tr ls2");
            }
            cuda_check(codec_rmsnorm_f32w(x, tr.norm_w.as<float>(), h.data(), T, kLatentDim, kRmsEps, DTYPE_FP32, s), "enc tr final norm");
            cuda_check(cudaMemcpyAsync(x, h.data(), static_cast<size_t>(T) * kLatentDim * 4, cudaMemcpyDeviceToDevice, s), "enc tr copy");
        };

        auto run_convnext = [&](const GpuConvNeXt& cnx, void* x, int T) {
            DeviceBuffer y(static_cast<size_t>(T) * kLatentDim * 4, dev_);
            DeviceBuffer h4(static_cast<size_t>(T) * 4 * kLatentDim * 4, dev_);
            cuda_check(codec_dwconv1d_causal(x, nullptr, cnx.dwconv.weight.data(), cnx.dwconv.bias.data(),
                                             y.data(), T, kLatentDim, 7, DTYPE_FP32, s), "enc cnx dw");
            cuda_check(codec_layernorm_1d(y.data(), cnx.norm_w.as<float>(), cnx.norm_b.as<float>(),
                                          y.data(), T, kLatentDim, kLayerNormEps, DTYPE_FP32, s), "enc cnx ln");
            cuda_check(ops_dense_linear(y.data(), cnx.pwconv1.weight.data(), cnx.pwconv1.bias.data(), h4.data(),
                                        T, 4 * kLatentDim, kLatentDim, DTYPE_FP32, DTYPE_FP32, s), "enc cnx pw1");
            cuda_check(codec_gelu_exact(h4.data(), h4.data(), static_cast<size_t>(T) * 4 * kLatentDim, DTYPE_FP32, s), "enc cnx gelu");
            cuda_check(ops_dense_linear(h4.data(), cnx.pwconv2.weight.data(), cnx.pwconv2.bias.data(), y.data(),
                                        T, kLatentDim, 4 * kLatentDim, DTYPE_FP32, DTYPE_FP32, s), "enc cnx pw2");
            cuda_check(codec_layerscale_res_add(x, y.data(), cnx.gamma.as<float>(), x, T, kLatentDim, DTYPE_FP32, s), "enc cnx add");
        };

        // Upload zero-padded audio [T0, 1]
        std::vector<float> padded_pcm(T0, 0.0f);
        std::memcpy(padded_pcm.data(), pcm, num_samples * sizeof(float));
        DeviceBuffer buf_a(T0 * sizeof(float), dev_);
        cuda_check(cudaMemcpyAsync(buf_a.data(), padded_pcm.data(), T0 * sizeof(float), cudaMemcpyHostToDevice, s), "H2D audio");
        cuda_check(stream_.synchronize(), "sync H2D audio");

        // encoder.block.0: 1 -> 64
        int T = static_cast<int>(T0);
        DeviceBuffer buf_b(static_cast<size_t>(T) * 64 * 4, dev_);
        int T_next = 0;
        run_conv1d(enc_->in_conv, buf_a.data(), T, buf_b.data(), T_next);
        buf_a = std::move(buf_b);
        T = T_next;

        // encoder.block.1..4
        DeviceBuffer tmp1, tmp2;
        for (int b = 0; b < 4; ++b) {
            const int ic = kEncInCh[b];
            const int oc = kEncOutCh[b];
            ensure_buf(tmp1, static_cast<size_t>(T) * ic * 4);
            ensure_buf(tmp2, static_cast<size_t>(T) * ic * 4);
            for (int r = 0; r < 3; ++r) {
                run_res(enc_->blocks[b].res[r], buf_a.data(), tmp1.data(), tmp2.data(), T, ic);
            }
            cuda_check(codec_snake1d(buf_a.data(), enc_->blocks[b].snake_alpha.as<float>(), buf_a.data(), T, ic, DTYPE_FP32, s), "enc blk snake");
            int lp = 0, tout = 0;
            causal_conv1d_dims(T, enc_->blocks[b].down_conv.k, enc_->blocks[b].down_conv.stride, 1, lp, tout);
            cuda_check(buf_b.allocate(static_cast<size_t>(tout) * oc * 4, dev_), "alloc enc down buf_b");
            run_conv1d(enc_->blocks[b].down_conv, buf_a.data(), T, buf_b.data(), T_next);
            buf_a = std::move(buf_b);
            T = T_next;
            if (enc_->blocks[b].has_trans) {
                tmp1.reset();
                tmp2.reset();
                run_transformer(enc_->blocks[b].trans, buf_a.data(), T);
            }
        }
        tmp1.reset();
        tmp2.reset();

        // encoder.block.5 (Snake) + encoder.block.6 (1024 -> 1024, k=3)
        cuda_check(codec_snake1d(buf_a.data(), enc_->out_snake.as<float>(), buf_a.data(), T, kLatentDim, DTYPE_FP32, s), "enc out snake");
        cuda_check(buf_b.allocate(static_cast<size_t>(T) * kLatentDim * 4, dev_), "alloc enc out buf_b");
        run_conv1d(enc_->out_conv, buf_a.data(), T, buf_b.data(), T_next);
        buf_a = std::move(buf_b);
        T = T_next;

        // quantizer.downsample.{0,1}
        for (int i = 0; i < 2; ++i) {
            int lp = 0, tout = 0;
            causal_conv1d_dims(T, 2, 2, 1, lp, tout);
            cuda_check(buf_b.allocate(static_cast<size_t>(tout) * kLatentDim * 4, dev_), "alloc enc ds buf_b");
            run_conv1d(enc_->ds_conv[i], buf_a.data(), T, buf_b.data(), T_next);
            buf_a = std::move(buf_b);
            T = T_next;
            run_convnext(enc_->ds_cnx[i], buf_a.data(), T);
        }

        // quantizer.pre_module (8L, win=128)
        run_transformer(enc_->pre_mod, buf_a.data(), T);

        // RVQ Encode: semantic (1 x 4096) + residual (9 x 1024)
        DeviceBuffer d_ze(static_cast<size_t>(T) * kRvqDim * 4, dev_);
        DeviceBuffer d_emb(static_cast<size_t>(T) * kRvqDim * 4, dev_);
        DeviceBuffer d_zq(static_cast<size_t>(T) * kLatentDim * 4, dev_);
        DeviceBuffer d_codes(static_cast<size_t>(kCodecNumCodebooks) * T * sizeof(int32_t), dev_);

        auto run_rvq_step = [&](const GpuRvqEncUnit& u, int cb_idx) {
            cuda_check(ops_dense_linear(buf_a.data(), u.in_proj.weight.data(), u.in_proj.bias.data(), d_ze.data(),
                                        T, kRvqDim, kLatentDim, DTYPE_FP32, DTYPE_FP32, s), "rvq in_proj");
            int32_t* c_dst = d_codes.as<int32_t>() + static_cast<size_t>(cb_idx) * T;
            cuda_check(codec_rvq_encode_argmax(d_ze.as<float>(), u.cb_norm.as<float>(), u.cb_raw.as<float>(),
                                               c_dst, d_emb.as<float>(), T, u.vocab, s), "rvq argmax");
            cuda_check(ops_dense_linear(d_emb.data(), u.out_proj.weight.data(), u.out_proj.bias.data(), d_zq.data(),
                                        T, kLatentDim, kRvqDim, DTYPE_FP32, DTYPE_FP32, s), "rvq out_proj");
            cuda_check(codec_sub_f32_inplace(buf_a.as<float>(), d_zq.as<float>(),
                                             static_cast<size_t>(T) * kLatentDim, s), "rvq sub");
        };

        run_rvq_step(enc_->sem_q, 0);
        for (int i = 0; i < kNumResCodebooks; ++i) {
            run_rvq_step(enc_->res_q[i], 1 + i);
        }

        EncodedCodes res;
        res.num_codebooks = kCodecNumCodebooks;
        res.num_frames = T;
        res.codes.resize(static_cast<size_t>(kCodecNumCodebooks) * T);
        cuda_check(cudaMemcpyAsync(res.codes.data(), d_codes.data(),
                                   res.codes.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "D2H codes");
        cuda_check(stream_.synchronize(), "sync encode");
        res.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    struct GpuStreamState {
        static constexpr int kKvHistLen = 127;
        std::vector<DeviceBuffer> kv_k;
        std::vector<DeviceBuffer> kv_v;
        DeviceBuffer up_hist[2];
        DeviceBuffer in_conv_hist;
        DeviceBuffer blk_tprev[4];
        DeviceBuffer blk_rhist[4][3];
        DeviceBuffer out_conv_hist;

        DeviceBuffer d_col, d_hist_tmp, d_tconv_xin, d_tconv_col;
        DeviceBuffer d_codes_chunk, d_rvq_emb, d_rvq_part, d_rvq_sum;
        DeviceBuffer d_tr_h, d_tr_qkv, d_tr_q, d_tr_k, d_tr_v, d_tr_attn, d_tr_gu, d_tr_mid;
        DeviceBuffer d_up_cnx_y, d_up_cnx_h4;
        DeviceBuffer d_buf_a, d_buf_b, d_res_t1, d_res_t2;
        DeviceBuffer d_wav_f32;
        std::vector<int32_t> h_codes_chunk;

        int max_T = 0;
        int f0 = 0;
    };

    void begin_decode_stream(int max_chunk_frames) override {
        if (!dec_) throw std::runtime_error("Drama3Codec decoder is not loaded");
        if (max_chunk_frames <= 0) max_chunk_frames = 16;

        CudaDeviceGuard guard(dev_);
        cuda_check(guard.status(), "cudaSetDevice begin_decode_stream");
        cudaStream_t s = stream_.get();
        const int dt = dec_dtype_;
        const size_t esz = dtype_bytes(dt);

        auto st = std::make_unique<GpuStreamState>();
        st->max_T = max_chunk_frames;
        st->f0 = 0;

        constexpr int kKvHistLen = GpuStreamState::kKvHistLen;
        st->kv_k.resize(8);
        st->kv_v.resize(8);
        for (int l = 0; l < 8; ++l) {
            cuda_check(st->kv_k[l].allocate(static_cast<size_t>(kKvHistLen) * kLatentDim * esz, dev_), "alloc kv_k");
            cuda_check(st->kv_v[l].allocate(static_cast<size_t>(kKvHistLen) * kLatentDim * esz, dev_), "alloc kv_v");
            cuda_check(cudaMemsetAsync(st->kv_k[l].data(), 0, st->kv_k[l].size(), s), "zero kv_k");
            cuda_check(cudaMemsetAsync(st->kv_v[l].data(), 0, st->kv_v[l].size(), s), "zero kv_v");
        }
        for (int i = 0; i < 2; ++i) {
            cuda_check(st->up_hist[i].allocate(6u * kLatentDim * esz, dev_), "alloc up_hist");
            cuda_check(cudaMemsetAsync(st->up_hist[i].data(), 0, st->up_hist[i].size(), s), "zero up_hist");
        }
        cuda_check(st->in_conv_hist.allocate(6u * kLatentDim * esz, dev_), "alloc in_conv_hist");
        cuda_check(cudaMemsetAsync(st->in_conv_hist.data(), 0, st->in_conv_hist.size(), s), "zero in_conv_hist");

        for (int b = 0; b < 4; ++b) {
            cuda_check(st->blk_tprev[b].allocate(static_cast<size_t>(kDecInCh[b]) * esz, dev_), "alloc tprev");
            cuda_check(cudaMemsetAsync(st->blk_tprev[b].data(), 0, st->blk_tprev[b].size(), s), "zero tprev");
            for (int r = 0; r < 3; ++r) {
                const int lp = 6 * kResDils[r];
                cuda_check(st->blk_rhist[b][r].allocate(static_cast<size_t>(lp) * kDecOutCh[b] * esz, dev_), "alloc rhist");
                cuda_check(cudaMemsetAsync(st->blk_rhist[b][r].data(), 0, st->blk_rhist[b][r].size(), s), "zero rhist");
            }
        }
        cuda_check(st->out_conv_hist.allocate(6u * 96 * esz, dev_), "alloc out_hist");
        cuda_check(cudaMemsetAsync(st->out_conv_hist.data(), 0, st->out_conv_hist.size(), s), "zero out_hist");

        const int max_T = st->max_T;
        cuda_check(st->d_codes_chunk.allocate(static_cast<size_t>(kCodecNumCodebooks) * max_T * sizeof(int32_t), dev_), "alloc codes");
        cuda_check(st->d_rvq_emb.allocate(static_cast<size_t>(max_T) * kRvqDim * esz, dev_), "alloc rvq_emb");
        cuda_check(st->d_rvq_part.allocate(static_cast<size_t>(max_T) * kLatentDim * sizeof(float), dev_), "alloc rvq_part");
        cuda_check(st->d_rvq_sum.allocate(static_cast<size_t>(max_T) * kLatentDim * sizeof(float), dev_), "alloc rvq_sum");
        cuda_check(st->d_tr_h.allocate(static_cast<size_t>(max_T) * kLatentDim * esz, dev_), "alloc tr_h");
        cuda_check(st->d_tr_qkv.allocate(static_cast<size_t>(max_T) * 3 * kLatentDim * esz, dev_), "alloc tr_qkv");
        cuda_check(st->d_tr_q.allocate(static_cast<size_t>(max_T) * kLatentDim * esz, dev_), "alloc tr_q");
        cuda_check(st->d_tr_k.allocate(static_cast<size_t>(max_T) * kLatentDim * esz, dev_), "alloc tr_k");
        cuda_check(st->d_tr_v.allocate(static_cast<size_t>(max_T) * kLatentDim * esz, dev_), "alloc tr_v");
        cuda_check(st->d_tr_attn.allocate(static_cast<size_t>(max_T) * kLatentDim * esz, dev_), "alloc tr_attn");
        cuda_check(st->d_tr_gu.allocate(static_cast<size_t>(max_T) * 2 * kTransFfnDim * esz, dev_), "alloc tr_gu");
        cuda_check(st->d_tr_mid.allocate(static_cast<size_t>(max_T) * kTransFfnDim * esz, dev_), "alloc tr_mid");
        cuda_check(st->d_wav_f32.allocate(static_cast<size_t>(max_T) * kCodecHopLength * sizeof(float), dev_), "alloc wav");
        st->h_codes_chunk.resize(static_cast<size_t>(kCodecNumCodebooks) * max_T);

        cuda_check(stream_.synchronize(), "sync begin_decode_stream");
        stream_state_ = std::move(st);
    }

    void end_decode_stream() override {
        stream_state_.reset();
    }

    DecodedAudio decode_stream_chunk_strided(
        const int32_t* codes,
        int num_codebooks,
        int T,
        int src_stride,
        int src_offset
    ) {
        if (!dec_) throw std::runtime_error("Drama3Codec decoder is not loaded");
        if (!stream_state_) throw std::runtime_error("begin_decode_stream() must be called first");
        if (num_codebooks != kCodecNumCodebooks) {
            throw std::invalid_argument("Expected 10 codebooks, got " + std::to_string(num_codebooks));
        }
        DecodedAudio out;
        out.sample_rate = kCodecSampleRate;
        if (T <= 0) return out;
        if (T > stream_state_->max_T) {
            throw std::invalid_argument("decode_stream_chunk T exceeds max_chunk_frames");
        }

        const auto t0 = std::chrono::steady_clock::now();
        CudaDeviceGuard guard(dev_);
        cuda_check(guard.status(), "cudaSetDevice decode_stream_chunk");
        cudaStream_t s = stream_.get();
        const int dt = dec_dtype_;
        const size_t esz = dtype_bytes(dt);
        auto& st = *stream_state_;
        constexpr int kKvHistLen = GpuStreamState::kKvHistLen;

        auto ensure = [&](DeviceBuffer& buf, size_t bytes) {
            if (buf.size() < bytes) cuda_check(buf.allocate(bytes, dev_), "alloc dec scratch");
        };

        auto update_hist = [&](DeviceBuffer& hist, const void* x, int hist_len, int T_in, int C) {
            const size_t bytes = static_cast<size_t>(hist_len) * C * esz;
            ensure(st.d_hist_tmp, bytes);
            cuda_check(codec_update_hist_1d(hist.data(), x, st.d_hist_tmp.data(), hist_len, T_in, C, dt, s), "update hist");
            cuda_check(cudaMemcpyAsync(hist.data(), st.d_hist_tmp.data(), bytes, cudaMemcpyDeviceToDevice, s), "copy hist");
        };

        auto run_causal_conv1d = [&](const GpuConv1d& c, const void* x, DeviceBuffer* hist, int T_in, void* y) {
            if (c.k == 1 && c.stride == 1) {
                constexpr int kSlab = 8192;
                for (int off = 0; off < T_in; off += kSlab) {
                    const int m = std::min(kSlab, T_in - off);
                    const char* xp = static_cast<const char*>(x) + static_cast<size_t>(off) * c.in_ch * esz;
                    char* yp = static_cast<char*>(y) + static_cast<size_t>(off) * c.out_ch * esz;
                    cuda_check(ops_dense_linear(xp, c.weight.data(), c.bias.data(), yp,
                                                m, c.out_ch, c.in_ch, dt, dt, s), "dec conv1x1");
                }
                return;
            }
            const int K_gemm = c.k * c.in_ch;
            const int max_slab = std::max(1, std::min(4096, static_cast<int>((16ULL << 20) / (static_cast<size_t>(K_gemm) * esz))));
            ensure(st.d_col, static_cast<size_t>(std::min(max_slab, T_in)) * K_gemm * esz);
            for (int off = 0; off < T_in; off += max_slab) {
                const int m = std::min(max_slab, T_in - off);
                cuda_check(codec_im2col_1d(x, hist ? hist->data() : nullptr, st.d_col.data(),
                                           T_in, c.in_ch, c.k, 1, c.dilation, c.left_pad, off, m, dt, s), "dec im2col");
                char* yp = static_cast<char*>(y) + static_cast<size_t>(off) * c.out_ch * esz;
                cuda_check(ops_dense_linear(st.d_col.data(), c.weight.data(), c.bias.data(), yp,
                                            m, c.out_ch, K_gemm, dt, dt, s), "dec conv gemm");
            }
            if (hist && c.left_pad > 0) {
                update_hist(*hist, x, c.left_pad, T_in, c.in_ch);
            }
        };

        auto run_tconv_block = [&](const GpuTConv1d& tc, const void* x, DeviceBuffer& prev_x, int T_in, void* y) {
            const size_t row_bytes = static_cast<size_t>(tc.in_ch) * esz;
            ensure(st.d_tconv_xin, static_cast<size_t>(T_in + 1) * row_bytes);
            cuda_check(cudaMemcpyAsync(st.d_tconv_xin.data(), prev_x.data(), row_bytes, cudaMemcpyDeviceToDevice, s), "tconv prev");
            cuda_check(cudaMemcpyAsync(static_cast<char*>(st.d_tconv_xin.data()) + row_bytes, x,
                                       static_cast<size_t>(T_in) * row_bytes, cudaMemcpyDeviceToDevice, s), "tconv x");
            cuda_check(cudaMemcpyAsync(prev_x.data(),
                                       static_cast<const char*>(x) + static_cast<size_t>(T_in - 1) * row_bytes,
                                       row_bytes, cudaMemcpyDeviceToDevice, s), "tconv save prev");

            const int N_col = tc.k * tc.out_ch;
            const int max_slab = std::max(1, std::min(4096, static_cast<int>((16ULL << 20) / (static_cast<size_t>(N_col) * esz)) - 1));
            ensure(st.d_tconv_col, static_cast<size_t>(std::min(max_slab, T_in) + 1) * N_col * esz);
            for (int off = 0; off < T_in; off += max_slab) {
                const int m = std::min(max_slab, T_in - off);
                const char* x_slab = static_cast<const char*>(st.d_tconv_xin.data()) + static_cast<size_t>(off) * row_bytes;
                cuda_check(ops_dense_linear(x_slab, tc.weight.data(), nullptr, st.d_tconv_col.data(),
                                            m + 1, N_col, tc.in_ch, dt, dt, s), "dec tconv gemm");
                char* y_slab = static_cast<char*>(y) + static_cast<size_t>(off) * tc.stride * tc.out_ch * esz;
                cuda_check(codec_tconv_overlap_add(st.d_tconv_col.data(), tc.bias.data(), y_slab,
                                                   m, tc.stride, tc.out_ch, dt, s), "dec tconv oa");
            }
        };

        const int f0 = st.f0;
        for (int cb = 0; cb < kCodecNumCodebooks; ++cb) {
            std::memcpy(st.h_codes_chunk.data() + static_cast<size_t>(cb) * T,
                        codes + static_cast<size_t>(cb) * src_stride + src_offset,
                        static_cast<size_t>(T) * sizeof(int32_t));
        }
        cuda_check(cudaMemcpyAsync(st.d_codes_chunk.data(), st.h_codes_chunk.data(),
                                   static_cast<size_t>(kCodecNumCodebooks) * T * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s), "H2D chunk codes");
        cuda_check(stream_.synchronize(), "sync H2D chunk codes");

        // 1) RVQ Decode sum (in FP32, then cast to dec_dtype_)
        cuda_check(cudaMemsetAsync(st.d_rvq_sum.data(), 0, static_cast<size_t>(T) * kLatentDim * sizeof(float), s), "zero rvq_sum");
        auto add_rvq = [&](const GpuRvqDecUnit& u, int cb_idx) {
            const int32_t* c_ptr = st.d_codes_chunk.as<int32_t>() + static_cast<size_t>(cb_idx) * T;
            cuda_check(codec_rvq_decode_gather(c_ptr, u.cb.data(), st.d_rvq_emb.data(), T, u.vocab, dt, s), "rvq gather");
            cuda_check(ops_dense_linear(st.d_rvq_emb.data(), u.out_proj.weight.data(), u.out_proj.bias.data(),
                                        st.d_rvq_part.data(), T, kLatentDim, kRvqDim, dt, DTYPE_FP32, s), "rvq out_proj");
            cuda_check(ops_residual_add(st.d_rvq_sum.data(), st.d_rvq_part.data(), st.d_rvq_sum.data(),
                                        static_cast<size_t>(T) * kLatentDim, DTYPE_FP32, s), "rvq add");
        };
        add_rvq(dec_->sem_q, 0);
        for (int i = 0; i < kNumResCodebooks; ++i) add_rvq(dec_->res_q[i], 1 + i);

        ensure(st.d_buf_a, static_cast<size_t>(T) * kLatentDim * esz);
        cuda_check(codec_cast_buffer(st.d_rvq_sum.data(), st.d_buf_a.data(),
                                     static_cast<size_t>(T) * kLatentDim, DTYPE_FP32, dt, s), "cast z");

        // 2) Streaming post_module (8L, win=128, right-aligned KV history)
        const int valid_hist = std::min(f0, kKvHistLen);
        for (int l = 0; l < 8; ++l) {
            const auto& ly = dec_->post_mod.layers[static_cast<size_t>(l)];
            cuda_check(codec_rmsnorm_f32w(st.d_buf_a.data(), ly.attn_norm_w.as<float>(), st.d_tr_h.data(),
                                          T, kLatentDim, kRmsEps, dt, s), "dec post norm1");
            cuda_check(ops_dense_linear(st.d_tr_h.data(), ly.wqkv.weight.data(), nullptr, st.d_tr_qkv.data(),
                                        T, 3 * kLatentDim, kLatentDim, dt, dt, s), "dec post wqkv");
            cuda_check(codec_qkv_rope_split(st.d_tr_qkv.data(), st.d_tr_q.data(), st.d_tr_k.data(), st.d_tr_v.data(),
                                            T, kTransHeads, kTransHeadDim, f0, kRopeBase, dt, s), "dec post rope");
            cuda_check(codec_sliding_window_attn(st.d_tr_q.data(), st.kv_k[l].data(), st.kv_v[l].data(),
                                                 st.d_tr_k.data(), st.d_tr_v.data(), st.d_tr_attn.data(),
                                                 T, kTransHeads, kTransHeadDim, kKvHistLen, valid_hist,
                                                 f0, dec_->post_mod.window_size, dt, s), "dec post attn");
            update_hist(st.kv_k[l], st.d_tr_k.data(), kKvHistLen, T, kLatentDim);
            update_hist(st.kv_v[l], st.d_tr_v.data(), kKvHistLen, T, kLatentDim);

            cuda_check(ops_dense_linear(st.d_tr_attn.data(), ly.wo.weight.data(), nullptr, st.d_tr_h.data(),
                                        T, kLatentDim, kLatentDim, dt, dt, s), "dec post wo");
            cuda_check(codec_layerscale_res_add(st.d_buf_a.data(), st.d_tr_h.data(), ly.attn_gamma.as<float>(),
                                                st.d_buf_a.data(), T, kLatentDim, dt, s), "dec post ls1");

            cuda_check(codec_rmsnorm_f32w(st.d_buf_a.data(), ly.ffn_norm_w.as<float>(), st.d_tr_h.data(),
                                          T, kLatentDim, kRmsEps, dt, s), "dec post norm2");
            cuda_check(ops_dense_linear(st.d_tr_h.data(), ly.w13.weight.data(), nullptr, st.d_tr_gu.data(),
                                        T, 2 * kTransFfnDim, kLatentDim, dt, dt, s), "dec post w13");
            cuda_check(ops_silu_mul_split(st.d_tr_gu.data(), st.d_tr_mid.data(), T, kTransFfnDim, dt, s), "dec post silu");
            cuda_check(ops_dense_linear(st.d_tr_mid.data(), ly.w2.weight.data(), nullptr, st.d_tr_h.data(),
                                        T, kLatentDim, kTransFfnDim, dt, dt, s), "dec post w2");
            cuda_check(codec_layerscale_res_add(st.d_buf_a.data(), st.d_tr_h.data(), ly.ffn_gamma.as<float>(),
                                                st.d_buf_a.data(), T, kLatentDim, dt, s), "dec post ls2");
        }
        cuda_check(codec_rmsnorm_f32w(st.d_buf_a.data(), dec_->post_mod.norm_w.as<float>(), st.d_tr_h.data(),
                                      T, kLatentDim, kRmsEps, dt, s), "dec post norm");
        cuda_check(cudaMemcpyAsync(st.d_buf_a.data(), st.d_tr_h.data(),
                                   static_cast<size_t>(T) * kLatentDim * esz, cudaMemcpyDeviceToDevice, s), "dec post copy");

        // 3) quantizer.upsample.{0,1}
        int cur_T = T;
        for (int i = 0; i < 2; ++i) {
            const int nxt_T = cur_T * 2;
            ensure(st.d_buf_b, static_cast<size_t>(nxt_T) * kLatentDim * esz);
            cuda_check(ops_dense_linear(st.d_buf_a.data(), dec_->up_tconv[i].weight.data(), dec_->up_tconv[i].bias.data(),
                                        st.d_buf_b.data(), cur_T, 2 * kLatentDim, kLatentDim, dt, dt, s), "dec up tconv");
            std::swap(st.d_buf_a, st.d_buf_b);
            cur_T = nxt_T;

            const auto& cnx = dec_->up_cnx[i];
            ensure(st.d_up_cnx_y, static_cast<size_t>(cur_T) * kLatentDim * esz);
            ensure(st.d_up_cnx_h4, static_cast<size_t>(cur_T) * 4 * kLatentDim * esz);
            cuda_check(codec_dwconv1d_causal(st.d_buf_a.data(), st.up_hist[i].data(), cnx.dwconv.weight.data(),
                                             cnx.dwconv.bias.data(), st.d_up_cnx_y.data(), cur_T, kLatentDim, 7, dt, s), "dec up dw");
            update_hist(st.up_hist[i], st.d_buf_a.data(), 6, cur_T, kLatentDim);
            cuda_check(codec_layernorm_1d(st.d_up_cnx_y.data(), cnx.norm_w.as<float>(), cnx.norm_b.as<float>(),
                                          st.d_up_cnx_y.data(), cur_T, kLatentDim, kLayerNormEps, dt, s), "dec up ln");
            cuda_check(ops_dense_linear(st.d_up_cnx_y.data(), cnx.pwconv1.weight.data(), cnx.pwconv1.bias.data(),
                                        st.d_up_cnx_h4.data(), cur_T, 4 * kLatentDim, kLatentDim, dt, dt, s), "dec up pw1");
            cuda_check(codec_gelu_exact(st.d_up_cnx_h4.data(), st.d_up_cnx_h4.data(),
                                        static_cast<size_t>(cur_T) * 4 * kLatentDim, dt, s), "dec up gelu");
            cuda_check(ops_dense_linear(st.d_up_cnx_h4.data(), cnx.pwconv2.weight.data(), cnx.pwconv2.bias.data(),
                                        st.d_up_cnx_y.data(), cur_T, kLatentDim, 4 * kLatentDim, dt, dt, s), "dec up pw2");
            cuda_check(codec_layerscale_res_add(st.d_buf_a.data(), st.d_up_cnx_y.data(), cnx.gamma.as<float>(),
                                                st.d_buf_a.data(), cur_T, kLatentDim, dt, s), "dec up add");
        }

        // 4) decoder.model.0 (1024 -> 1536, k=7)
        ensure(st.d_buf_b, static_cast<size_t>(cur_T) * 1536 * esz);
        run_causal_conv1d(dec_->in_conv, st.d_buf_a.data(), &st.in_conv_hist, cur_T, st.d_buf_b.data());
        std::swap(st.d_buf_a, st.d_buf_b);

        // 5) decoder.model.1..4 (4 DecoderBlocks)
        for (int b = 0; b < 4; ++b) {
            const int ic = kDecInCh[b];
            const int oc = kDecOutCh[b];
            const int st_s = kDecStrides[b];
            cuda_check(codec_snake1d(st.d_buf_a.data(), dec_->blocks[b].snake_alpha.as<float>(),
                                     st.d_buf_a.data(), cur_T, ic, dt, s), "dec blk snake");
            const int nxt_T = cur_T * st_s;
            ensure(st.d_buf_b, static_cast<size_t>(nxt_T) * oc * esz);
            run_tconv_block(dec_->blocks[b].tconv, st.d_buf_a.data(), st.blk_tprev[b], cur_T, st.d_buf_b.data());
            std::swap(st.d_buf_a, st.d_buf_b);
            cur_T = nxt_T;

            ensure(st.d_res_t1, static_cast<size_t>(cur_T) * oc * esz);
            ensure(st.d_res_t2, static_cast<size_t>(cur_T) * oc * esz);
            for (int r = 0; r < 3; ++r) {
                const auto& ru = dec_->blocks[b].res[r];
                cuda_check(codec_snake1d(st.d_buf_a.data(), ru.alpha1.as<float>(), st.d_res_t1.data(), cur_T, oc, dt, s), "dec res snake1");
                run_causal_conv1d(ru.conv1, st.d_res_t1.data(), &st.blk_rhist[b][r], cur_T, st.d_res_t2.data());
                cuda_check(codec_snake1d(st.d_res_t2.data(), ru.alpha2.as<float>(), st.d_res_t2.data(), cur_T, oc, dt, s), "dec res snake2");
                run_causal_conv1d(ru.conv2, st.d_res_t2.data(), nullptr, cur_T, st.d_res_t1.data());
                cuda_check(ops_residual_add(st.d_buf_a.data(), st.d_res_t1.data(), st.d_buf_a.data(),
                                            static_cast<size_t>(cur_T) * oc, dt, s), "dec res add");
            }
        }

        // 6) decoder.model.5 (Snake) + decoder.model.6 (96 -> 1, k=7) + tanh -> FP32
        cuda_check(codec_snake1d(st.d_buf_a.data(), dec_->out_snake.as<float>(), st.d_buf_a.data(), cur_T, 96, dt, s), "dec out snake");
        ensure(st.d_buf_b, static_cast<size_t>(cur_T) * esz);
        run_causal_conv1d(dec_->out_conv, st.d_buf_a.data(), &st.out_conv_hist, cur_T, st.d_buf_b.data());
        cuda_check(codec_tanh_f32(st.d_buf_b.data(), st.d_wav_f32.as<float>(), static_cast<size_t>(cur_T), dt, s), "dec tanh");

        out.samples.resize(static_cast<size_t>(cur_T));
        cuda_check(cudaMemcpyAsync(out.samples.data(), st.d_wav_f32.data(),
                                   static_cast<size_t>(cur_T) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s), "D2H wav chunk");
        cuda_check(stream_.synchronize(), "sync decode chunk");
        st.f0 += T;
        out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    DecodedAudio decode_stream_chunk(const int32_t* codes, int num_codebooks, int num_frames) override {
        return decode_stream_chunk_strided(codes, num_codebooks, num_frames, num_frames, 0);
    }

    DecodedAudio decode_codes(
        const int32_t* codes,
        int num_codebooks,
        int num_frames,
        int chunk_frames
    ) override {
        if (!dec_) throw std::runtime_error("Drama3Codec decoder is not loaded");
        if (num_codebooks != kCodecNumCodebooks) {
            throw std::invalid_argument("Expected 10 codebooks, got " + std::to_string(num_codebooks));
        }
        DecodedAudio out;
        out.sample_rate = kCodecSampleRate;
        if (num_frames <= 0) return out;
        if (chunk_frames <= 0) chunk_frames = 16;

        const auto t0 = std::chrono::steady_clock::now();
        const int max_T = std::min(chunk_frames, num_frames);
        begin_decode_stream(max_T);
        out.samples.resize(static_cast<size_t>(num_frames) * kCodecHopLength);
        try {
            for (int f0 = 0; f0 < num_frames; f0 += chunk_frames) {
                const int T = std::min(chunk_frames, num_frames - f0);
                DecodedAudio part = decode_stream_chunk_strided(codes, num_codebooks, T, num_frames, f0);
                std::memcpy(out.samples.data() + static_cast<size_t>(f0) * kCodecHopLength,
                            part.samples.data(), part.samples.size() * sizeof(float));
            }
        } catch (...) {
            end_decode_stream();
            throw;
        }
        end_decode_stream();
        out.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

private:
    int dev_ = 0;
    int dec_dtype_ = DTYPE_FP16;
    CudaStream stream_;
    std::unique_ptr<GpuEncoderWeights> enc_;
    std::unique_ptr<GpuDecoderWeights> dec_;
    std::unique_ptr<GpuStreamState> stream_state_;
};

} // namespace

std::unique_ptr<ICodecBackend> create_cuda_codec_backend() {
    return std::make_unique<CudaCodecBackend>();
}

} // namespace say_a::fitq2::codec_detail
