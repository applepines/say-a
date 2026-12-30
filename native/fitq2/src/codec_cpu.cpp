// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Pure C++20 Multi-Threaded CPU FP32 Drama 3 Modded-DAC Audio Codec Backend.
// Zero OpenMP DLL, zero PyTorch, zero external BLAS — uses a persistent std::thread pool
// and cache-blocked 4x4 register-tiled SGEMM for clean portability & low-VRAM GPU fallback.

#include "codec_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace say_a::fitq2::codec_detail {
namespace {

class CpuThreadPool {
public:
    explicit CpuThreadPool(int n_threads = 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 4;
        n_threads_ = (n_threads > 0) ? n_threads : std::clamp(hw, 1, 16);
        if (n_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(n_threads_ - 1));
            for (int i = 1; i < n_threads_; ++i) {
                workers_.emplace_back([this, i]() { worker_loop(i); });
            }
        }
    }

    ~CpuThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int num_threads() const noexcept { return n_threads_; }

    // Executes fn(begin, end) partitioned across [0, total).
    void parallel_for(int total, const std::function<void(int, int)>& fn) {
        if (total <= 0) return;
        if (n_threads_ <= 1 || total < 2) {
            fn(0, total);
            return;
        }
        const int active = std::min(n_threads_, total);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_ = total;
            active_threads_ = active;
            pending_workers_ = n_threads_ - 1;
            ++gen_;
        }
        cv_work_.notify_all();

        // Main thread runs shard 0
        run_shard(0, &fn, total, active);

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return pending_workers_ == 0; });
            fn_ = nullptr;
        }
    }

private:
    static void run_shard(int tid, const std::function<void(int, int)>* fn, int total, int act) {
        if (tid >= act || !fn) return;
        const int chunk = (total + act - 1) / act;
        const int b = tid * chunk;
        const int e = std::min(total, b + chunk);
        if (b < e) (*fn)(b, e);
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(int, int)>* job_fn = nullptr;
            int job_total = 0;
            int job_active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                job_fn = fn_;
                job_total = total_;
                job_active = active_threads_;
            }
            if (tid < job_active) {
                run_shard(tid, job_fn, job_total, job_active);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const std::function<void(int, int)>* fn_ = nullptr;
    int total_ = 0;
    int active_threads_ = 1;
    int pending_workers_ = 0;
};

// Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] with 4x4 register blocking
void cpu_dense_linear(
    CpuThreadPool& pool,
    const float* X,
    const float* W,
    const float* bias,
    float* Y,
    int M, int N, int K
) {
    if (M <= 0 || N <= 0) return;

    auto compute_tile = [&](int m0, int m1, int n0, int n1) {
        int m = m0;
        for (; m + 4 <= m1; m += 4) {
            const float* x0 = X + static_cast<size_t>(m + 0) * K;
            const float* x1 = X + static_cast<size_t>(m + 1) * K;
            const float* x2 = X + static_cast<size_t>(m + 2) * K;
            const float* x3 = X + static_cast<size_t>(m + 3) * K;
            float* y0 = Y + static_cast<size_t>(m + 0) * N;
            float* y1 = Y + static_cast<size_t>(m + 1) * N;
            float* y2 = Y + static_cast<size_t>(m + 2) * N;
            float* y3 = Y + static_cast<size_t>(m + 3) * N;

            int n = n0;
            for (; n + 4 <= n1; n += 4) {
                const float* w0 = W + static_cast<size_t>(n + 0) * K;
                const float* w1 = W + static_cast<size_t>(n + 1) * K;
                const float* w2 = W + static_cast<size_t>(n + 2) * K;
                const float* w3 = W + static_cast<size_t>(n + 3) * K;
                float c00 = bias ? bias[n + 0] : 0.0f, c01 = bias ? bias[n + 1] : 0.0f, c02 = bias ? bias[n + 2] : 0.0f, c03 = bias ? bias[n + 3] : 0.0f;
                float c10 = c00, c11 = c01, c12 = c02, c13 = c03;
                float c20 = c00, c21 = c01, c22 = c02, c23 = c03;
                float c30 = c00, c31 = c01, c32 = c02, c33 = c03;
                for (int k = 0; k < K; ++k) {
                    const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                    const float b0 = w0[k], b1 = w1[k], b2 = w2[k], b3 = w3[k];
                    c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
                    c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
                    c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
                    c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
                }
                y0[n + 0] = c00; y0[n + 1] = c01; y0[n + 2] = c02; y0[n + 3] = c03;
                y1[n + 0] = c10; y1[n + 1] = c11; y1[n + 2] = c12; y1[n + 3] = c13;
                y2[n + 0] = c20; y2[n + 1] = c21; y2[n + 2] = c22; y2[n + 3] = c23;
                y3[n + 0] = c30; y3[n + 1] = c31; y3[n + 2] = c32; y3[n + 3] = c33;
            }
            for (; n < n1; ++n) {
                const float* wn = W + static_cast<size_t>(n) * K;
                float c0 = bias ? bias[n] : 0.0f, c1 = c0, c2 = c0, c3 = c0;
                for (int k = 0; k < K; ++k) {
                    const float b = wn[k];
                    c0 += x0[k] * b; c1 += x1[k] * b; c2 += x2[k] * b; c3 += x3[k] * b;
                }
                y0[n] = c0; y1[n] = c1; y2[n] = c2; y3[n] = c3;
            }
        }
        for (; m < m1; ++m) {
            const float* xm = X + static_cast<size_t>(m) * K;
            float* ym = Y + static_cast<size_t>(m) * N;
            for (int n = n0; n < n1; ++n) {
                const float* wn = W + static_cast<size_t>(n) * K;
                float acc = bias ? bias[n] : 0.0f;
                for (int k = 0; k < K; ++k) acc += xm[k] * wn[k];
                ym[n] = acc;
            }
        }
    };

    const int64_t flops = static_cast<int64_t>(M) * N * K;
    if (flops < 262144) {
        compute_tile(0, M, 0, N);
    } else if (M >= pool.num_threads() * 4) {
        pool.parallel_for(M, [&](int b, int e) { compute_tile(b, e, 0, N); });
    } else {
        pool.parallel_for(N, [&](int b, int e) { compute_tile(0, M, b, e); });
    }
}

struct CpuConv1d {
    int in_ch = 0, out_ch = 0, k = 1, stride = 1, dilation = 1, left_pad = 0;
    std::vector<float> weight; // [out_ch, k * in_ch]
    std::vector<float> bias;   // [out_ch]
};

struct CpuDwConv1d {
    int ch = 0, k = 7;
    std::vector<float> weight; // [ch, k]
    std::vector<float> bias;   // [ch]
};

struct CpuTConv1d {
    int in_ch = 0, out_ch = 0, k = 2, stride = 2, trim = 0;
    std::vector<float> weight; // [k * out_ch, in_ch]
    std::vector<float> bias;   // [out_ch] or duplicated [k * out_ch] when trim == 0
};

struct CpuResUnit {
    std::vector<float> alpha1, alpha2;
    CpuConv1d conv1, conv2;
};

struct CpuLinear {
    int out_dim = 0, in_dim = 0;
    std::vector<float> weight, bias;
};

struct CpuConvNeXt {
    CpuDwConv1d dwconv;
    std::vector<float> norm_w, norm_b, gamma;
    CpuLinear pwconv1, pwconv2;
};

struct CpuTransLayer {
    std::vector<float> attn_norm_w, attn_gamma, ffn_norm_w, ffn_gamma;
    CpuLinear wqkv, wo, w13, w2;
};

struct CpuTransformer {
    int window_size = 128;
    std::vector<CpuTransLayer> layers;
    std::vector<float> norm_w;
};

struct CpuEncBlock {
    CpuResUnit res[3];
    std::vector<float> snake_alpha;
    CpuConv1d down_conv;
    bool has_trans = false;
    CpuTransformer trans;
};

struct CpuRvqEncUnit {
    int vocab = 0;
    CpuConv1d in_proj, out_proj;
    std::vector<float> cb_raw, cb_norm;
};

struct CpuEncoderWeights {
    CpuConv1d in_conv;
    CpuEncBlock blocks[4];
    std::vector<float> out_snake;
    CpuConv1d out_conv;
    CpuConv1d ds_conv[2];
    CpuConvNeXt ds_cnx[2];
    CpuTransformer pre_mod;
    CpuRvqEncUnit sem_q;
    CpuRvqEncUnit res_q[kNumResCodebooks];
};

struct CpuRvqDecUnit {
    int vocab = 0;
    std::vector<float> cb;
    CpuConv1d out_proj;
};

struct CpuDecBlock {
    std::vector<float> snake_alpha;
    CpuTConv1d tconv;
    CpuResUnit res[3];
};

struct CpuDecoderWeights {
    CpuRvqDecUnit sem_q;
    CpuRvqDecUnit res_q[kNumResCodebooks];
    CpuTransformer post_mod;
    CpuTConv1d up_tconv[2];
    CpuConvNeXt up_cnx[2];
    CpuConv1d in_conv;
    CpuDecBlock blocks[4];
    std::vector<float> out_snake;
    CpuConv1d out_conv;
};

void cpu_snake1d(CpuThreadPool& pool, const float* x, const float* alpha, float* y, int T, int C) {
    pool.parallel_for(T, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* xr = x + static_cast<size_t>(t) * C;
            float* yr = y + static_cast<size_t>(t) * C;
            for (int c = 0; c < C; ++c) {
                const float a = alpha[c];
                const float s = std::sin(a * xr[c]);
                yr[c] = xr[c] + (s * s) / (a + 1e-9f);
            }
        }
    });
}

void cpu_rmsnorm(const float* x, const float* w, float* y, int T, int D, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = y + static_cast<size_t>(t) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += static_cast<double>(xr[d]) * xr[d];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + eps));
        for (int d = 0; d < D; ++d) yr[d] = xr[d] * inv * w[d];
    }
}

void cpu_layernorm(const float* x, const float* w, const float* b, float* y, int T, int C, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * C;
        float* yr = y + static_cast<size_t>(t) * C;
        double s = 0.0, sq = 0.0;
        for (int c = 0; c < C; ++c) {
            const double v = xr[c];
            s += v;
            sq += v * v;
        }
        const double mean = s / static_cast<double>(C);
        const double var = std::max(0.0, sq / static_cast<double>(C) - mean * mean);
        const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
        const float mf = static_cast<float>(mean);
        for (int c = 0; c < C; ++c) yr[c] = (xr[c] - mf) * inv * w[c] + b[c];
    }
}

void cpu_update_hist(std::vector<float>& hist, const float* x, int hist_len, int T_in, int C) {
    if (hist_len <= 0) return;
    if (T_in >= hist_len) {
        std::memcpy(hist.data(), x + static_cast<size_t>(T_in - hist_len) * C,
                    static_cast<size_t>(hist_len) * C * sizeof(float));
    } else {
        const int keep = hist_len - T_in;
        std::memmove(hist.data(), hist.data() + static_cast<size_t>(T_in) * C,
                     static_cast<size_t>(keep) * C * sizeof(float));
        std::memcpy(hist.data() + static_cast<size_t>(keep) * C, x,
                    static_cast<size_t>(T_in) * C * sizeof(float));
    }
}

void cpu_conv1d_causal(
    CpuThreadPool& pool,
    const CpuConv1d& c,
    const float* x,
    std::vector<float>* hist,
    int T_in,
    float* y,
    int& T_out_ref
) {
    int lp = 0;
    causal_conv1d_dims(T_in, c.k, c.stride, c.dilation, lp, T_out_ref);
    if (c.k == 1 && c.stride == 1) {
        cpu_dense_linear(pool, x, c.weight.data(), c.bias.data(), y, T_out_ref, c.out_ch, c.in_ch);
        return;
    }
    const int K_gemm = c.k * c.in_ch;
    const int max_slab = std::max(1, std::min(1024, static_cast<int>((8ULL << 20) / (static_cast<size_t>(K_gemm) * 4))));
    std::vector<float> col(static_cast<size_t>(std::min(max_slab, T_out_ref)) * K_gemm);
    const float* hp = hist ? hist->data() : nullptr;

    for (int off = 0; off < T_out_ref; off += max_slab) {
        const int m = std::min(max_slab, T_out_ref - off);
        for (int i = 0; i < m; ++i) {
            const int t_out = off + i;
            float* dst = col.data() + static_cast<size_t>(i) * K_gemm;
            for (int kp = 0; kp < c.k; ++kp) {
                const int t_in = t_out * c.stride + kp * c.dilation - lp;
                float* seg = dst + static_cast<size_t>(kp) * c.in_ch;
                if (t_in < 0) {
                    const int h_idx = lp + t_in;
                    if (hp && h_idx >= 0 && h_idx < lp) {
                        std::memcpy(seg, hp + static_cast<size_t>(h_idx) * c.in_ch, static_cast<size_t>(c.in_ch) * sizeof(float));
                    } else {
                        std::memset(seg, 0, static_cast<size_t>(c.in_ch) * sizeof(float));
                    }
                } else if (t_in < T_in) {
                    std::memcpy(seg, x + static_cast<size_t>(t_in) * c.in_ch, static_cast<size_t>(c.in_ch) * sizeof(float));
                } else {
                    std::memset(seg, 0, static_cast<size_t>(c.in_ch) * sizeof(float));
                }
            }
        }
        cpu_dense_linear(pool, col.data(), c.weight.data(), c.bias.data(),
                         y + static_cast<size_t>(off) * c.out_ch, m, c.out_ch, K_gemm);
    }
    if (hist && lp > 0) {
        cpu_update_hist(*hist, x, lp, T_in, c.in_ch);
    }
}

void cpu_dwconv1d_causal(
    const CpuDwConv1d& dw,
    const float* x,
    std::vector<float>* hist,
    int T,
    float* y
) {
    const int C = dw.ch;
    const int lp = dw.k - 1;
    const float* hp = hist ? hist->data() : nullptr;
    for (int t = 0; t < T; ++t) {
        float* yr = y + static_cast<size_t>(t) * C;
        for (int c = 0; c < C; ++c) {
            float acc = dw.bias[static_cast<size_t>(c)];
            const float* wc = dw.weight.data() + static_cast<size_t>(c) * dw.k;
            for (int kp = 0; kp < dw.k; ++kp) {
                const int t_in = t + kp - lp;
                float xv = 0.0f;
                if (t_in < 0) {
                    if (hp) xv = hp[static_cast<size_t>(lp + t_in) * C + c];
                } else {
                    xv = x[static_cast<size_t>(t_in) * C + c];
                }
                acc += xv * wc[kp];
            }
            yr[c] = acc;
        }
    }
    if (hist && lp > 0) {
        cpu_update_hist(*hist, x, lp, T, C);
    }
}

void cpu_convnext(CpuThreadPool& pool, const CpuConvNeXt& cnx, float* x, std::vector<float>* hist, int T) {
    std::vector<float> y(static_cast<size_t>(T) * kLatentDim);
    std::vector<float> h4(static_cast<size_t>(T) * 4 * kLatentDim);
    cpu_dwconv1d_causal(cnx.dwconv, x, hist, T, y.data());
    cpu_layernorm(y.data(), cnx.norm_w.data(), cnx.norm_b.data(), y.data(), T, kLatentDim, kLayerNormEps);
    cpu_dense_linear(pool, y.data(), cnx.pwconv1.weight.data(), cnx.pwconv1.bias.data(), h4.data(), T, 4 * kLatentDim, kLatentDim);
    for (float& v : h4) v = 0.5f * v * (1.0f + std::erf(v * 0.7071067811865475244f));
    cpu_dense_linear(pool, h4.data(), cnx.pwconv2.weight.data(), cnx.pwconv2.bias.data(), y.data(), T, kLatentDim, 4 * kLatentDim);
    for (int t = 0; t < T; ++t) {
        float* xr = x + static_cast<size_t>(t) * kLatentDim;
        const float* yr = y.data() + static_cast<size_t>(t) * kLatentDim;
        for (int c = 0; c < kLatentDim; ++c) xr[c] += yr[c] * cnx.gamma[static_cast<size_t>(c)];
    }
}

void cpu_transformer(
    CpuThreadPool& pool,
    const CpuTransformer& tr,
    float* x,
    int T,
    int offset,
    std::vector<std::vector<float>>* kv_k,
    std::vector<std::vector<float>>* kv_v,
    int hist_len
) {
    const int valid_hist = kv_k ? std::min(offset, hist_len) : 0;
    std::vector<float> h(static_cast<size_t>(T) * kLatentDim);
    std::vector<float> qkv(static_cast<size_t>(T) * 3 * kLatentDim);
    std::vector<float> q(static_cast<size_t>(T) * kLatentDim);
    std::vector<float> k(static_cast<size_t>(T) * kLatentDim);
    std::vector<float> v(static_cast<size_t>(T) * kLatentDim);
    std::vector<float> attn_out(static_cast<size_t>(T) * kLatentDim);
    std::vector<float> gu(static_cast<size_t>(T) * 2 * kTransFfnDim);
    std::vector<float> mid(static_cast<size_t>(T) * kTransFfnDim);

    // Precompute BF16-rounded cos/sin tables [T, 32]
    constexpr int kHalf = kTransHeadDim / 2;
    std::vector<float> cos_tbl(static_cast<size_t>(T) * kHalf);
    std::vector<float> sin_tbl(static_cast<size_t>(T) * kHalf);
    for (int i = 0; i < kHalf; ++i) {
        const float inv_f = 1.0f / std::pow(kRopeBase, static_cast<float>(2 * i) / static_cast<float>(kTransHeadDim));
        for (int t = 0; t < T; ++t) {
            const float ang = static_cast<float>(offset + t) * inv_f;
            cos_tbl[static_cast<size_t>(t) * kHalf + i] = round_to_bf16_f32(std::cos(ang));
            sin_tbl[static_cast<size_t>(t) * kHalf + i] = round_to_bf16_f32(std::sin(ang));
        }
    }

    for (size_t li = 0; li < tr.layers.size(); ++li) {
        const auto& ly = tr.layers[li];
        cpu_rmsnorm(x, ly.attn_norm_w.data(), h.data(), T, kLatentDim, kRmsEps);
        cpu_dense_linear(pool, h.data(), ly.wqkv.weight.data(), nullptr, qkv.data(), T, 3 * kLatentDim, kLatentDim);

        // Split QKV + Pairwise RoPE
        for (int t = 0; t < T; ++t) {
            const float* src = qkv.data() + static_cast<size_t>(t) * 3 * kLatentDim;
            const float* ct = cos_tbl.data() + static_cast<size_t>(t) * kHalf;
            const float* st_p = sin_tbl.data() + static_cast<size_t>(t) * kHalf;
            for (int hd = 0; hd < kTransHeads; ++hd) {
                const int ho = hd * kTransHeadDim;
                float* qo = q.data() + static_cast<size_t>(t) * kLatentDim + ho;
                float* ko = k.data() + static_cast<size_t>(t) * kLatentDim + ho;
                float* vo = v.data() + static_cast<size_t>(t) * kLatentDim + ho;
                for (int i = 0; i < kHalf; ++i) {
                    const float c = ct[i], s = st_p[i];
                    const float q0 = src[ho + 2 * i], q1 = src[ho + 2 * i + 1];
                    qo[2 * i] = q0 * c - q1 * s;
                    qo[2 * i + 1] = q0 * s + q1 * c;
                    const float k0 = src[kLatentDim + ho + 2 * i], k1 = src[kLatentDim + ho + 2 * i + 1];
                    ko[2 * i] = k0 * c - k1 * s;
                    ko[2 * i + 1] = k0 * s + k1 * c;
                    vo[2 * i] = src[2 * kLatentDim + ho + 2 * i];
                    vo[2 * i + 1] = src[2 * kLatentDim + ho + 2 * i + 1];
                }
            }
        }

        // Causal sliding-window attention
        const float* kh_ptr = kv_k ? (*kv_k)[li].data() : nullptr;
        const float* vh_ptr = kv_v ? (*kv_v)[li].data() : nullptr;
        pool.parallel_for(T * kTransHeads, [&](int w0, int w1) {
            for (int w = w0; w < w1; ++w) {
                const int t = w / kTransHeads;
                const int hd = w - t * kTransHeads;
                const int ho = hd * kTransHeadDim;
                const float* qp = q.data() + static_cast<size_t>(t) * kLatentDim + ho;
                const int q_pos = offset + t;
                int k_min = std::max(0, offset - valid_hist);
                if (tr.window_size > 0) k_min = std::max(k_min, q_pos - (tr.window_size - 1));
                const int k_max = q_pos;

                float m_max = -1e30f;
                float l_sum = 0.0f;
                float acc[kTransHeadDim] = {};
                for (int kp_pos = k_min; kp_pos <= k_max; ++kp_pos) {
                    const float* kp;
                    const float* vp;
                    if (kp_pos < offset) {
                        const int slot = hist_len - (offset - kp_pos);
                        kp = kh_ptr + static_cast<size_t>(slot) * kLatentDim + ho;
                        vp = vh_ptr + static_cast<size_t>(slot) * kLatentDim + ho;
                    } else {
                        const int slot = kp_pos - offset;
                        kp = k.data() + static_cast<size_t>(slot) * kLatentDim + ho;
                        vp = v.data() + static_cast<size_t>(slot) * kLatentDim + ho;
                    }
                    float dot = 0.0f;
                    for (int d = 0; d < kTransHeadDim; ++d) dot += qp[d] * kp[d];
                    const float sc = dot * 0.125f;
                    const float nm = std::max(m_max, sc);
                    const float al = std::exp(m_max - nm);
                    const float p = std::exp(sc - nm);
                    for (int d = 0; d < kTransHeadDim; ++d) acc[d] = acc[d] * al + p * vp[d];
                    l_sum = l_sum * al + p;
                    m_max = nm;
                }
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                float* op = attn_out.data() + static_cast<size_t>(t) * kLatentDim + ho;
                for (int d = 0; d < kTransHeadDim; ++d) op[d] = acc[d] * inv_l;
            }
        });

        if (kv_k && hist_len > 0) {
            cpu_update_hist((*kv_k)[li], k.data(), hist_len, T, kLatentDim);
            cpu_update_hist((*kv_v)[li], v.data(), hist_len, T, kLatentDim);
        }

        cpu_dense_linear(pool, attn_out.data(), ly.wo.weight.data(), nullptr, h.data(), T, kLatentDim, kLatentDim);
        for (int t = 0; t < T; ++t) {
            float* xr = x + static_cast<size_t>(t) * kLatentDim;
            const float* hr = h.data() + static_cast<size_t>(t) * kLatentDim;
            for (int d = 0; d < kLatentDim; ++d) xr[d] += hr[d] * ly.attn_gamma[static_cast<size_t>(d)];
        }

        cpu_rmsnorm(x, ly.ffn_norm_w.data(), h.data(), T, kLatentDim, kRmsEps);
        cpu_dense_linear(pool, h.data(), ly.w13.weight.data(), nullptr, gu.data(), T, 2 * kTransFfnDim, kLatentDim);
        for (int t = 0; t < T; ++t) {
            const float* g = gu.data() + static_cast<size_t>(t) * 2 * kTransFfnDim;
            const float* u = g + kTransFfnDim;
            float* mr = mid.data() + static_cast<size_t>(t) * kTransFfnDim;
            for (int i = 0; i < kTransFfnDim; ++i) {
                mr[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            }
        }
        cpu_dense_linear(pool, mid.data(), ly.w2.weight.data(), nullptr, h.data(), T, kLatentDim, kTransFfnDim);
        for (int t = 0; t < T; ++t) {
            float* xr = x + static_cast<size_t>(t) * kLatentDim;
            const float* hr = h.data() + static_cast<size_t>(t) * kLatentDim;
            for (int d = 0; d < kLatentDim; ++d) xr[d] += hr[d] * ly.ffn_gamma[static_cast<size_t>(d)];
        }
    }
    cpu_rmsnorm(x, tr.norm_w.data(), h.data(), T, kLatentDim, kRmsEps);
    std::memcpy(x, h.data(), static_cast<size_t>(T) * kLatentDim * sizeof(float));
}

class CpuCodecBackend final : public ICodecBackend {
public:
    void load(const SafetensorsFile& st, const CodecLoadOptions& opts) override {
        auto load_conv1d = [&](const std::string& pfx, int in_c, int out_c, int k, int s, int dil) -> CpuConv1d {
            CpuConv1d c;
            c.in_ch = in_c; c.out_ch = out_c; c.k = k; c.stride = s; c.dilation = dil;
            c.left_pad = (k - 1) * dil + 1 - s;
            c.weight = permute_conv1d_weight(read_f32_tensor(st, pfx + ".weight", {out_c, in_c, k}), out_c, in_c, k);
            c.bias = read_f32_tensor(st, pfx + ".bias", {out_c});
            return c;
        };
        auto load_dwconv = [&](const std::string& pfx, int ch, int k) -> CpuDwConv1d {
            CpuDwConv1d c;
            c.ch = ch; c.k = k;
            c.weight = read_f32_tensor(st, pfx + ".weight", {ch, 1, k});
            c.bias = read_f32_tensor(st, pfx + ".bias", {ch});
            return c;
        };
        auto load_tconv = [&](const std::string& pfx, int in_c, int out_c, int k, int s) -> CpuTConv1d {
            CpuTConv1d c;
            c.in_ch = in_c; c.out_ch = out_c; c.k = k; c.stride = s; c.trim = k - s;
            c.weight = permute_conv_transpose1d_weight(read_f32_tensor(st, pfx + ".weight", {in_c, out_c, k}), in_c, out_c, k);
            auto b = read_f32_tensor(st, pfx + ".bias", {out_c});
            if (c.trim == 0) {
                c.bias.resize(static_cast<size_t>(k) * out_c);
                for (int p = 0; p < k; ++p) {
                    std::memcpy(c.bias.data() + static_cast<size_t>(p) * out_c, b.data(), static_cast<size_t>(out_c) * sizeof(float));
                }
            } else {
                c.bias = std::move(b);
            }
            return c;
        };
        auto load_linear = [&](const std::string& pfx, int out_d, int in_d, bool has_bias) -> CpuLinear {
            CpuLinear l;
            l.out_dim = out_d; l.in_dim = in_d;
            l.weight = read_f32_tensor(st, pfx + ".weight", {out_d, in_d});
            if (has_bias) l.bias = read_f32_tensor(st, pfx + ".bias", {out_d});
            return l;
        };
        auto load_res = [&](const std::string& pfx, int ch, int dil) -> CpuResUnit {
            CpuResUnit r;
            r.alpha1 = read_f32_tensor(st, pfx + ".block.0.alpha", {1, ch, 1});
            r.conv1 = load_conv1d(pfx + ".block.1.conv", ch, ch, 7, 1, dil);
            r.alpha2 = read_f32_tensor(st, pfx + ".block.2.alpha", {1, ch, 1});
            r.conv2 = load_conv1d(pfx + ".block.3.conv", ch, ch, 1, 1, 1);
            return r;
        };
        auto load_cnx = [&](const std::string& pfx) -> CpuConvNeXt {
            CpuConvNeXt c;
            c.dwconv = load_dwconv(pfx + ".dwconv.conv", kLatentDim, 7);
            c.norm_w = read_f32_tensor(st, pfx + ".norm.weight", {kLatentDim});
            c.norm_b = read_f32_tensor(st, pfx + ".norm.bias", {kLatentDim});
            c.pwconv1 = load_linear(pfx + ".pwconv1", 4 * kLatentDim, kLatentDim, true);
            c.pwconv2 = load_linear(pfx + ".pwconv2", kLatentDim, 4 * kLatentDim, true);
            c.gamma = read_f32_tensor(st, pfx + ".gamma", {kLatentDim});
            return c;
        };
        auto load_trans = [&](const std::string& pfx, int n_layers, int win) -> CpuTransformer {
            CpuTransformer tr;
            tr.window_size = win;
            tr.layers.resize(static_cast<size_t>(n_layers));
            for (int l = 0; l < n_layers; ++l) {
                const std::string lp = pfx + ".layers." + std::to_string(l);
                auto& ly = tr.layers[static_cast<size_t>(l)];
                ly.attn_norm_w = read_f32_tensor(st, lp + ".attention_norm.weight", {kLatentDim});
                ly.wqkv = load_linear(lp + ".attention.wqkv", 3 * kLatentDim, kLatentDim, false);
                ly.wo = load_linear(lp + ".attention.wo", kLatentDim, kLatentDim, false);
                ly.attn_gamma = read_f32_tensor(st, lp + ".attention_layer_scale.gamma", {kLatentDim});
                ly.ffn_norm_w = read_f32_tensor(st, lp + ".ffn_norm.weight", {kLatentDim});
                auto w1 = read_f32_tensor(st, lp + ".feed_forward.w1.weight", {kTransFfnDim, kLatentDim});
                auto w3 = read_f32_tensor(st, lp + ".feed_forward.w3.weight", {kTransFfnDim, kLatentDim});
                ly.w13.out_dim = 2 * kTransFfnDim;
                ly.w13.in_dim = kLatentDim;
                ly.w13.weight.reserve(w1.size() + w3.size());
                ly.w13.weight.insert(ly.w13.weight.end(), w1.begin(), w1.end());
                ly.w13.weight.insert(ly.w13.weight.end(), w3.begin(), w3.end());
                ly.w2 = load_linear(lp + ".feed_forward.w2", kLatentDim, kTransFfnDim, false);
                ly.ffn_gamma = read_f32_tensor(st, lp + ".ffn_layer_scale.gamma", {kLatentDim});
            }
            tr.norm_w = read_f32_tensor(st, pfx + ".norm.weight", {kLatentDim});
            return tr;
        };

        if (opts.load_encoder) {
            auto e = std::make_unique<CpuEncoderWeights>();
            e->in_conv = load_conv1d("encoder.block.0.conv", 1, 64, 7, 1, 1);
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "encoder.block." + std::to_string(b + 1);
                const int ic = kEncInCh[b], oc = kEncOutCh[b], s = kEncStrides[b];
                for (int r = 0; r < 3; ++r) e->blocks[b].res[r] = load_res(bp + ".block." + std::to_string(r), ic, kResDils[r]);
                e->blocks[b].snake_alpha = read_f32_tensor(st, bp + ".block.3.alpha", {1, ic, 1});
                e->blocks[b].down_conv = load_conv1d(bp + ".block.4.conv", ic, oc, 2 * s, s, 1);
                if (b == 3) {
                    e->blocks[b].has_trans = true;
                    e->blocks[b].trans = load_trans(bp + ".block.5", 4, 512);
                }
            }
            e->out_snake = read_f32_tensor(st, "encoder.block.5.alpha", {1, kLatentDim, 1});
            e->out_conv = load_conv1d("encoder.block.6.conv", kLatentDim, kLatentDim, 3, 1, 1);
            for (int i = 0; i < 2; ++i) {
                const std::string dp = "quantizer.downsample." + std::to_string(i);
                e->ds_conv[i] = load_conv1d(dp + ".0.conv", kLatentDim, kLatentDim, 2, 2, 1);
                e->ds_cnx[i] = load_cnx(dp + ".1");
            }
            e->pre_mod = load_trans("quantizer.pre_module", 8, 128);
            auto load_rvq_e = [&](const std::string& pfx, int V) -> CpuRvqEncUnit {
                CpuRvqEncUnit u;
                u.vocab = V;
                u.in_proj = load_conv1d(pfx + ".in_proj", kLatentDim, kRvqDim, 1, 1, 1);
                u.out_proj = load_conv1d(pfx + ".out_proj", kRvqDim, kLatentDim, 1, 1, 1);
                u.cb_raw = read_f32_tensor(st, pfx + ".codebook.weight", {V, kRvqDim});
                u.cb_norm = l2_normalize_rows(u.cb_raw, V, kRvqDim);
                return u;
            };
            e->sem_q = load_rvq_e("quantizer.semantic_quantizer.quantizers.0", kSemVocab);
            for (int i = 0; i < kNumResCodebooks; ++i) {
                e->res_q[i] = load_rvq_e("quantizer.quantizer.quantizers." + std::to_string(i), kResVocab);
            }
            enc_ = std::move(e);
        }

        if (opts.load_decoder) {
            auto d = std::make_unique<CpuDecoderWeights>();
            auto load_rvq_d = [&](const std::string& pfx, int V) -> CpuRvqDecUnit {
                CpuRvqDecUnit u;
                u.vocab = V;
                u.cb = read_f32_tensor(st, pfx + ".codebook.weight", {V, kRvqDim});
                u.out_proj = load_conv1d(pfx + ".out_proj", kRvqDim, kLatentDim, 1, 1, 1);
                return u;
            };
            d->sem_q = load_rvq_d("quantizer.semantic_quantizer.quantizers.0", kSemVocab);
            for (int i = 0; i < kNumResCodebooks; ++i) {
                d->res_q[i] = load_rvq_d("quantizer.quantizer.quantizers." + std::to_string(i), kResVocab);
            }
            d->post_mod = load_trans("quantizer.post_module", 8, 128);
            for (int i = 0; i < 2; ++i) {
                const std::string up = "quantizer.upsample." + std::to_string(i);
                d->up_tconv[i] = load_tconv(up + ".0.conv", kLatentDim, kLatentDim, 2, 2);
                d->up_cnx[i] = load_cnx(up + ".1");
            }
            d->in_conv = load_conv1d("decoder.model.0.conv", kLatentDim, 1536, 7, 1, 1);
            for (int b = 0; b < 4; ++b) {
                const std::string bp = "decoder.model." + std::to_string(b + 1);
                const int ic = kDecInCh[b], oc = kDecOutCh[b], s = kDecStrides[b];
                d->blocks[b].snake_alpha = read_f32_tensor(st, bp + ".block.0.alpha", {1, ic, 1});
                d->blocks[b].tconv = load_tconv(bp + ".block.1.conv", ic, oc, 2 * s, s);
                for (int r = 0; r < 3; ++r) {
                    d->blocks[b].res[r] = load_res(bp + ".block." + std::to_string(r + 2), oc, kResDils[r]);
                }
            }
            d->out_snake = read_f32_tensor(st, "decoder.model.5.alpha", {1, 96, 1});
            d->out_conv = load_conv1d("decoder.model.6.conv", 96, 1, 7, 1, 1);
            dec_ = std::move(d);
        }
    }

    void unload_encoder() override { enc_.reset(); }
    bool has_encoder() const noexcept override { return enc_ != nullptr; }
    bool has_decoder() const noexcept override { return dec_ != nullptr; }
    bool is_cuda() const noexcept override { return false; }
    int cuda_device() const noexcept override { return -1; }

    std::string summary() const override {
        return "cpu (" + std::to_string(pool_.num_threads()) + " threads, fp32)";
    }

    EncodedCodes encode_pcm(const float* pcm, size_t num_samples) override {
        if (!enc_) throw std::runtime_error("Drama3Codec CPU encoder is not loaded");
        if (num_samples == 0) return {};
        const auto t0 = std::chrono::steady_clock::now();

        const size_t pad = (kCodecHopLength - (num_samples % kCodecHopLength)) % kCodecHopLength;
        if (num_samples > static_cast<size_t>(INT32_MAX) - pad) {
            throw std::runtime_error("Audio exceeds maximum supported encoder length");
        }
        const int T0 = static_cast<int>(num_samples + pad);
        std::vector<float> a(static_cast<size_t>(T0), 0.0f);
        std::memcpy(a.data(), pcm, num_samples * sizeof(float));

        int T = T0, T_next = 0;
        std::vector<float> b(static_cast<size_t>(T) * 64);
        cpu_conv1d_causal(pool_, enc_->in_conv, a.data(), nullptr, T, b.data(), T_next);
        a.swap(b);
        T = T_next;

        std::vector<float> t1, t2;
        for (int bi = 0; bi < 4; ++bi) {
            const int ic = kEncInCh[bi], oc = kEncOutCh[bi];
            t1.resize(static_cast<size_t>(T) * ic);
            t2.resize(static_cast<size_t>(T) * ic);
            for (int r = 0; r < 3; ++r) {
                const auto& ru = enc_->blocks[bi].res[r];
                cpu_snake1d(pool_, a.data(), ru.alpha1.data(), t1.data(), T, ic);
                int to = 0;
                cpu_conv1d_causal(pool_, ru.conv1, t1.data(), nullptr, T, t2.data(), to);
                cpu_snake1d(pool_, t2.data(), ru.alpha2.data(), t2.data(), T, ic);
                cpu_conv1d_causal(pool_, ru.conv2, t2.data(), nullptr, T, t1.data(), to);
                for (size_t i = 0; i < a.size(); ++i) a[i] += t1[i];
            }
            cpu_snake1d(pool_, a.data(), enc_->blocks[bi].snake_alpha.data(), a.data(), T, ic);
            int lp = 0, tout = 0;
            causal_conv1d_dims(T, enc_->blocks[bi].down_conv.k, enc_->blocks[bi].down_conv.stride, 1, lp, tout);
            b.resize(static_cast<size_t>(tout) * oc);
            cpu_conv1d_causal(pool_, enc_->blocks[bi].down_conv, a.data(), nullptr, T, b.data(), T_next);
            a.swap(b);
            T = T_next;
            if (enc_->blocks[bi].has_trans) {
                cpu_transformer(pool_, enc_->blocks[bi].trans, a.data(), T, 0, nullptr, nullptr, 0);
            }
        }
        cpu_snake1d(pool_, a.data(), enc_->out_snake.data(), a.data(), T, kLatentDim);
        b.resize(static_cast<size_t>(T) * kLatentDim);
        cpu_conv1d_causal(pool_, enc_->out_conv, a.data(), nullptr, T, b.data(), T_next);
        a.swap(b);
        T = T_next;

        for (int i = 0; i < 2; ++i) {
            int lp = 0, tout = 0;
            causal_conv1d_dims(T, 2, 2, 1, lp, tout);
            b.resize(static_cast<size_t>(tout) * kLatentDim);
            cpu_conv1d_causal(pool_, enc_->ds_conv[i], a.data(), nullptr, T, b.data(), T_next);
            a.swap(b);
            T = T_next;
            cpu_convnext(pool_, enc_->ds_cnx[i], a.data(), nullptr, T);
        }
        cpu_transformer(pool_, enc_->pre_mod, a.data(), T, 0, nullptr, nullptr, 0);

        EncodedCodes res;
        res.num_codebooks = kCodecNumCodebooks;
        res.num_frames = T;
        res.codes.resize(static_cast<size_t>(kCodecNumCodebooks) * T);
        std::vector<float> ze(static_cast<size_t>(T) * kRvqDim);
        std::vector<float> emb(static_cast<size_t>(T) * kRvqDim);
        std::vector<float> zq(static_cast<size_t>(T) * kLatentDim);

        auto rvq_step = [&](const CpuRvqEncUnit& u, int cb_idx) {
            cpu_dense_linear(pool_, a.data(), u.in_proj.weight.data(), u.in_proj.bias.data(), ze.data(), T, kRvqDim, kLatentDim);
            for (int t = 0; t < T; ++t) {
                const float* zp = ze.data() + static_cast<size_t>(t) * kRvqDim;
                float sq = 0.0f;
                for (int d = 0; d < kRvqDim; ++d) sq += zp[d] * zp[d];
                const float inv = 1.0f / std::max(std::sqrt(sq), 1e-12f);
                float zn[kRvqDim];
                for (int d = 0; d < kRvqDim; ++d) zn[d] = zp[d] * inv;
                float best = -1e30f;
                int best_v = 0;
                for (int v = 0; v < u.vocab; ++v) {
                    const float* cp = u.cb_norm.data() + static_cast<size_t>(v) * kRvqDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kRvqDim; ++d) dot += zn[d] * cp[d];
                    if (dot > best) { best = dot; best_v = v; }
                }
                res.codes[static_cast<size_t>(cb_idx) * T + t] = best_v;
                std::memcpy(emb.data() + static_cast<size_t>(t) * kRvqDim,
                            u.cb_raw.data() + static_cast<size_t>(best_v) * kRvqDim,
                            kRvqDim * sizeof(float));
            }
            cpu_dense_linear(pool_, emb.data(), u.out_proj.weight.data(), u.out_proj.bias.data(), zq.data(), T, kLatentDim, kRvqDim);
            for (size_t i = 0; i < a.size(); ++i) a[i] -= zq[i];
        };
        rvq_step(enc_->sem_q, 0);
        for (int i = 0; i < kNumResCodebooks; ++i) rvq_step(enc_->res_q[i], 1 + i);

        res.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    struct CpuStreamState {
        static constexpr int kKvHistLen = 127;
        std::vector<std::vector<float>> kv_k;
        std::vector<std::vector<float>> kv_v;
        std::vector<float> up_hist[2];
        std::vector<float> in_conv_hist;
        std::vector<float> blk_tprev[4];
        std::vector<float> blk_rhist[4][3];
        std::vector<float> out_conv_hist;
        std::vector<float> a, b, t1, t2, emb, part, xin, col;
        int f0 = 0;
    };

    void begin_decode_stream(int /*max_chunk_frames*/) override {
        if (!dec_) throw std::runtime_error("Drama3Codec CPU decoder is not loaded");
        auto st = std::make_unique<CpuStreamState>();
        constexpr int kKvHistLen = CpuStreamState::kKvHistLen;
        st->kv_k.assign(8, std::vector<float>(static_cast<size_t>(kKvHistLen) * kLatentDim, 0.0f));
        st->kv_v.assign(8, std::vector<float>(static_cast<size_t>(kKvHistLen) * kLatentDim, 0.0f));
        st->up_hist[0].assign(6u * kLatentDim, 0.0f);
        st->up_hist[1].assign(6u * kLatentDim, 0.0f);
        st->in_conv_hist.assign(6u * kLatentDim, 0.0f);
        for (int b = 0; b < 4; ++b) {
            st->blk_tprev[b].assign(static_cast<size_t>(kDecInCh[b]), 0.0f);
            for (int r = 0; r < 3; ++r) {
                st->blk_rhist[b][r].assign(static_cast<size_t>(6 * kResDils[r]) * kDecOutCh[b], 0.0f);
            }
        }
        st->out_conv_hist.assign(6u * 96, 0.0f);
        st->f0 = 0;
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
        if (!dec_) throw std::runtime_error("Drama3Codec CPU decoder is not loaded");
        if (!stream_state_) throw std::runtime_error("begin_decode_stream() must be called first");
        if (num_codebooks != kCodecNumCodebooks) {
            throw std::invalid_argument("Expected 10 codebooks");
        }
        DecodedAudio out;
        out.sample_rate = kCodecSampleRate;
        if (T <= 0) return out;

        const auto t0 = std::chrono::steady_clock::now();
        auto& st = *stream_state_;
        constexpr int kKvHistLen = CpuStreamState::kKvHistLen;
        const int f0 = st.f0;

        st.a.assign(static_cast<size_t>(T) * kLatentDim, 0.0f);
        st.emb.resize(static_cast<size_t>(T) * kRvqDim);
        st.part.resize(static_cast<size_t>(T) * kLatentDim);

        auto add_rvq = [&](const CpuRvqDecUnit& u, int cb_idx) {
            const int32_t* cp = codes + static_cast<size_t>(cb_idx) * src_stride + src_offset;
            for (int t = 0; t < T; ++t) {
                const int idx = std::clamp<int>(cp[t], 0, u.vocab - 1);
                std::memcpy(st.emb.data() + static_cast<size_t>(t) * kRvqDim,
                            u.cb.data() + static_cast<size_t>(idx) * kRvqDim,
                            kRvqDim * sizeof(float));
            }
            cpu_dense_linear(pool_, st.emb.data(), u.out_proj.weight.data(), u.out_proj.bias.data(), st.part.data(), T, kLatentDim, kRvqDim);
            for (size_t i = 0; i < st.a.size(); ++i) st.a[i] += st.part[i];
        };
        add_rvq(dec_->sem_q, 0);
        for (int i = 0; i < kNumResCodebooks; ++i) add_rvq(dec_->res_q[i], 1 + i);

        // post_module
        cpu_transformer(pool_, dec_->post_mod, st.a.data(), T, f0, &st.kv_k, &st.kv_v, kKvHistLen);

        // upsample
        int cur_T = T;
        for (int i = 0; i < 2; ++i) {
            const int nxt_T = cur_T * 2;
            st.b.resize(static_cast<size_t>(nxt_T) * kLatentDim);
            cpu_dense_linear(pool_, st.a.data(), dec_->up_tconv[i].weight.data(), dec_->up_tconv[i].bias.data(),
                             st.b.data(), cur_T, 2 * kLatentDim, kLatentDim);
            st.a.swap(st.b);
            cur_T = nxt_T;
            cpu_convnext(pool_, dec_->up_cnx[i], st.a.data(), &st.up_hist[i], cur_T);
        }

        // in_conv
        int tout = 0;
        st.b.resize(static_cast<size_t>(cur_T) * 1536);
        cpu_conv1d_causal(pool_, dec_->in_conv, st.a.data(), &st.in_conv_hist, cur_T, st.b.data(), tout);
        st.a.swap(st.b);

        // 4 DecoderBlocks
        for (int bi = 0; bi < 4; ++bi) {
            const int ic = kDecInCh[bi], oc = kDecOutCh[bi], s = kDecStrides[bi];
            cpu_snake1d(pool_, st.a.data(), dec_->blocks[bi].snake_alpha.data(), st.a.data(), cur_T, ic);

            const auto& tc = dec_->blocks[bi].tconv;
            st.xin.resize(static_cast<size_t>(cur_T + 1) * ic);
            std::memcpy(st.xin.data(), st.blk_tprev[bi].data(), static_cast<size_t>(ic) * sizeof(float));
            std::memcpy(st.xin.data() + ic, st.a.data(), static_cast<size_t>(cur_T) * ic * sizeof(float));
            std::memcpy(st.blk_tprev[bi].data(), st.a.data() + static_cast<size_t>(cur_T - 1) * ic, static_cast<size_t>(ic) * sizeof(float));

            const int nxt_T = cur_T * s;
            const int N_col = tc.k * oc;
            st.col.resize(static_cast<size_t>(cur_T + 1) * N_col);
            cpu_dense_linear(pool_, st.xin.data(), tc.weight.data(), nullptr, st.col.data(), cur_T + 1, N_col, ic);

            st.b.resize(static_cast<size_t>(nxt_T) * oc);
            pool_.parallel_for(cur_T, [&](int t0_i, int t1_i) {
                for (int ti = t0_i; ti < t1_i; ++ti) {
                    const float* c0 = st.col.data() + static_cast<size_t>(ti) * N_col;
                    const float* c1 = st.col.data() + static_cast<size_t>(ti + 1) * N_col;
                    for (int r = 0; r < s; ++r) {
                        const float* p0 = c0 + static_cast<size_t>(s + r) * oc;
                        const float* p1 = c1 + static_cast<size_t>(r) * oc;
                        float* dst = st.b.data() + static_cast<size_t>(ti * s + r) * oc;
                        for (int c = 0; c < oc; ++c) dst[c] = p0[c] + p1[c] + tc.bias[static_cast<size_t>(c)];
                    }
                }
            });
            st.a.swap(st.b);
            cur_T = nxt_T;

            st.t1.resize(static_cast<size_t>(cur_T) * oc);
            st.t2.resize(static_cast<size_t>(cur_T) * oc);
            for (int r = 0; r < 3; ++r) {
                const auto& ru = dec_->blocks[bi].res[r];
                cpu_snake1d(pool_, st.a.data(), ru.alpha1.data(), st.t1.data(), cur_T, oc);
                cpu_conv1d_causal(pool_, ru.conv1, st.t1.data(), &st.blk_rhist[bi][r], cur_T, st.t2.data(), tout);
                cpu_snake1d(pool_, st.t2.data(), ru.alpha2.data(), st.t2.data(), cur_T, oc);
                cpu_conv1d_causal(pool_, ru.conv2, st.t2.data(), nullptr, cur_T, st.t1.data(), tout);
                for (size_t i = 0; i < st.a.size(); ++i) st.a[i] += st.t1[i];
            }
        }

        // out_snake + out_conv + tanh
        cpu_snake1d(pool_, st.a.data(), dec_->out_snake.data(), st.a.data(), cur_T, 96);
        st.b.resize(static_cast<size_t>(cur_T));
        cpu_conv1d_causal(pool_, dec_->out_conv, st.a.data(), &st.out_conv_hist, cur_T, st.b.data(), tout);
        out.samples.resize(static_cast<size_t>(cur_T));
        for (int i = 0; i < cur_T; ++i) out.samples[static_cast<size_t>(i)] = std::tanh(st.b[static_cast<size_t>(i)]);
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
        if (!dec_) throw std::runtime_error("Drama3Codec CPU decoder is not loaded");
        if (num_codebooks != kCodecNumCodebooks) {
            throw std::invalid_argument("Expected 10 codebooks");
        }
        DecodedAudio out;
        out.sample_rate = kCodecSampleRate;
        if (num_frames <= 0) return out;
        if (chunk_frames <= 0) chunk_frames = 16;

        const auto t0 = std::chrono::steady_clock::now();
        begin_decode_stream(chunk_frames);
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
    CpuThreadPool pool_;
    std::unique_ptr<CpuEncoderWeights> enc_;
    std::unique_ptr<CpuDecoderWeights> dec_;
    std::unique_ptr<CpuStreamState> stream_state_;
};

} // namespace

std::unique_ptr<ICodecBackend> create_cpu_codec_backend() {
    return std::make_unique<CpuCodecBackend>();
}

} // namespace say_a::fitq2::codec_detail
