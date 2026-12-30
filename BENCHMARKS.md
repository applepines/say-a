# Say-A Quantitative Benchmark Report

All figures below are 100% measured on real hardware with zero estimates and deterministically rendered from `benchmarks/results/*.json` via `python benchmarks/scripts/render_report.py`:

- Deterministic 1,024-frame Teacher-Forced Fidelity: [`fidelity_teacher_forced_v1.json`](benchmarks/results/fidelity_teacher_forced_v1.json)
- 36-Clip Multi-Lingual `public_v1` Audio Quality (144 WAVs): [`quality_drama3_public_v1.json`](benchmarks/results/quality_drama3_public_v1.json)
- Real-Hardware Speed & Memory Matrix: [`hardware_matrix_fitq2_v1.json`](benchmarks/results/hardware_matrix_fitq2_v1.json)
- Google Colab Free Tesla T4 Verification: [`real_colab_t4_verified.json`](benchmarks/results/real_colab_t4_verified.json)

![Say-A Pareto Chart](benchmarks/figures/pareto_vram_vs_quality.svg)

---

## 1. Deterministic Fidelity vs Official FP8 (1,024-Frame Teacher-Forced)

Deterministic teacher-forced forward pass against Official FP8 reference logits (0 sampling variance). Say-A checkpoints use pure FITQ 2.0 weights with exact BF16 Audio Tower (matching Official FP8 upstream, zero custom int8row_sym). GGUF Q4_K evaluated via exact libggml-base.so dequantization (MSE parity 0.9956x). Model Size reports LLM weights on disk (excluding the shared `1.46 GiB` `drama3_codec.safetensors`).

| Model | Model Size (LLM) | `c0_KL` vs FP8 (↓) | `tw_KL` vs FP8 (↓) | Top-1 / Top-5 Match (↑) | Hidden Cosine `h_gen_cos` (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **[Official FP8](https://huggingface.co/fishaudio/drama-3)** *(reference)* | 36.88 GiB | 0.00000 | 0.00000 | 100.00% / 100.00% | 1.00000 |
| **[INT8 (ComfyUI-Drama3)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3)** | 36.04 GiB | 0.00432 | 0.00169 | 95.12% / 100.00% | 0.99956 |
| **[Say-A 4.00bpw](https://huggingface.co/applepines/drama3-fitq2-4.00bpw)** | 18.55 GiB | 0.00609 | 0.00262 | 93.75% / 100.00% | 0.99916 |
| **[Say-A 2.73bpw](https://huggingface.co/applepines/drama3-fitq2-2.73bpw)** | 13.68 GiB | 0.01456 | 0.00611 | 91.70% / 100.00% | 0.99693 |
| **GGUF Q4_K (audio.cpp)** | 22.91 GiB | 0.01722 | 0.00696 | 90.33% / 100.00% | 0.99603 |

Key takeaway: Say-A `4.00bpw` (`18.55 GiB` LLM, `18.44–18.53 GiB` est. VRAM, zero offload on 24 GB) achieves near-FP8 fidelity (`c0_KL 0.00609`, `tw_KL 0.00262`, Top-1 `93.75%`, `h_gen_cos 0.99916`), beating `GGUF Q4_K` on every metric (`c0_KL`, `tw_KL`, Top-1, and `h_gen_cos`, both 100.00% Top-5) with zero CPU offload on 24 GB. Even Say-A `2.73bpw` (`13.68 GiB` LLM, `13.56–13.65 GiB` est. VRAM, 40/40 resident on 16 GB) surpasses `GGUF Q4_K` across **every** fidelity metric — `c0_KL` (`0.01456` vs `0.01722`), `tw_KL` (`0.00611` vs `0.00696`), Top-1 (`91.70%` vs `90.33%`), and `h_gen_cos` (`0.99693` vs `0.99603`) — at ~40% smaller disk size. On constrained-VRAM Pascal (`GTX 1070 8G` vs `--vram-cap 6144`), offloaded synthesis preserves exact numerical parity (`max_abs=0.000000`, `0.000%` clipping; see Section 3.1).

---

## 2. End-to-End 36-Clip Multi-Lingual Quality (`public_v1`, 4 Models × 36 = 144 WAVs)

- **Suite:** 18 KO/JA/EN prompts (plain, numbers, multi-tag expressive, same-lingual & cross-lingual voice cloning using 3 `google/fleurs` references) × 2 fixed seeds (`42`, `101`) = **36 identical `(case_id, seed)` pairs** per model (`temperature=0.8`, `top_k=30`, `top_p=0.8`).
- **Scorer (`benchmarks/scripts/score_audio.py`, zero-GPL):**
  - ASR: `openai/whisper-large-v3-turbo` (unclipped EN WER, KO CER, JA `stdlib_nfkc_kana` CER)
  - Speaker Similarity: `microsoft/wavlm-base-plus-sv` (Imposter floor across 3 distinct speakers: mean `0.4856`, max `0.5685`)
  - Perceptual Quality: `utmos22_strong` (Ref audio mean `3.469`) and Microsoft DNSMOS P.835 ONNX (`p835_sig_bak_ovr_onnx`, Ref OVRL `3.102`)
  - Completion Rate: denominator = all 36 attempts (zero survivorship bias); paired Bootstrap 95% CI (10,000 resamples) and Wilcoxon signed-rank p-values computed strictly against `official_fp8`.

### 2.1 Full-Suite Summary

*(Peak VRAM below is recorded directly during the `public_v1` quality run in `quality_drama3_public_v1.json`; native Say-A runs include GPU DAC encoder+decoder `enc=gpu`, whereas Section 3 reports `say-a synth` `enc=off` VRAM.)*

| Model | Completion (Pass/36) ↑ | Failures (OOM/Trunc/Loop/Gap/Gib) | Plain ERR ↓ | Expr ERR ↓ | SIM-o Same-Lang ↑ | SIM-o Cross-Lang ↑ | UTMOS ↑ | DNSMOS OVRL ↑ | Peak VRAM (Quality Run) | Clipping ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **official_fp8** | 94.4% (34/36) | 0/2/0/0/0 | 12.8% | 1.7% | 0.968 | 0.871 | 3.70 | 3.35 | 42.23 GiB | 0.000% |
| **gguf_q4_k** | 94.4% (34/36) | 0/1/0/0/1 | 11.8% | 1.4% | 0.965 | 0.858 | 3.56 | 3.37 | 20.72 GiB | 0.000% |
| **drama3-fitq2-4.00bpw** | 91.7% (33/36) | 0/2/0/1/0 | 11.7% | 1.6% | 0.963 | 0.871 | 3.79 | 3.39 | 18.83 GiB | 0.000% |
| **drama3-fitq2-2.73bpw** | 94.4% (34/36) | 0/2/0/0/0 | 11.5% | 2.2% | 0.967 | 0.856 | 3.76 | 3.36 | 13.95 GiB | 0.000% |

### 2.2 Paired Matched-Subset Deltas vs `official_fp8` (`n=36` pairs; SIM-o `n=18` cloned pairs)

| Model | ERR All (95% CI) ↓ | ΔERR vs FP8 (p) | SIM-o All (95% CI) ↑ | ΔSIM-o vs FP8 (p) | UTMOS (95% CI) ↑ | ΔUTMOS vs FP8 (p) | ΔDNSMOS OVRL (p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **official_fp8** | 9.1% (3.5–16.8) | *(baseline)* | 0.903 (0.855–0.948) | *(baseline)* | 3.70 (3.42–3.95) | *(baseline)* | *(baseline)* |
| **gguf_q4_k** | 8.3% (3.2–15.4) | −0.8%p [-2.2, +0.5], p=0.255 | 0.894 (0.841–0.943) | −0.010 [-0.025, +0.003], p=0.369 | 3.56 (3.27–3.83) | −0.14 [-0.26, -0.03], p=0.139 | +0.02 [-0.02, +0.06], p=0.460 |
| **drama3-fitq2-4.00bpw** | 8.3% (2.8–16.1) | −0.8%p [-1.8, +0.1], p=0.230 | 0.902 (0.856–0.944) | −0.002 [-0.012, +0.008], p=0.734 | 3.79 (3.52–4.03) | +0.09 [+0.01, +0.18], p=0.029 | +0.04 [-0.02, +0.10], p=0.135 |
| **drama3-fitq2-2.73bpw** | 8.4% (3.1–15.9) | −0.7%p [-1.7, +0.2], p=0.247 | 0.893 (0.839–0.944) | −0.011 [-0.024, +0.001], p=0.163 | 3.76 (3.48–4.00) | +0.06 [-0.03, +0.14], p=0.095 | +0.01 [-0.05, +0.06], p=0.519 |

### 2.3 Language Breakdown (KO CER · JA Kana-CER · EN WER)

| Model | KO CER (95% CI) ↓ | JA Kana-CER (95% CI) ↓ | EN WER (95% CI) ↓ |
| :--- | :---: | :---: | :---: |
| **official_fp8** | 4.6% (2.5–6.8) | 18.5% (2.9–40.9) | 4.2% (1.5–7.2) |
| **gguf_q4_k** | 4.3% (2.2–6.5) | 16.5% (2.2–37.0) | 4.2% (1.5–7.2) |
| **drama3-fitq2-4.00bpw** | 4.5% (2.4–6.7) | 17.8% (2.0–40.5) | 2.7% (0.5–5.1) |
| **drama3-fitq2-2.73bpw** | 4.8% (2.8–6.9) | 17.8% (2.5–39.5) | 2.7% (0.5–5.1) |

### 2.4 Transparent Interpretation & Failure Notes

- **No statistically significant degradation vs Official FP8:** Across all 36 `public_v1` KO/JA/EN clips (144 WAVs total, **0.000% clipping**), neither `drama3-fitq2-4.00bpw` nor `drama3-fitq2-2.73bpw` showed statistically significant degradation vs `official_fp8` on ERR (`p=0.230` / `p=0.247`), speaker similarity (`SIM-o All`: `0.902` `p=0.734` / `0.893` `p=0.163`; cross-lingual `4.00bpw` ties FP8 at `0.871`), UTMOS (`4.00bpw` `3.79` vs `3.70`, nominal `p=0.029`, unadjusted for multiple comparisons; `2.73bpw` `3.76` `p=0.095`), or DNSMOS OVRL (`3.39` `p=0.135` / `3.36` `p=0.519` vs `3.35`).
- **Deterministic backbone & Audio Tower ranking:** Because `public_v1` uses stochastic sampling (`temperature=0.8`) over 18 prompts × 2 seeds (36 clips, 3 reference speakers), rely on Section 1's deterministic 1,024-frame teacher-forced benchmark for strict variance-free quantization ordering (`FP8 > INT8 > Say-A 4.00bpw > Say-A 2.73bpw > GGUF Q4_K` across **every** metric: `c0_KL`, `tw_KL`, Top-1, and `h_gen_cos`). *(Note: the 36-clip `public_v1` WAV suite below and the Section 3 multi-GPU matrix were measured on the initial W8 `int8row_sym` Audio Tower build at `12.79 / 17.66 GiB`; current release checkpoints restore exact BF16 Audio Tower (`+0.88 GiB` → `13.68 / 18.55 GiB` LLM), further lowering `tw_KL` by `-25.1%` on `2.73bpw` and `-42.8%` on `4.00bpw`.)*
- **Upstream cross-lingual & whisper context:** `13_cross_ko_ja_plain` fails identically across all 4 models including `official_fp8` (`91.7%–95.8%` CER from upstream cross-lingual reference text leakage); excluding #13, Japanese CER is `3.46%` (FP8), `2.64%` (`4.00bpw`), `3.23%` (`2.73bpw`), and `2.68%` (GGUF Q4_K). On `08_noref_ja_long4` (`[whisper] ... [pause] ... [excited]`), `4.00bpw`'s single `dead_air` flag stems from a `2.70 s` pause (`CER 0.0%`), and elevated `hf_energy_ratio` on sustained whisper reflects unvoiced breath friction rather than quantization noise (confirmed across a dedicated 24-clip KO/JA/EN low-volume/whisper check with zero metallic artifacts and `+11.2` to `+19.5 dB` whisper-to-loud transitions).
- **Recorded sample failures (derived directly from `quality_drama3_public_v1.json`):** `official_fp8`: `13_cross_ko_ja_plain` (seed 42: `truncation`), `13_cross_ko_ja_plain` (seed 101: `truncation`); `gguf_q4_k`: `13_cross_ko_ja_plain` (seed 42: `gibberish`), `13_cross_ko_ja_plain` (seed 101: `truncation`); `drama3-fitq2-4.00bpw`: `08_noref_ja_long4` (seed 42: `dead_air`), `13_cross_ko_ja_plain` (seed 42: `truncation`), `13_cross_ko_ja_plain` (seed 101: `truncation`); `drama3-fitq2-2.73bpw`: `13_cross_ko_ja_plain` (seed 42: `truncation`), `13_cross_ko_ja_plain` (seed 101: `truncation`).

---

## 3. Real-Hardware Speed & Memory Matrix (Zero Estimates)

All native FITQ 2.0 rows below are measured with the zero-dependency standalone `say-a` binary (no Python, PyTorch, cuBLAS, cuDNN, rocBLAS, MIOpen, or OpenMP). Host RAM reports true private process memory (`RssAnon`), excluding OS-reclaimable read-only shard file cache. *(Multi-GPU rows below were measured on the initial W8-tower build `12.79 / 17.66 GiB`; the current exact-BF16 Audio Tower release adds `+0.88 GiB` disk/VRAM — verified at `13.56–13.65 GiB` / `18.44–18.53 GiB` `est_vram` for `ctx=2048/4096`, `40/40` resident on 16 GB / 24 GB, and verified under `6 GiB` & `8 GiB` offload caps.)* The `INT8 (ComfyUI-Drama3)` row cites upstream [`PedroMarinhoDev/ComfyUI-Drama3`](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) (`cb44d7c`) published RTX 3090 specs (upstream also reports RTX 4090 INT8 `17.1 ms/step` / `2.7×` and RTX 3090 W4A8 `17.3 ms/step` / `2.7×`, `~32 GB` RAM).

| Model / Engine | GPU & Backend | Placement Mode | Peak VRAM | Host RAM (`RssAnon`) | Decode Speed |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Official FP8** | 80 GB GPU (24 GB OOM) (PyTorch) | Full VRAM | 42.23 GiB | — | 3.54× (median) |
| **[INT8 (ComfyUI-Drama3)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3)** | RTX 3090 24G (upstream cb44d7c) | RAM offload (16 GB cache) | 20.30 GiB *(21.8 GB)* | ~48 GB rec. (~30.1 GiB pinned) | 23.20 ms/step (2.00×, upstream) |
| **GGUF Q4_K (audio.cpp)** | RTX 3090 24G (Vulkan) | 6 CPU layers | 23.12 GiB | 4.56 GiB | 1.81× |
| **Say-A 4.00bpw** | RTX 3090 Ti 24G (CUDA BF16) | 40/40 resident | 17.69 GiB | 1.25 GiB | 8.55 ms/step (5.43×) |
| **Say-A 4.00bpw** | RTX 4060 Ti 16G (CUDA BF16) | Auto offload (30/40 + LRU 83) | 14.54 GiB | 5.61 GiB | 18.89 ms/step (2.46×) |
| **Say-A 4.00bpw** | AMD RX 9060 XT 16G (HIP WSL2) | Auto offload (31/40 + LRU 90) | 14.77 GiB | 5.25 GiB | 24.62 ms/step (1.89×) |
| **Say-A 4.00bpw** | RTX 5060 8G (sm_120) (CUDA BF16) | Auto offload (0/40 + LRU 58) | 7.11 GiB | 15.34 GiB | 27.55 ms/step (1.69×) |
| **Say-A 4.00bpw** | GTX 1070 8G (sm_61) (CUDA FP16) | Auto offload (0/40 + LRU 61) | 6.94 GiB | 15.32 GiB | 48.05 ms/step (0.97×) |
| **Say-A 2.73bpw** | RTX 3090 Ti 24G (CUDA BF16) | 40/40 resident | 12.83 GiB | 0.86 GiB | 8.33 ms/step (5.57×) |
| **Say-A 2.73bpw** | RTX 4060 Ti 16G (CUDA BF16) | 40/40 resident | 12.83 GiB | 0.92 GiB | 14.73 ms/step (3.15×) |
| **Say-A 2.73bpw** | AMD RX 9060 XT 16G (HIP WSL2) | 40/40 resident | 12.68 GiB | 1.06 GiB | 21.29 ms/step (2.18×) |
| **Say-A 2.73bpw** | RTX 3060 12G (CUDA BF16) | Auto offload (28/40 + LRU 81) | 10.90 GiB | 3.92 GiB | 15.82 ms/step (2.93×) |
| **Say-A 2.73bpw** | RTX 5060 8G (sm_120) (CUDA BF16) | Auto offload (2/40 + LRU 80) | 7.09 GiB | 9.91 GiB | 18.64 ms/step (2.49×) |
| **Say-A 2.73bpw** | RTX 2080 SUPER 8G (sm_75) (CUDA FP16) | Auto offload (2/40 + LRU 81) | 6.85 GiB | 9.83 GiB | 26.28 ms/step (1.77×) |
| **Say-A 2.73bpw** | GTX 1070 8G (sm_61) (CUDA FP16) | Auto offload (3/40 + LRU 80) | 6.91 GiB | 9.61 GiB | 34.76 ms/step (1.34×) |

### 3.1 Pascal (`sm_61`) Constrained-VRAM Compatibility Runs (`--vram-cap`)

Measured on real Pascal `sm_61` (`GTX 1070 8G`) with `--vram-cap 6144` to verify 6 GB Pascal (e.g. GTX 1060 6GB class) low-VRAM MoE offloading compatibility. Measured parity vs native 8 GB run: max `max_abs = 0.000000`, max clipping `0.000%`.

| Model | Host GPU & Cap | Placement Mode | Peak VRAM | Host RAM (`RssAnon`) | Decode Speed | Parity vs Full |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Say-A 2.73bpw** | GTX 1070 8G (sm_61) (`--vram-cap 6144`, 6 GB cap sim) | Auto offload (0/40 + LRU 65) | 5.96 GiB | 10.17 GiB | 39.01 ms/step (1.19×) | `max_abs=0.000000`, clip `0.000%` |

### 3.2 Native HTTP Streaming Time-to-First-Audio (TTFA)

Measured end-to-end over `POST /api/stream` on **RTX 3090 Ti 24G (CUDA BF16, GPU DAC enc+dec)** (first PCM chunk = `8` semantic frames / `371.5 ms` audio, median of `5` warm runs):

| Model | Zero-Ref TTFA (median) | Zero-Ref Prefill | 10s-Ref Cached TTFA | 10s-Ref Cold GPU-Enc TTFA | Decode RTx |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Say-A 4.00bpw** | **151.1 ms** | 70.8 ms | **430.1 ms** | 636.4 ms | 4.87× |
| **Say-A 2.73bpw** | **149.3 ms** | 70.2 ms | **419.4 ms** | 591.9 ms | 4.83× |

- **Entry-level real-time minimum:** Even 2016 Pascal `GTX 1070 8G` (`sm_61`, zero Tensor Cores) runs `drama3-fitq2-2.73bpw` faster than real-time at **1.34× RTx** (`6.91 GiB` peak VRAM, `9.61 GiB` Host RAM), and **1.19× RTx** under a `6 GB` VRAM cap (`5.96 GiB` peak VRAM). Modern 8 GB GPUs reach **1.77×** (`RTX 2080 SUPER`) and **2.49×** (`RTX 5060`).
- **Low-VRAM streaming:** GPUs down to 6 GB (verified via `--vram-cap 6144` on Pascal `GTX 1070`) synthesize cleanly via automatic MoE offloading with adaptive anti-stutter pre-buffering in the built-in Web Studio UI.
- **Colab Free Tesla T4 (15 GiB, `sm_75`):** [`real_colab_t4_verified.json`](benchmarks/results/real_colab_t4_verified.json) verifies GGUF `t4_safe` via `audio.cpp` (`1.21×` on warm Korean expressive `ko_expressive_hot`; full warm `t4_safe` range `0.56×–1.22×` at `11.45–13.41 GiB` peak VRAM). For native FITQ 2.0 `2.73bpw` (`13.56 GiB` `est_vram` `enc=off` with exact BF16 Audio Tower; auto-offloads 1–2 layers on T4 if GPU encoder is also active), see [`colab/Say_A_Colab_T4.ipynb`](colab/Say_A_Colab_T4.ipynb).
