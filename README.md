# Say-A

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)
[![Build Native Engine](https://github.com/applepines/say-a/actions/workflows/build_native.yml/badge.svg)](https://github.com/applepines/say-a/actions/workflows/build_native.yml)
[![GPU: CUDA 12.x | AMD ROCm HIP](https://img.shields.io/badge/GPU-CUDA_12.x_%7C_AMD_ROCm_HIP-76B900.svg)](native/fitq2/BUILD.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

**English** | [한국어](README.ko.md)

**Say-A** is a zero-Python standalone C++20 CUDA / AMD HIP TTS inference engine, built-in Server Console, and REST / OpenAI-compatible API server that runs 35B-class voice-cloning MoE TTS models ([Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3), quantized with [FITQ 2.0](https://github.com/Morrowmake/fitq)) faster than real-time from **6–8 GB GPUs (even 2016 Pascal GTX 1070)** up to **24 GB workstations (5.5× RTx)** — plus an optional Python server for multi-family GGUF models across Windows, Linux, WSL2, AMD Vulkan, Apple Metal, and CPU-only systems.

- **Zero-dependency native engine (`native/fitq2`):** Single C++20 binary (`say-a` / `say-a.exe`) with **no Python, PyTorch, Triton, CUDA Toolkit, cuBLAS, cuDNN, rocBLAS, MIOpen, FFmpeg, or OpenMP** runtime dependencies. Supports NVIDIA CUDA (`sm_61+`: GTX 10xx through RTX 50xx, driver-only static runtime) and AMD ROCm/HIP (`RDNA2/3/4`, `CDNA2/3`, and Unified Memory APUs).
- **2-tier [FITQ 2.0](https://github.com/Morrowmake/fitq) lineup (`2.73bpw` & `4.00bpw`, pure FITQ 2.0 + exact BF16 Audio Tower):**
  - **`2.73bpw` (`13.68 GiB` LLM · `13.56–13.65 GiB` `est_vram`):** Surpasses `GGUF Q4_K` (`22.91 GiB`) across **every** deterministic fidelity metric (`c0_KL 0.01456` vs `0.01722`, `tw_KL 0.00611` vs `0.00696`, Top-1 `91.70%` vs `90.33%`, `h_gen_cos 0.99693` vs `0.99603`) and perceptual quality (`UTMOS 3.76` vs `3.56`) at ~40% smaller size — **40/40 full-resident on 16 GB GPUs** (`ctx=4096` auto-enabled) and verified cleanly across **12 GB**, **8 GB**, and **6 GB VRAM cap** offload tiers.
  - **`4.00bpw` (`18.55 GiB` LLM · `18.44–18.53 GiB` `est_vram`, 24 GB Flagship):** Fits **40/40 full-resident on 24 GB GPUs with zero CPU offload** (`~5×` real-time, `ctx=4096` auto-enabled, `5.5 GiB` spare VRAM), beats `GGUF Q4_K` across every fidelity metric (`c0_KL 0.00609`, `tw_KL 0.00262`, `Top-1 93.75%`), ties Official FP8 in cross-lingual voice cloning (`SIM-o 0.8710`), and shows no statistically significant degradation vs FP8 across all `public_v1` metrics (`UTMOS 3.79`, `DNSMOS 3.39`). Also runs via auto-offload on 16 GB and 8 GB GPUs.
- **Built-in Server Console & REST / OpenAI API:** Minimal KO/EN & Light/Dark Server Console (live model hot-swap, multi-GPU switching, live VRAM & System RAM meters, quick Single/Dialogue/Random inference testbench, Cloudflare Quick Tunnel toggle, FIFO queue up to 16), `/docs`, `GET /v1/models`, `POST /v1/tts`, `POST /v1/tts/batch`, `POST /v1/audio/speech`, `SAY_A_API_KEY` + fail-closed `--allow-ip` protection.

## Checkpoints & Hardware Requirements

Each Hugging Face repository is self-contained and bundles `drama3_codec.safetensors` (`1.46 GiB`), so a single download is enough to run. *(The native engine also dynamically loads any valid FITQ 2.0 Drama 3 checkpoint placed under `models/`.)*

| Checkpoint | Hugging Face | Disk Size (w/ codec) | Full-Resident VRAM | 1× Real-Time Verified Min GPU | Recommended System RAM | Best For |
|---|---|---:|---:|---:|---:|---|
| **`drama3-fitq2-2.73bpw`** *(Default)* | [applepines/drama3-fitq2-2.73bpw](https://huggingface.co/applepines/drama3-fitq2-2.73bpw) | 15.14 GiB | 16 GB+ (`13.56–13.65 GiB` `est_vram`) | **GTX 1070 8G** / **6 GB cap** (`5.51 GiB` verified) | 16 GB (6–24 GB GPUs) | Universal default — 6–16 GB GPUs & Colab T4; beats GGUF Q4_K on every metric |
| **`drama3-fitq2-4.00bpw`** *(Flagship)* | [applepines/drama3-fitq2-4.00bpw](https://huggingface.co/applepines/drama3-fitq2-4.00bpw) | 20.01 GiB | 24 GB+ (`18.44–18.53 GiB` `est_vram`, 0 offload) | **RTX 5060 8G** / **16 GB** | 16 GB (16–24 GB GPUs) · 24–32 GB (8 GB offload) | 24 GB flagship (`c0_KL 0.00609`, `tw_KL 0.00262`, FP8 cross-lingual SIM-o tie) |

## Audio Sample Comparison (Official FP8 vs INT8 vs 4.00bpw vs 2.73bpw)

Zero-reference multilingual dialogue samples generated with the same seed (`42`) and sampling settings (`temperature=0.8`, `top_k=30`, `top_p=0.8`). All 24 clips have `0.000%` clipping, clean EOS, ASR verification, and linear gain matching (`-18 dBFS` active RMS) for fair listening comparison.

Click any link to play in GitHub's audio player:

| Language | Prompt | Official FP8 | INT8 | 4.00bpw | 2.73bpw |
|---|---|---:|---:|---:|---:|
| Korean · Short | 잠깐만, 그냥 그렇게 가면 어떡해. 아까 하려던 말, 아직 끝까지 안 들었잖아. | [Play (7.7 s)](demos/ko_short_fp8.mp3) | [Play (7.6 s)](demos/ko_short_int8.mp3) | [Play (7.3 s)](demos/ko_short_4.00bpw.mp3) | [Play (6.6 s)](demos/ko_short_2.73bpw.mp3) |
| Korean · Long | 비 오는 날엔 꼭 이 골목 끝 포장마차가 생각나더라. 예전에 우리 둘이 우산도 없이 뛰어 들어와서, 젖은 옷 털면서 한참을 웃었잖아. 그때는 뭐가 그렇게 대단한 일인지 몰랐는데, 시간이 지나고 나니까 그런 평범한 밤이 제일 오래 남는 것 같아. 오늘은 그냥 아무 생각 말고 천천히 걷자. | [Play (24.9 s)](demos/ko_long_fp8.mp3) | [Play (23.1 s)](demos/ko_long_int8.mp3) | [Play (22.9 s)](demos/ko_long_4.00bpw.mp3) | [Play (23.8 s)](demos/ko_long_2.73bpw.mp3) |
| Japanese · Short | ねえ、そんな顔しないでよ。まだ終わったわけじゃないんだから、もう少しだけ信じてみよう。 | [Play (9.3 s)](demos/ja_short_fp8.mp3) | [Play (9.1 s)](demos/ja_short_int8.mp3) | [Play (9.2 s)](demos/ja_short_4.00bpw.mp3) | [Play (9.5 s)](demos/ja_short_2.73bpw.mp3) |
| Japanese · Long | 終電が過ぎてから、駅前の通りって急に静かになるよね。さっきまであんなに急いでたのに、いざ歩き出すと、なんだかこのまま遠回りしたくなってきた。明日のことは明日考えればいいよ。ほら、自販機で温かいコーヒーでも買って、ゆっくり話しながら帰ろう。 | [Play (21.3 s)](demos/ja_long_fp8.mp3) | [Play (22.2 s)](demos/ja_long_int8.mp3) | [Play (21.8 s)](demos/ja_long_4.00bpw.mp3) | [Play (24.8 s)](demos/ja_long_2.73bpw.mp3) |
| English · Short | Hold on, don't walk away just yet. You know I wouldn't have come all this way if it didn't matter. | [Play (7.4 s)](demos/en_short_fp8.mp3) | [Play (6.7 s)](demos/en_short_int8.mp3) | [Play (7.5 s)](demos/en_short_4.00bpw.mp3) | [Play (6.6 s)](demos/en_short_2.73bpw.mp3) |
| English · Long | I still remember the night we missed the last train out of the city. Neither of us had a plan, our phones were almost dead, and it started pouring ten minutes after we left the station. Looking back, we were freezing and exhausted, yet somehow that was the first time in years I actually felt free. | [Play (23.2 s)](demos/en_long_fp8.mp3) | [Play (23.8 s)](demos/en_long_int8.mp3) | [Play (23.6 s)](demos/en_long_4.00bpw.mp3) | [Play (24.4 s)](demos/en_long_2.73bpw.mp3) |

## Quickstart

### Option A — Standalone Native Engine (`say-a`, Zero Python)

Download a prebuilt package from [GitHub Releases](https://github.com/applepines/say-a/releases) (`say-a-windows-x64.zip` or `say-a-linux-x64.tar.gz`, with one-click launchers `run_windows.bat` and `run_linux.sh`), or build from source (see [native/fitq2/BUILD.md](native/fitq2/BUILD.md)).

**Where to put model weights (prebuilt package):**

```text
say-a-windows-x64/  (or say-a-linux-x64/)
├── say-a.exe  /  run_windows.bat    (Linux: say-a  /  run_linux.sh)
└── models/
    ├── drama3-fitq2-2.73bpw/        # Default recommended (6–16 GB+ GPUs & Colab T4, bundles drama3_codec.safetensors)
    └── drama3-fitq2-4.00bpw/        # Flagship (16–24 GB+ GPUs; enables live UI model switching)
```

*(When downloading a second model, skip the duplicate 1.46 GiB codec with `--exclude drama3_codec.safetensors` — `say-a` automatically shares `drama3_codec.safetensors` from `models/` or any sibling model folder. To use a custom path, set `SAY_A_MODEL_DIR`.)*

**One-click launch (prebuilt package or repo):**

```bash
# Linux (auto-detects binary & checkpoint, or downloads 2.73bpw, starts Server Console on :8877)
./run_linux.sh               # inside extracted release package (or ./scripts/run_native_linux.sh in repo)
./run_linux.sh 4.00bpw

# Windows: double-click run_windows.bat (or .\scripts\run_native_windows.bat in repo)
.\run_windows.bat
```

**Build from source & CLI usage:**

```bash
# 1a) Linux x86_64 — NVIDIA CUDA (CUDA Toolkit 12.0+ / 12.8+, CMake 3.27+, Ninja; auto-selects sm_61..sm_120)
cmake -S native/fitq2 -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-linux --parallel

# 1b) Linux / WSL2 — AMD ROCm/HIP (ROCm 6.4+/7.2+, CMake 3.28+, zero rocBLAS/MIOpen)
cmake -S native/fitq2 -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSAY_A_BACKEND=HIP \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES="gfx1200"   # e.g. gfx1030;gfx1100;gfx1151;gfx1200;gfx90a;gfx942
cmake --build build-hip --parallel

# 2) Download a self-contained checkpoint (includes drama3_codec.safetensors)
hf download applepines/drama3-fitq2-2.73bpw --local-dir ./models/drama3-fitq2-2.73bpw

# 3) Start Server Console + REST API (port 8877, zero Python)
./build-linux/say-a serve -m ./models/drama3-fitq2-2.73bpw --port 8877

# Optional: Cloudflare Quick Tunnel (off by default; SAY_A_API_KEY required)
export SAY_A_API_KEY="your-secret-token"
./build-linux/say-a serve -m ./models/drama3-fitq2-2.73bpw --port 8877 --cloudflare-tunnel

# One-shot CLI voice cloning
./build-linux/say-a synth \
  -m ./models/drama3-fitq2-2.73bpw \
  --ref ./samples/ref.wav \
  --ref-text "Reference transcript matching the audio." \
  --text "Hello! This speech was synthesized by Say-A." \
  -o output.wav --seed 42

# Explicit VRAM cap (e.g. 6 GiB)
./build-linux/say-a synth -m ./models/drama3-fitq2-2.73bpw --text "..." -o out.wav --vram-cap 6144
```

Server Console: `http://127.0.0.1:8877/` · API Docs: `http://127.0.0.1:8877/docs` · OpenAPI: `http://127.0.0.1:8877/openapi.json`

### Option B — Python Web Studio & REST API Server (`say_a`)

Lightweight GGUF (`audio.cpp`) and HTTP bridge modes need only the 5 packages in `requirements.txt`. Optional PyTorch backends (`fitq_drama3`, `irodori_native`) additionally use PyTorch and `requirements-fitq.txt`.

```bash
pip install -r requirements.txt

# Default launch (127.0.0.1:8877, auto VRAM planning, tunnel off)
python -m say_a --model-dir ./models --allowed-ref-dir ./samples --memory-mode auto --autoload

# Explicit VRAM budget cap (GiB)
python -m say_a --model-dir ./models --vram-budget 10 --autoload

# Optional: Cloudflare Quick Tunnel (SAY_A_API_KEY required)
export SAY_A_API_KEY="your-secret-token"
python -m say_a --model-dir ./models --cloudflare-tunnel --autoload
```

- Windows guide & scripts: [docs/WINDOWS.md](docs/WINDOWS.md) (`scripts/run_native_windows.bat`, `scripts/setup_windows.ps1`, `scripts/run_windows.ps1`)
- Google Colab T4 notebook (`2.73bpw` fits 15 GiB VRAM, auto-offloading 1–2 layers if GPU encoder is also active): [colab/Say_A_Colab_T4.ipynb](colab/Say_A_Colab_T4.ipynb)

## Benchmarks

All numbers below are measured on real hardware (AMD WSL2 VRAM reflects `say-a` HIP allocator telemetry). Full `public_v1` evaluation tables and Pareto chart are in [BENCHMARKS.md](BENCHMARKS.md) and native build/verification details are in [native/fitq2/BUILD.md](native/fitq2/BUILD.md).

### 1. Deterministic Fidelity vs Official FP8 (1,024-Frame Teacher-Forced)

Measured deterministically against [Official FP8 (`fishaudio/drama-3`)](https://huggingface.co/fishaudio/drama-3) logits over 1,024 teacher-forced frames to eliminate stochastic sampling noise. **Model Size** reports LLM weights on disk (excluding the shared `1.46 GiB` `drama3_codec.safetensors`).

| Model | Model Size (LLM) | c0_KL (↓) | tw_KL (↓) | Top-1 / Top-5 (↑) | Hidden Cosine (↑) |
|---|---:|---:|---:|---:|---:|
| [Official FP8](https://huggingface.co/fishaudio/drama-3) *(reference)* | 36.88 GiB | 0.00000 | 0.00000 | 100.0% / 100.0% | 1.00000 |
| [INT8 (ComfyUI-Drama3)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | 36.04 GiB | 0.00432 | 0.00169 | 95.12% / 100.00% | 0.99956 |
| **Say-A FITQ 2.0 4.00bpw** | **18.55 GiB** | **0.00609** | **0.00262** | **93.75% / 100.00%** | **0.99916** |
| **Say-A FITQ 2.0 2.73bpw** | **13.68 GiB** | **0.01456** | **0.00611** | **91.70% / 100.00%** | **0.99693** |
| GGUF Q4_K (audio.cpp) | 22.91 GiB | 0.01722 | 0.00696 | 90.33% / 100.00% | 0.99603 |

- On the 36-clip `public_v1` KO/JA/EN suite ([BENCHMARKS.md](BENCHMARKS.md), [quality_drama3_public_v1.json](benchmarks/results/quality_drama3_public_v1.json), 144 WAVs, **0.000% clipping**), neither `4.00bpw` nor `2.73bpw` showed statistically significant degradation vs Official FP8 on any metric:
  - **`4.00bpw`:** ERR `8.35%` vs `9.11%` (`p=0.230`), **SIM-o Cross-Lang `0.8710` (exact FP8 tie)**, SIM-o All `0.9016` vs `0.9034` (`p=0.734`), UTMOS `3.79` vs `3.70` (nominal `p=0.029`, unadjusted), DNSMOS `3.39` vs `3.35` (`p=0.135`).
  - **`2.73bpw`:** ERR `8.44%` (`p=0.247`), SIM-o Same-Lang `0.9673`, SIM-o All `0.8929` (`p=0.163`), UTMOS `3.76` (`p=0.095`), DNSMOS `3.36` (`p=0.519`).
  - A dedicated 24-clip KO/JA/EN low-volume / whisper stress check (`4.00bpw` vs `2.73bpw`) also confirmed clean unvoiced whisper synthesis with zero metallic artifacts and intact whisper-to-loud transitions (`+11.2` to `+19.5 dB`).
- Streaming TTFA on RTX 3090 Ti (`POST /api/stream`, 8-frame first chunk, GPU DAC `enc+dec`): **`151.1 ms`** (`4.00bpw`) / **`149.3 ms`** (`2.73bpw`) zero-ref; **`430.1 ms`** / **`419.4 ms`** cached 10 s reference.

### 2. Real-Hardware Speed & Memory Footprint (5 NVIDIA Generations + AMD RDNA4)

Host RAM reports true private process memory (`RssAnon`, excluding OS-reclaimable shard file cache; completed shards are unmapped immediately during sequential loading). The `INT8 (ComfyUI-Drama3)` row cites upstream [`PedroMarinhoDev/ComfyUI-Drama3`](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) (`cb44d7c`) official RTX 3090 specs (upstream also reports RTX 4090 INT8 `17.1 ms/step` / `2.7×` and RTX 3090 W4A8 `17.3 ms/step` / `2.7×`, `~32 GB` RAM). Constrained-VRAM offload on Pascal (`GTX 1070 8G` vs `--vram-cap 6144`) preserves exact parity (`max_abs=0.000000`, `0.000%` clipping). AMD WSL2 VRAM reflects `say-a` HIP allocator telemetry (`est_vram`). *(Multi-GPU rows below and the 36-clip `public_v1` quality suite were measured on the initial W8-tower build `12.79 / 17.66 GiB`; current exact-BF16 Audio Tower checkpoints add `+0.88 GiB` VRAM while cutting `tw_KL` by `-25.1% / -42.8%` and keeping `40/40` residency on 16 GB / 24 GB plus verified `6 GiB` / `8 GiB` offload caps.)*

| Model / Engine | GPU & Backend | Placement Mode | Peak VRAM | Host RAM (`RssAnon`) | Decode Speed |
|---|---|---|---:|---:|---:|
| [Official FP8](https://huggingface.co/fishaudio/drama-3) | 80 GB GPU (24 GB OOM) | Full VRAM | 42.23 GiB | — | 3.54× (median) |
| [INT8 (ComfyUI-Drama3)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | RTX 3090 24G (upstream `cb44d7c`) | RAM offload (16 GB cache) | 20.30 GiB *(21.8 GB)* | ~48 GB rec. *(~30.1 GiB pinned)* | 23.20 ms/step (2.00×, upstream) |
| GGUF Q4_K (audio.cpp) | RTX 3090 24G (Vulkan) | 6 CPU layers | 23.12 GiB | 4.56 GiB | 1.81× |
| **Say-A 4.00bpw** | RTX 3090 Ti 24G (CUDA BF16) | 40/40 resident | 17.69 GiB | 1.25 GiB | **8.55 ms/step (5.43×)** |
| **Say-A 4.00bpw** | RTX 4060 Ti 16G (CUDA BF16) | 30/40 + LRU 83 | 14.54 GiB | 5.61 GiB | **18.89 ms/step (2.46×)** |
| **Say-A 4.00bpw** | AMD RX 9060 XT 16G (HIP WSL2) | 31/40 + LRU 90 | 14.77 GiB | 5.25 GiB | **24.62 ms/step (1.89×)** |
| **Say-A 4.00bpw** | RTX 5060 8G (CUDA BF16 `sm_120`) | 0/40 + LRU 58 | 7.11 GiB | 15.34 GiB | **27.55 ms/step (1.69×)** |
| **Say-A 4.00bpw** | GTX 1070 8G (CUDA FP16 `sm_61`) | 0/40 + LRU 61 | 6.94 GiB | 15.32 GiB | 48.05 ms/step (0.97×) |
| **Say-A 2.73bpw** | RTX 3090 Ti 24G (CUDA BF16) | 40/40 resident | 12.83 GiB | 0.86 GiB | **8.33 ms/step (5.57×)** |
| **Say-A 2.73bpw** | RTX 4060 Ti 16G (CUDA BF16) | 40/40 resident | 12.83 GiB | 0.92 GiB | **14.73 ms/step (3.15×)** |
| **Say-A 2.73bpw** | AMD RX 9060 XT 16G (HIP WSL2) | 40/40 resident | 12.68 GiB | 1.06 GiB | **21.29 ms/step (2.18×)** |
| **Say-A 2.73bpw** | RTX 3060 12G (CUDA BF16) | 28/40 + LRU 81 | 10.90 GiB | 3.92 GiB | **15.82 ms/step (2.93×)** |
| **Say-A 2.73bpw** | RTX 5060 8G (CUDA BF16 `sm_120`) | 2/40 + LRU 80 | 7.09 GiB | 9.91 GiB | **18.64 ms/step (2.49×)** |
| **Say-A 2.73bpw** | RTX 2080 SUPER 8G (CUDA FP16 `sm_75`) | 2/40 + LRU 81 | 6.85 GiB | 9.83 GiB | **26.28 ms/step (1.77×)** |
| **Say-A 2.73bpw** | GTX 1070 8G (CUDA FP16 `sm_61`) | 3/40 + LRU 80 | 6.91 GiB | 9.61 GiB | **34.76 ms/step (1.34×)** |
| **Say-A 2.73bpw** | GTX 1070 8G (`--vram-cap 6144`, 6 GB cap) | 0/40 + LRU 65 | 5.96 GiB | 10.17 GiB | **39.01 ms/step (1.19×)** |

## API Endpoints

REST and OpenAI-compatible TTS endpoints served at `http://127.0.0.1:8877` (interactive Swagger UI at `/docs`). Non-loopback bindings and tunnels require `SAY_A_API_KEY` / `--api-key`.

| Endpoint | Native (`say-a serve`) | Python (`say_a`) | Description |
|---|:---:|:---:|---|
| `GET /v1/models` | ✓ | ✓ | List available local models/checkpoints and currently active model |
| `POST /v1/tts` | ✓ (JSON, WAV/PCM, FIFO queue ≤16) | ✓ (JSON/MsgPack, WAV/PCM/MP3/Opus) | Speech synthesis with `model` auto-switching and reference `start_sec`/`end_sec` trimming |
| `POST /v1/tts/batch` | ✓ (1–32 items, WAV/PCM) | ✓ (1–32 items, WAV/PCM/MP3/Opus) | Sequential GPU batch synthesis (auto-switches model & stages shared references once) |
| `POST /v1/audio/speech` | ✓ | ✓ | OpenAI TTS compatibility alias with `model` auto-switching |
| `POST /api/model/switch` | ✓ | — | Explicitly switch active GPU checkpoint live |
| `POST /api/stream` | ✓ | — | Native Server Console real-time PCM16 chunked stream |
| `WS /v1/tts/live` | — | ✓ | Bidirectional live streaming (`start` → `text` → `flush` → `stop`) |
| `GET / POST / PATCH / DELETE /model` | — | ✓ | Local voice model registry (`reference_id` reuse) |
| `GET / POST /v1/memory*` | — | ✓ | Live VRAM/RAM telemetry, cache purge, VRAM unload (`0 B`), and live reload |
| `GET /docs`, `/openapi.json`, `/health` | ✓ | ✓ | Interactive API docs and server health |

```bash
curl -X POST http://127.0.0.1:8877/v1/tts \
  -H "Authorization: Bearer $SAY_A_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"drama3-fitq2-2.73bpw","text":"[chuckles] Auto-switches model if another checkpoint is loaded!","format":"wav","seed":42}' \
  --output out.wav
```

## Supported TTS Families & Backends

- **Standalone Native FITQ 2.0 (`native/fitq2/`):** Fish Audio Drama 3 on NVIDIA CUDA (`sm_61+`: GTX 10xx / 16xx / RTX 20xx–50xx) and AMD ROCm/HIP (RDNA2/3/4, Strix Halo UMA, CDNA2/3) with zero BLAS/PyTorch dependencies.
- **`audio.cpp` GGUF:** Fish Drama 3, Irodori-TTS, CosyVoice 3, Chatterbox, Qwen3-TTS, F5-TTS, IndexTTS 2, Kokoro, MOSS-TTS, ZipVoice across AMD Vulkan, NVIDIA, Apple Metal, and CPU-only.
- **Native Irodori-TTS (`irodori_native`):** 48 kHz single/multi-speaker voice cloning with 4-step MeanFlow (requires PyTorch + `requirements-fitq.txt`).
- **HTTP Bridges:** GPT-SoVITS (`api_v2`) and OpenAI / vLLM-Omni / SGLang-Omni (`/v1/audio/speech`).

## License & Attribution

- **Code:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ([LICENSE](LICENSE), [NOTICE](NOTICE)) — free for personal, academic, and non-commercial use; commercial use is prohibited without separate written permission. Bundled third-party MIT libraries (`yyjson`, `utf8proc`, `llama.cpp` tokenizer core) remain under their original MIT licenses ([THIRD_PARTY_LICENSES.txt](native/fitq2/THIRD_PARTY_LICENSES.txt)).
- **Quantization Format:** Checkpoints are quantized with [FITQ 2.0 (`Morrowmake/fitq`)](https://github.com/Morrowmake/fitq) trellis quantization.
- **Model Weights:** Distributed separately under their upstream licenses. [Fish Audio Drama 3 (`fishaudio/drama-3`)](https://huggingface.co/fishaudio/drama-3) weights are governed by the Fish Audio Community License v1.0 (*Built with Fish Audio*).
