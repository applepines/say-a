# Building & Running Say-A FITQ 2.0 Native Standalone Engine

Zero Python, zero PyTorch, zero Triton, zero cuBLAS, zero cuDNN, zero rocBLAS, zero MIOpen, zero FFmpeg, zero OpenMP DLL.
Produces a clean, single-source C++20 binary (`say-a.exe` on Windows, `say-a` on Linux) targeting both **NVIDIA CUDA (`sm_61+` on CUDA 12.x builds, `sm_75+` on CUDA 13+)** and **AMD ROCm/HIP (`RDNA2/3/4`, `CDNA2/3`, and Unified Memory APUs)**.

- **License:** CC BY-NC-SA 4.0 (non-commercial; see repository root `LICENSE` and `THIRD_PARTY_LICENSES.txt`)
- **Layered CMake Targets (Embeddable Runtime):**
  - `say_a_gpu_runtime` (CUDA/HIP device + FITQ 2.0 kernels) → `say_a_codec` (Modded-DAC + WAV + Safetensors) → `say_a_engine` (Tokenizer, Prompt, Planner, Loader, Engine) → `fitq2_core` (embeddable TTS runtime umbrella, zero HTTP/socket/`ws2_32` deps)
  - `say_a_server` (HTTP/1.1 Studio, FIFO request queue, `/v1/tts`, `/v1/tts/batch`, reference trimming, model auto-switching) + `say-a` CLI executable
- **Supported Checkpoints:** Self-contained Drama 3 FITQ 2.0 checkpoints (`drama3-fitq2-4.00bpw`, `drama3-fitq2-2.73bpw`, with bundled `drama3_codec.safetensors`)
- **Supported NVIDIA GPUs (`-DSAY_A_BACKEND=CUDA`):** Pascal `sm_61` (GTX 1060/1070/1080/1080 Ti, FP16 on CUDA 12.x builds), Turing `sm_75` (FP16), through Ampere/Ada/Hopper/Blackwell `sm_80..sm_120` (BF16), from **6 GiB VRAM** up to **24+ GiB VRAM**
- **Supported AMD GPUs (`-DSAY_A_BACKEND=HIP`):** RDNA2 (`gfx103x`, FP16), RDNA3 / Strix Halo UMA (`gfx1100`..`gfx1151`, BF16), RDNA4 (`gfx1200`..`gfx1201`, BF16), and CDNA2/3 (`gfx90a`/`gfx942`, BF16)

---

## Build from Source

### Windows 10/11 (x64 — NVIDIA CUDA)
Prerequisites: Visual Studio 2022 Build Tools (MSVC v143), NVIDIA CUDA Toolkit 12.8+, CMake 3.27+, Ninja.

```powershell
cd native\fitq2

# Fast local build for your installed NVIDIA GPU
cmake --preset native
cmake --build --preset native --parallel

# Universal multi-architecture release build (auto-selected by cmake/CudaArchitectures.cmake: sm_61..sm_120 on CUDA 12.8+)
cmake --preset release
cmake --build --preset release --parallel

# Build & run verification suite
cmake --preset verify
cmake --build --preset verify --parallel
ctest --preset verify
```

Verify zero external runtime DLLs:
```powershell
dumpbin /dependents build-release\say-a.exe
# Expected: dxgi.dll, KERNEL32.dll, USER32.dll, WS2_32.dll ONLY
```

### Linux (x86_64 — NVIDIA CUDA)
Prerequisites: GCC 11+ / Clang 15+, NVIDIA CUDA Toolkit 12.0+ (12.8+ for native `sm_100`/`sm_120` SASS), CMake 3.27+, Ninja.

```bash
cd native/fitq2
cmake -S . -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-linux --parallel
```

### Linux / WSL2 (x86_64 — AMD ROCm/HIP)
Prerequisites: AMD ROCm 6.4+ or 7.2+ (`hipcc` / `hip-dev` only — **no rocBLAS, no MIOpen, no hipBLAS**), CMake 3.28+, Ninja. *(On ROCm 7.2.4+, pass ROCm Clang for C/C++ host units as well.)*

```bash
cd native/fitq2

# Fast local build for a single AMD GPU (e.g. RX 9060 XT / 9070 = gfx1200/gfx1201, RX 7900 = gfx1100, Strix Halo = gfx1151)
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSAY_A_BACKEND=HIP \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES="gfx1200"
cmake --build build-hip --parallel

# Or multi-arch preset covering RDNA2/3/4 & CDNA2/3
cmake --preset hip-release
cmake --build --preset hip-release --parallel

# Verify zero BLAS / ML runtime dependencies (only libamdhip64 + libc/libstdc++)
ldd build-hip/say-a
```

---

## One-Click Launchers (Bundled in Release Packages)

Prebuilt release packages include one-click launchers alongside the binary (`run_windows.bat` on Windows, `run_linux.sh` on Linux). They automatically find the binary and local checkpoint (or offer to download via `hf download`), start Say-A on `http://127.0.0.1:8877/`, and auto-generate `SAY_A_API_KEY` if `--cloudflare-tunnel` is passed:

```bash
# Linux (defaults to 2.73bpw; pass 4.00bpw or extra serve flags as needed)
./run_linux.sh
./run_linux.sh 4.00bpw --vram-cap 14336

# Windows (double-click run_windows.bat, or run from PowerShell/cmd)
.\run_windows.bat
.\run_windows.bat 4.00bpw
```

---

## CLI Usage & Server Security Policy

```bash
# Inspect detected CUDA or HIP GPUs, VRAM/UMA budgets, and host RAM
./say-a devices

# Run built-in GPU kernel fatbin self-test
./say-a selftest --device 0

# Validate a FITQ 2.0 checkpoint & safetensors headers
./say-a inspect ./models/drama3-fitq2-2.73bpw --headers

# Launch Standalone Web Studio & REST/Streaming API (port 8877, loopback-only by default)
# Sibling checkpoints in the parent directory (or --models-dir <dir>) are auto-discovered
# for live Web Studio dropdown switching, GET /v1/models, POST /api/model/switch, and automatic
# per-request switching via "model" in POST /v1/tts and POST /v1/audio/speech.
./say-a serve -m ./models/drama3-fitq2-2.73bpw --models-dir ./models --port 8877

# Public Cloudflare Quick Tunnel or non-loopback LAN binding REQUIRES SAY_A_API_KEY / --api-key
export SAY_A_API_KEY="your-secret-token"
./say-a serve -m ./models/drama3-fitq2-2.73bpw --port 8877 --cloudflare-tunnel

# End-to-end voice-cloned TTS synthesis (zero Python, auto-discovers bundled drama3_codec.safetensors)
./say-a synth \
  -m ./models/drama3-fitq2-2.73bpw \
  --ref ref_voice.wav \
  --ref-text "Reference transcript text." \
  --text "Hello! This speech was synthesized by the standalone C++20 FITQ 2.0 engine." \
  -o output.wav \
  --seed 42

# Force low-VRAM testing (e.g. simulate 6 GiB VRAM) or FP16 mode
./say-a synth -m ./models/drama3-fitq2-2.73bpw --text "..." -o out.wav --vram-cap 6144
./say-a synth -m ./models/drama3-fitq2-2.73bpw --text "..." -o out.wav --dtype fp16 --dac-device cpu
```

> **Server Security Defaults (`say-a serve`):**
> - Defaults to loopback (`127.0.0.1:8877`) with `--cloudflare-tunnel` **OFF**.
> - Refuses to start `--cloudflare-tunnel` or non-loopback `--host` (e.g., `0.0.0.0`) unless `SAY_A_API_KEY` / `--api-key` is configured (explicit LAN opt-out: `--allow-unauthenticated-lan`; public tunnels always require a key).
> - Enforces strict HTTP/1.1 framing (rejects `Transfer-Encoding` + `Content-Length` smuggling and conflicting duplicate headers), fail-closed IP allowlisting (`--allow-ip`, `--trust-proxy`), same-origin CSRF checks + `Content-Type: application/json` on `POST`, constant-time key comparison, socket timeouts, connection cap (`32`), in-memory WAV parsing & TOCTOU-safe confined file reads, and clean `cloudflared` shutdown (`PR_SET_PDEATHSIG` + `SIGINT`/`SIGTERM`).

---

## Optional Hardware Test Environment Variables

Running `ctest --preset verify` without environment variables runs all self-contained host & synthetic GPU kernel tests and cleanly skips checkpoint-backed parity tests. To enable full hardware parity against local checkpoints and golden tensors:

```bash
export SAY_A_TEST_MODEL="<path-to-fitq2-checkpoint>"
export SAY_A_TEST_CODEC="<path-to-drama3_codec.safetensors>"
export SAY_A_TEST_GOLDEN_DIR="<path-to-golden-fixtures-dir>"
export SAY_A_TEST_KL_REF="<path-to-drama3_fp8_teacher_kl_ref.safetensors>"
ctest --test-dir build-verify --output-on-failure
```

---

## Verified Real-Hardware Benchmarks

All rows below are measured directly on real hardware with the zero-dependency standalone binary (`say-a`, zero Python/PyTorch/cuBLAS/cuDNN/rocBLAS/MIOpen/OpenMP). Host RAM reports true private process memory (`RssAnon`); completed checkpoint shards are unmapped immediately during sequential loading. AMD WSL2 VRAM reflects `say-a` HIP allocator telemetry (`est_vram`, as WSL2 `rocm-smi`/`amd-smi` does not expose VRAM counters). Constrained-VRAM Pascal cap runs (`GTX 1070 8G` vs `--vram-cap 6144`) preserve exact parity (`max_abs=0.000000`, `0.000%` clipping); note that auxiliary timings below (DAC throughput, LRU hit rates, AMD prefill, and codec parity) are recorded from direct `say-a` benchmark runs in addition to the core JSON tables in `benchmarks/results/`.

### 1. NVIDIA CUDA (Pascal `sm_61` through Blackwell `sm_120`, Static CUDA Runtime)

| GPU (Linux CUDA) | Checkpoint | Placement Mode | Peak VRAM | Host RAM (`RssAnon`) | Decode (`ms/step` · `RTx`) | DAC FP16 |
|---|---|---|---:|---:|---:|---:|
| **RTX 3090 Ti 24G** (`sm_86`) | **4.00bpw** (BF16) | 40/40 resident | `17.69 GiB` | `1.25 GiB` | **8.55 ms (5.43× RTx)** | `64.6×` |
| **RTX 4060 Ti 16G** (`sm_89`) | **4.00bpw** (BF16) | 30/40 + LRU 83 (`93.1%` hit) | `14.54 GiB` | `5.61 GiB` | **18.89 ms (2.46× RTx)** | `43.3×` |
| **RTX 5060 8G** (`sm_120`) | **4.00bpw** (BF16) | 0/40 + LRU 58 (`68.7%` hit) | `7.11 GiB` | `15.34 GiB` | **27.55 ms (1.69× RTx)** | `41.8×` |
| **GTX 1070 8G** (`sm_61`) | **4.00bpw** (FP16) | 0/40 + LRU 61 (`68.8%` hit) | `6.94 GiB` | `15.32 GiB` | **48.05 ms (0.97× RTx)** | `9.5×` |
| **RTX 3090 Ti 24G** (`sm_86`) | **2.73bpw** (BF16) | 40/40 resident | `12.83 GiB` | `0.86 GiB` | **8.33 ms (5.57× RTx)** | `63.2×` |
| **RTX 4060 Ti 16G** (`sm_89`) | **2.73bpw** (BF16) | 40/40 resident | `12.83 GiB` | `0.92 GiB` | **14.73 ms (3.15× RTx)** | `44.2×` |
| **RTX 3060 12G** (`sm_86`) | **2.73bpw** (BF16) | 28/40 + LRU 81 (`93.0%` hit) | `10.90 GiB` | `3.92 GiB` | **15.82 ms (2.93× RTx)** | `29.8×` |
| **RTX 5060 8G** (`sm_120`) | **2.73bpw** (BF16) | 2/40 + LRU 80 (`90.6%` hit) | `7.09 GiB` | `9.91 GiB` | **18.64 ms (2.49× RTx)** | `43.1×` |
| **RTX 2080 SUPER 8G** (`sm_75`) | **2.73bpw** (FP16) | 2/40 + LRU 81 (`78.2%` hit) | `6.85 GiB` | `9.83 GiB` | **26.28 ms (1.77× RTx)** | `36.1×` |
| **GTX 1070 8G** (`sm_61`) | **2.73bpw** (FP16) | 3/40 + LRU 80 (`80.0%` hit) | `6.91 GiB` | `9.61 GiB` | **34.76 ms (1.34× RTx)** | `9.6×` |
| **GTX 1070 8G** (`--vram-cap 6144`) | **2.73bpw** (FP16) | 0/40 + LRU 65 (`71.9%` hit) | `5.96 GiB` | `10.17 GiB` | **39.01 ms (1.19× RTx)** | `9.5×` |

### 2. AMD ROCm/HIP (ROCm 7.2.4, Zero rocBLAS / Zero MIOpen)

Measured on real **AMD Radeon RX 9060 XT 16GB (`gfx1200`, RDNA4, Wave32, WSL2)** with hardware `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`), wave-local LDS barriers, and Single/Split HIP Graphs (Run 1 ≡ Run 2 bit-identical `SHA-256` WAV output):

| GPU (AMD HIP) | Checkpoint & Mode | VRAM (`est_vram`) | Host RAM (`RssAnon`) | Prefill | Warm Decode (`ms/step` · `RTx`) | DAC FP16 |
|---|---|---:|---:|---:|---:|---:|
| **RX 9060 XT 16G** (`gfx1200`) | **2.73bpw** (40/40 resident, BF16) | `12.68 GiB` | `1.06 GiB` | `224.5 ms` | **21.29 ms (2.18× RTx)** | `17.7×` |
| **RX 9060 XT 16G** (`gfx1200`) | **4.00bpw** (31/40 + LRU 90, `93.7%` hit) | `14.77 GiB` | `5.25 GiB` | `561.5 ms` | **24.62 ms (1.89× RTx)** | `17.6×` |

### 3. Built-in Pure-GPU / CPU Modded-DAC Codec Parity (4.04 s audio)
- **NVIDIA RTX 3090 (CUDA):** FP32 Encode **`55.5× RTx`** (`cb0=100.00%`), FP32 Decode **`29.6× RTx`** (`cos=0.9999997`), FP16+FP32-Snake Decode **`49.8× RTx`** (`cos=0.999998`)
- **AMD RX 9060 XT (HIP `gfx1200`):** FP32 Encode **`26.7× RTx`** (`cb0=100.00%`), FP32 Decode **`15.6× RTx`** (`cos=0.9999997`), FP16+FP32-Snake Decode **`17.6× RTx`** (`cos=0.999997`)
- **AMD RX 7900 XT (HIP `gfx1100`):** FP32 Encode **`29.9× RTx`**, FP32 Decode **`24.4× RTx`** (`cos=0.9999997`), FP16+FP32-Snake Decode **`25.9× RTx`** (`cos=0.999997`)
- **CPU Multi-Threaded FP32 (`std::thread`, zero OpenMP DLL):** **`cos=0.9999997`** (`0.50× RTx`)
