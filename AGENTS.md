# AGENTS.md — AI Coding Agent & Automation Guide (`Say-A` / `say-a`)

**Say-A** (`say_a`) is a portable, hardened, **CC BY-NC-SA 4.0** (non-commercial) Standalone Native CUDA / AMD ROCm HIP & Universal TTS Inference Studio + Fish Audio–compatible REST API supporting multiple TTS families (**Fish Drama 3**, **Irodori-TTS**, **GPT-SoVITS**, **CosyVoice 3**, **Chatterbox**, **Qwen3-TTS**, **F5-TTS**, **IndexTTS 2**, **Kokoro**) across **NVIDIA CUDA / AMD ROCm HIP / Vulkan / Metal / CPU-Only**.

---

## 1. Repository Architecture (Strict Modularity, Zero Orphan/Duplicate Code)

```text
say_a/
├── __init__.py        # App metadata (`__app_name__ = "Say-A"`, `__version__`, `__license__`)
├── __main__.py        # `python -m say_a` CLI entrypoint
├── hardware.py        # Universal GPU/iGPU/CPU detector (`audiocpp_cli --list-devices --json`, Win32 RAM) + memory planner
├── audio.py           # Pure-stdlib + NumPy PCM16 WAV I/O & chunked streaming RIFF header (ZERO PyTorch dep)
├── app.py             # Hardened FastAPI (`/v1/tts`, `/v1/audio/speech`, `/health`) + Gradio UI + ref sample presets
└── backends/
    ├── __init__.py    # Permissive backend registry (`audiocpp`, `gptsovits_http`, `http_omni`, `dry_run`)
    ├── base.py        # `BaseTTSBackend`, `SpeakerRef`, `SynthesisRequest`, `SynthesisResult`
    ├── audiocpp.py    # Multi-family `audio.cpp` (Apache-2.0) adapter (`fish_drama3`, `irodori_tts`, `cosyvoice3`, etc.)
    ├── gptsovits_http.py  # MIT-compatible GPT-SoVITS (`api_v2` `/tts`) HTTP bridge (admin-only URL)
    ├── http_omni.py   # OpenAI/vLLM-Omni/SGLang-Omni HTTP streaming bridge
    └── dry_run.py     # Zero-GPU deterministic test backend
launch.py              # Script entrypoint
tests/test_say_a.py    # Automated unit, multi-family CLI contract, GPT-SoVITS contract, security, portability & AST orphan checks
```

**Portability rule:** Never hardcode local machine paths. Use CLI flags (`--audiocpp-bin`, `--model-dir`, `--allowed-ref-dir`) or env vars (`SAY_A_AUDIOCPP_BIN`, `SAY_A_API_KEY`, `SAY_A_CUDA_LIB_DIR`).

---

## 2. Verified `audio.cpp` CLI Contracts — Do Not Break

1. **Multi-family safety:** Only emit `fish_drama3.*` and `moe_*` session options when `family == "fish_drama3"`. Passing Drama-3-only session options to `irodori_tts` / `kokoro_tts` / `qwen3_tts` will be rejected by upstream.
2. **Exact `fish_drama3` session option names (verified against upstream `moe_options.cpp` & `generator.cpp`):**
   - `--session-option fish_drama3.codec_backend=same` (NEVER `cuda` or `vulkan`).
   - `--session-option fish_drama3.codec_encoder_f32_accumulation=true` on Vulkan and pre-Ampere GPUs (`fp32_safe_mode=True`).
   - **Shared MoE options (NO `fish_drama3.` prefix on `moe_*` keys!):**
     - `--session-option moe_disk_experts=true`
     - `--session-option moe_expert_cache_size=32` (or `16`)
     - `--session-option moe_pin_experts=false`
     - `--session-option moe_cpu_expert_layers=<N>` (GPU offload only; omit on `--backend cpu`).
3. **Sampling defaults (critical for `Q2_K` / `Q2_K-Mix`):** Keep `temperature=0.9`, `top_p=0.9`, **`top_k=4097`**. Avoid `top_k=30` (causes silence stalls / premature EOS on low-bit quantizations).
4. **First-class CPU-Only:** `detect_gpus()` MUST always expose `CPU Only` even when GPUs exist. On `--backend cpu`, pass `--threads <physical_cores>` (`4..16`) and use a `900s` subprocess timeout.
5. **Reference audio (`--voice-ref`):** Requires PCM WAV (44.1 kHz mono PCM16 recommended); `audiocpp.py` auto-converts non-WAV via `ffmpeg`.
6. **Streaming vs Offline:** Never pass `--metrics` with `--mode streaming`.
7. **Windows UTF-8:** Always invoke `subprocess.run(..., encoding="utf-8", errors="replace")` to prevent CP949 `UnicodeDecodeError`.

---

## 3. Security Invariants — Never Regress

- Loopback default (`127.0.0.1`); refuse non-loopback bind without `--api-key` (`SAY_A_API_KEY`) unless `--allow-unauthenticated-lan`.
- Never expose binary paths, arbitrary model paths, or upstream URLs (`--upstream-url`, `--gptsovits-url`) as untrusted web inputs.
- Strictly enforce `--model-dir` (`.gguf` only) and `--allowed-ref-dir` via `Path.resolve().is_relative_to(...)`.
- Enforce `audio_base64 <= 15 MiB` decoded + audio magic bytes (`RIFF`/`OggS`/`fLaC`/`ID3`/MP3), Pydantic text/token bounds, concurrency semaphore (`HTTP 429`), security headers, and sanitized client errors.

---

## 4. License & Attribution Boundary

- **Say-A Software (`native/fitq2/`, `say_a/`, scripts):** **CC BY-NC-SA 4.0** (`LICENSE`, `NOTICE`) — non-commercial.
  - Redistributors and modifiers MUST preserve `NOTICE` and share modifications under compatible terms.
  - **NEVER** add GPL-3.0 or BSL-1.1 code or dependencies to `say-a`.
- **Model Weights:** Governed separately by each model's license (e.g., Fish Drama 3 weights remain under **Fish Audio Community License v1.0** — *"Built with Fish Audio"*).

---

## 5. Verification Command

```bash
python tests/test_say_a.py
```
