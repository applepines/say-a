# Say-A

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)
[![Build Native Engine](https://github.com/applepines/say-a/actions/workflows/build_native.yml/badge.svg)](https://github.com/applepines/say-a/actions/workflows/build_native.yml)
[![GPU: CUDA 12.x | AMD ROCm HIP](https://img.shields.io/badge/GPU-CUDA_12.x_%7C_AMD_ROCm_HIP-76B900.svg)](native/fitq2/BUILD.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

[English](README.md) | **한국어**

**Say-A**는 Python · PyTorch · CUDA Toolkit 설치 없이 단일 C++20 CUDA / AMD HIP 실행파일 하나로 35B급 보이스 클로닝 MoE TTS([Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3), [FITQ 2.0](https://github.com/Morrowmake/fitq) 양자화)를 **6–8 GB 보급형 GPU(2016년형 GTX 1070 포함)부터 24 GB 워크스테이션(5.5× 실시간)까지** 구동하는 네이티브 TTS 엔진 · 서버 콘솔 · REST / OpenAI 호환 API 서버입니다. Windows · Linux · WSL2 · AMD Vulkan · Apple Metal · CPU-Only 환경에서 멀티 패밀리 GGUF 모델을 지원하는 Python 서버도 함께 제공합니다.

- **무의존 네이티브 엔진 (`native/fitq2`):** Python · PyTorch · Triton · CUDA Toolkit · cuBLAS · cuDNN · rocBLAS · MIOpen · FFmpeg · OpenMP 런타임 의존성 없이 단일 C++20 바이너리(`say-a` / `say-a.exe`)로 실행됩니다. NVIDIA CUDA(`sm_61+`: GTX 10xx–RTX 50xx, 드라이버 단독 실행)와 AMD ROCm/HIP(`RDNA2/3/4`, `CDNA2/3`, 통합 메모리 APU)를 지원합니다.
- **2종 [FITQ 2.0](https://github.com/Morrowmake/fitq) 라인업 (`2.73bpw` · `4.00bpw`, 순정 FITQ 2.0 + Exact BF16 Audio Tower):**
  - **`2.73bpw` (`13.68 GiB` LLM · `13.56–13.65 GiB` `est_vram`, 기본 추천):** `GGUF Q4_K`(`22.91 GiB`) 대비 **약 40% 작은 용량으로 `c0_KL`(`0.01456` vs `0.01722`) · `tw_KL`(`0.00611` vs `0.00696`) · Top-1(`91.70%` vs `90.33%`) · `h_gen_cos`(`0.99693` vs `0.99603`) · 청감 품질(`UTMOS 3.76` vs `3.56`) 전 지표를 상회**합니다. **16 GB GPU에서 40/40 전층 상주**(`ctx=4096` 자동 확장)하며, **12 GB · 8 GB · 6 GB VRAM 캡**까지 전 구간 검증되었습니다.
  - **`4.00bpw` (`18.55 GiB` LLM · `18.44–18.53 GiB` `est_vram`, 24 GB 플래그십):** **24 GB GPU에 오프로드 0(40/40 전층 상주, 여유 `5.5 GiB`, `ctx=4096` 자동 확장)**으로 올라가 **`~5×` 실시간**, 모든 충실도 지표에서 `GGUF Q4_K`를 상회(`c0_KL 0.00609`, `tw_KL 0.00262`, `Top-1 93.75%`), 크로스링궐 보이스 클로닝 **Official FP8 원본 동점(`SIM-o 0.8710`)**, `public_v1` 전 지표에서 FP8 대비 유의한 저하 없음(`UTMOS 3.79` · `DNSMOS 3.39`)을 기록합니다. 16 GB와 8 GB GPU에서도 자동 오프로드로 구동됩니다.
- **내장 서버 콘솔 & REST / OpenAI API:** 경량 한/영 · 화이트/다크 서버 콘솔(실시간 모델 핫스왑 · 멀티 GPU 전환 · 실시간 VRAM 및 시스템 RAM 모니터링 · 간단 추론 테스트 · Cloudflare Quick Tunnel 제어 · 최대 16건 FIFO 대기열), `/docs`, `GET /v1/models`, `POST /v1/tts`, `POST /v1/tts/batch`, `POST /v1/audio/speech`, `SAY_A_API_KEY` + IP 화이트리스트(`--allow-ip`)를 단일 바이너리에 내장합니다.

## 체크포인트 & 하드웨어 요구 사양

각 Hugging Face 저장소에 오디오 코덱(`drama3_codec.safetensors`, `1.46 GiB`)이 함께 포함되어 있어 저장소 하나만 받으면 바로 실행됩니다. *(네이티브 엔진은 `models/`에 넣은 다른 유효 FITQ 2.0 Drama 3 체크포인트도 동적으로 인식합니다.)*

| 체크포인트 | Hugging Face | 디스크 용량 (코덱 포함) | 풀 상주 VRAM | 1× 실시간 실측 최소 GPU | 권장 시스템 RAM | 추천 환경 |
|---|---|---:|---:|---:|---:|---|
| **`drama3-fitq2-2.73bpw`** *(기본 추천)* | [applepines/drama3-fitq2-2.73bpw](https://huggingface.co/applepines/drama3-fitq2-2.73bpw) | 15.14 GiB | 16 GB+ (`13.56–13.65 GiB` `est_vram`) | **GTX 1070 8G** · **6 GB 캡** (`5.51 GiB` 검증) | 16 GB (6–24 GB GPU) | 6–16 GB GPU & Colab T4 범용 추천 · GGUF Q4_K 전 지표 상회 |
| **`drama3-fitq2-4.00bpw`** *(플래그십)* | [applepines/drama3-fitq2-4.00bpw](https://huggingface.co/applepines/drama3-fitq2-4.00bpw) | 20.01 GiB | 24 GB+ (`18.44–18.53 GiB` `est_vram`, 오프로드 0) | **RTX 5060 8G** · **16 GB** | 16 GB (16–24 GB GPU) · 24–32 GB (8 GB 오프로드) | 24 GB 최상위 품질 (`c0_KL 0.00609`, `tw_KL 0.00262`, 크로스링궐 FP8 동점) |

## 음성 샘플 비교 (Official FP8 원본 vs INT8 vs 4.00bpw vs 2.73bpw)

동일 시드(`42`)와 샘플링 설정(`temperature=0.8`, `top_k=30`, `top_p=0.8`)으로 무참조 생성한 한국어 · 일본어 · 영어 대사 샘플입니다. 24개 클립 모두 클리핑 `0.000%`, 정상 EOS 및 ASR 검증을 통과했으며, 공정한 청음 비교를 위해 순수 선형 게인(`-18 dBFS` 활성 RMS)으로 볼륨만 통일했습니다.

링크를 클릭하면 GitHub 오디오 플레이어에서 바로 재생됩니다:

| 언어 | 대사 | Official FP8 원본 | INT8 | 4.00bpw | 2.73bpw |
|---|---|---:|---:|---:|---:|
| 한국어 · 단문 | 잠깐만, 그냥 그렇게 가면 어떡해. 아까 하려던 말, 아직 끝까지 안 들었잖아. | [듣기 (7.7초)](demos/ko_short_fp8.mp3) | [듣기 (7.6초)](demos/ko_short_int8.mp3) | [듣기 (7.3초)](demos/ko_short_4.00bpw.mp3) | [듣기 (6.6초)](demos/ko_short_2.73bpw.mp3) |
| 한국어 · 장문 | 비 오는 날엔 꼭 이 골목 끝 포장마차가 생각나더라. 예전에 우리 둘이 우산도 없이 뛰어 들어와서, 젖은 옷 털면서 한참을 웃었잖아. 그때는 뭐가 그렇게 대단한 일인지 몰랐는데, 시간이 지나고 나니까 그런 평범한 밤이 제일 오래 남는 것 같아. 오늘은 그냥 아무 생각 말고 천천히 걷자. | [듣기 (24.9초)](demos/ko_long_fp8.mp3) | [듣기 (23.1초)](demos/ko_long_int8.mp3) | [듣기 (22.9초)](demos/ko_long_4.00bpw.mp3) | [듣기 (23.8초)](demos/ko_long_2.73bpw.mp3) |
| 일본어 · 단문 | ねえ、そんな顔しないでよ。まだ終わったわけじゃないんだから、もう少しだけ信じてみよう。 | [듣기 (9.3초)](demos/ja_short_fp8.mp3) | [듣기 (9.1초)](demos/ja_short_int8.mp3) | [듣기 (9.2초)](demos/ja_short_4.00bpw.mp3) | [듣기 (9.5초)](demos/ja_short_2.73bpw.mp3) |
| 일본어 · 장문 | 終電が過ぎてから、駅前の通りって急に静かになるよね。さっきまであんなに急いでたのに、いざ歩き出すと、なんだかこのまま遠回りしたくなってきた。明日のことは明日考えればいいよ。ほら、自販機で温かいコーヒーでも買って、ゆっくり話しながら帰ろう。 | [듣기 (21.3초)](demos/ja_long_fp8.mp3) | [듣기 (22.2초)](demos/ja_long_int8.mp3) | [듣기 (21.8초)](demos/ja_long_4.00bpw.mp3) | [듣기 (24.8초)](demos/ja_long_2.73bpw.mp3) |
| 영어 · 단문 | Hold on, don't walk away just yet. You know I wouldn't have come all this way if it didn't matter. | [듣기 (7.4초)](demos/en_short_fp8.mp3) | [듣기 (6.7초)](demos/en_short_int8.mp3) | [듣기 (7.5초)](demos/en_short_4.00bpw.mp3) | [듣기 (6.6초)](demos/en_short_2.73bpw.mp3) |
| 영어 · 장문 | I still remember the night we missed the last train out of the city. Neither of us had a plan, our phones were almost dead, and it started pouring ten minutes after we left the station. Looking back, we were freezing and exhausted, yet somehow that was the first time in years I actually felt free. | [듣기 (23.2초)](demos/en_long_fp8.mp3) | [듣기 (23.8초)](demos/en_long_int8.mp3) | [듣기 (23.6초)](demos/en_long_4.00bpw.mp3) | [듣기 (24.4초)](demos/en_long_2.73bpw.mp3) |

## 빠른 시작

### 방법 A — 독립 네이티브 엔진 (`say-a`, Zero Python)

[GitHub Releases](https://github.com/applepines/say-a/releases)에서 사전 빌드 패키지(`say-a-windows-x64.zip` · `say-a-linux-x64.tar.gz`, 원클릭 실행기 `run_windows.bat` · `run_linux.sh` 포함)를 받거나 직접 빌드할 수 있습니다([native/fitq2/BUILD.md](native/fitq2/BUILD.md)).

**모델 저장 경로 (사전 빌드 패키지 기준):**

```text
say-a-windows-x64/  (리눅스는 say-a-linux-x64/)
├── say-a.exe  /  run_windows.bat    (리눅스: say-a  /  run_linux.sh)
└── models/
    ├── drama3-fitq2-2.73bpw/        # 기본 추천 (6~16 GB+ GPU & Colab T4 · drama3_codec.safetensors 내장)
    └── drama3-fitq2-4.00bpw/        # 플래그십 (16~24 GB+ GPU · 함께 두면 웹에서 실시간 전환 가능)
```

*(두 번째 모델을 받을 때는 `--exclude drama3_codec.safetensors`로 1.46 GiB 코덱 중복 다운로드를 생략할 수 있으며, `say-a`가 `models/` 또는 옆 모델 폴더의 코덱을 자동 공유합니다. 다른 경로를 쓰려면 환경변수 `SAY_A_MODEL_DIR`을 지정하세요.)*

**원클릭 실행 (사전 빌드 패키지 또는 저장소):**

```bash
# Linux (바이너리·모델 자동 탐색, 없으면 2.73bpw 다운로드 후 :8877 서버 콘솔 시작)
./run_linux.sh               # 릴리즈 압축 해제 폴더 기준 (저장소에서는 ./scripts/run_native_linux.sh)
./run_linux.sh 4.00bpw

# Windows: run_windows.bat 더블클릭 (저장소에서는 .\scripts\run_native_windows.bat)
.\run_windows.bat
```

**소스 빌드 및 CLI 실행:**

```bash
# 1a) Linux x86_64 — NVIDIA CUDA (CUDA Toolkit 12.0+/12.8+, CMake 3.27+, Ninja; sm_61..sm_120 자동 구성)
cmake -S native/fitq2 -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-linux --parallel

# 1b) Linux / WSL2 — AMD ROCm/HIP (ROCm 6.4+/7.2+, CMake 3.28+, rocBLAS/MIOpen 불필요)
cmake -S native/fitq2 -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSAY_A_BACKEND=HIP \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES="gfx1200"   # 예: gfx1030;gfx1100;gfx1151;gfx1200;gfx90a;gfx942
cmake --build build-hip --parallel

# 2) 모델 + 내장 코덱 다운로드
hf download applepines/drama3-fitq2-2.73bpw --local-dir ./models/drama3-fitq2-2.73bpw

# 3) 독립 네이티브 서버 콘솔 & REST API 실행 (포트 8877, Python 불필요)
./build-linux/say-a serve -m ./models/drama3-fitq2-2.73bpw --port 8877

# 선택: Cloudflare 임시 터널 (기본 꺼짐, SAY_A_API_KEY 필수)
export SAY_A_API_KEY="your-secret-token"
./build-linux/say-a serve -m ./models/drama3-fitq2-2.73bpw --port 8877 --cloudflare-tunnel

# 단발 CLI 보이스 클로닝
./build-linux/say-a synth \
  -m ./models/drama3-fitq2-2.73bpw \
  --ref ./samples/ref.wav \
  --ref-text "참조 음성의 대본 텍스트" \
  --text "안녕하세요! Say-A 독립 네이티브 엔진 테스트입니다." \
  -o output.wav --seed 42

# 수동 VRAM 상한 지정 (예: 6 GiB)
./build-linux/say-a synth -m ./models/drama3-fitq2-2.73bpw --text "..." -o out.wav --vram-cap 6144
```

서버 콘솔: `http://127.0.0.1:8877/` · API 문서: `http://127.0.0.1:8877/docs` · OpenAPI: `http://127.0.0.1:8877/openapi.json`

### 방법 B — Python 웹 스튜디오 & REST API 서버 (`say_a`)

경량 GGUF(`audio.cpp`)와 HTTP 브리지 모드는 `requirements.txt` 5개 패키지만으로 실행됩니다. 선택적 PyTorch 백엔드(`fitq_drama3`, `irodori_native`)는 PyTorch와 `requirements-fitq.txt`를 함께 설치합니다.

```bash
pip install -r requirements.txt

# 기본 실행 (127.0.0.1:8877 로컬 전용, VRAM 자동 최적화, 터널 꺼짐)
python -m say_a --model-dir ./models --allowed-ref-dir ./samples --memory-mode auto --autoload

# 수동 VRAM 상한 지정 (GiB)
python -m say_a --model-dir ./models --vram-budget 10 --autoload

# 선택: Cloudflare 임시 터널 (SAY_A_API_KEY 필수)
export SAY_A_API_KEY="your-secret-token"
python -m say_a --model-dir ./models --cloudflare-tunnel --autoload
```

- Windows 가이드 및 스크립트: [docs/WINDOWS.md](docs/WINDOWS.md) (`scripts/run_native_windows.bat`, `scripts/setup_windows.ps1`, `scripts/run_windows.ps1`)
- 무료 Google Colab T4 노트북 (`2.73bpw` 15 GiB VRAM 수용, GPU 인코더 병행 시 1~2층 자동 오프로드): [colab/Say_A_Colab_T4.ipynb](colab/Say_A_Colab_T4.ipynb)

## 벤치마크

아래 수치는 모두 실제 하드웨어에서 측정한 값입니다(AMD WSL2 VRAM은 `say-a` HIP 할당량 기준). `public_v1` 전체 표·파레토 차트는 [BENCHMARKS.md](BENCHMARKS.md), 네이티브 빌드·검증 상세는 [native/fitq2/BUILD.md](native/fitq2/BUILD.md)를 참고하세요.

### 1. Official FP8 원본 대비 결정론적 정밀도 (1,024프레임 티처 기준)

확률적 샘플링 노이즈를 배제하기 위해 [Official FP8 (`fishaudio/drama-3`)](https://huggingface.co/fishaudio/drama-3) 원본 로짓 대비 1,024프레임 결정론적 비교로 측정했습니다. **모델 용량(LLM)**은 공용 코덱(`drama3_codec.safetensors`, `1.46 GiB`)을 제외한 LLM 가중치 디스크 크기 기준입니다.

| 모델 | 모델 용량 (LLM) | c0_KL (↓) | tw_KL (↓) | Top-1 / Top-5 (↑) | Hidden Cosine (↑) |
|---|---:|---:|---:|---:|---:|
| [Official FP8](https://huggingface.co/fishaudio/drama-3) *(원본 기준)* | 36.88 GiB | 0.00000 | 0.00000 | 100.0% / 100.0% | 1.00000 |
| [INT8 (ComfyUI-Drama3)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | 36.04 GiB | 0.00432 | 0.00169 | 95.12% / 100.00% | 0.99956 |
| **Say-A FITQ 2.0 4.00bpw** | **18.55 GiB** | **0.00609** | **0.00262** | **93.75% / 100.00%** | **0.99916** |
| **Say-A FITQ 2.0 2.73bpw** | **13.68 GiB** | **0.01456** | **0.00611** | **91.70% / 100.00%** | **0.99693** |
| GGUF Q4_K (audio.cpp) | 22.91 GiB | 0.01722 | 0.00696 | 90.33% / 100.00% | 0.99603 |

- 36개 다국어 `public_v1` 평가 세트([BENCHMARKS.md](BENCHMARKS.md), [quality_drama3_public_v1.json](benchmarks/results/quality_drama3_public_v1.json), 총 144 WAV, **클리핑 0.000%**)에서 `4.00bpw` · `2.73bpw` 모두 Official FP8 대비 어떤 지표에서도 통계적으로 유의한 저하가 관측되지 않았습니다:
  - **`4.00bpw`:** ERR `8.35%` vs `9.11%` (`p=0.230`), **교차 언어 SIM-o `0.8710` (FP8 원본 동점)**, 전체 SIM-o `0.9016` vs `0.9034` (`p=0.734`), UTMOS `3.79` vs `3.70` (명목 `p=0.029`, 다중비교 미보정), DNSMOS `3.39` vs `3.35` (`p=0.135`).
  - **`2.73bpw`:** ERR `8.44%` (`p=0.247`), 동일 언어 SIM-o `0.9673`, 전체 SIM-o `0.8929` (`p=0.163`), UTMOS `3.76` (`p=0.095`), DNSMOS `3.36` (`p=0.519`).
  - 별도 24클립 한·일·영 저음량·속삭임 스트레스 검증(`4.00bpw` vs `2.73bpw`)에서도 금속성 잡음 0건 및 정상적인 속삭임→큰소리 전환(`+11.2~+19.5 dB`)을 확인했습니다.
- RTX 3090 Ti 스트리밍 TTFA (`POST /api/stream`, 8프레임 첫 청크, GPU DAC `enc+dec`): 무참조 **`151.1 ms`** (`4.00bpw`) / **`149.3 ms`** (`2.73bpw`), 10초 캐시 참조 **`430.1 ms`** / **`419.4 ms`**.

### 2. 실기 속도 & 메모리 비교 (NVIDIA 5세대 + AMD RDNA4)

호스트 RAM은 OS가 즉시 회수하는 읽기 전용 파일 캐시를 제외한 **실제 프로세스 전용 메모리(`RssAnon`)** 기준입니다(순차 로딩 중 완료된 샤드는 즉시 `munmap`/`UnmapViewOfFile` 해제). `INT8 (ComfyUI-Drama3)` 행은 업스트림 [`PedroMarinhoDev/ComfyUI-Drama3`](https://github.com/PedroMarinhoDev/ComfyUI-Drama3)(`cb44d7c`) 공식 RTX 3090 실측 사양을 인용합니다(업스트림 기준 RTX 4090 INT8 `17.1 ms/step` / `2.7×`, RTX 3090 W4A8 `17.3 ms/step` / `2.7×`, `~32 GB` RAM). 파스칼 저VRAM 오프로드(`GTX 1070 8G` vs `--vram-cap 6144`) 구간은 정확도 동등성(`max_abs=0.000000`, 클리핑 `0.000%`)을 확인했으며, AMD WSL2 VRAM은 `say-a` HIP 할당량(`est_vram`) 기준입니다. *(아래 멀티 GPU 표와 36클립 `public_v1` 품질표는 초기 W8 타워 빌드 `12.79 / 17.66 GiB` 실측 기준이며, 최신 순정 BF16 Audio Tower 체크포인트는 VRAM `+0.88 GiB` 대신 `tw_KL`을 `-25.1% / -42.8%` 단축하면서 16 GB/24 GB 40/40 풀 상주 및 6 GB/8 GB 오프로드 캡을 모두 유지합니다.)*

| 모델 / 엔진 | GPU & 실행 백엔드 | 배치 모드 | 피크 VRAM | 호스트 RAM (`RssAnon`) | 디코드 속도 |
|---|---|---|---:|---:|---:|
| [Official FP8](https://huggingface.co/fishaudio/drama-3) | 80 GB GPU (24 GB OOM) | 풀 VRAM | 42.23 GiB | — | 3.54× (중간값) |
| [INT8 (ComfyUI-Drama3)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | RTX 3090 24G (업스트림 `cb44d7c`) | RAM 오프로드 (16 GB 캐시) | 20.30 GiB *(21.8 GB)* | ~48 GB 권장 *(~30.1 GiB 핀드)* | 23.20 ms/step (2.00×, 업스트림) |
| GGUF Q4_K (audio.cpp) | RTX 3090 24G (Vulkan) | 6층 CPU 오프로드 | 23.12 GiB | 4.56 GiB | 1.81× |
| **Say-A 4.00bpw** | RTX 3090 Ti 24G (CUDA BF16) | 40/40 상주 | 17.69 GiB | 1.25 GiB | **8.55 ms/step (5.43×)** |
| **Say-A 4.00bpw** | RTX 4060 Ti 16G (CUDA BF16) | 30/40 + LRU 83 | 14.54 GiB | 5.61 GiB | **18.89 ms/step (2.46×)** |
| **Say-A 4.00bpw** | AMD RX 9060 XT 16G (HIP WSL2) | 31/40 + LRU 90 | 14.77 GiB | 5.25 GiB | **24.62 ms/step (1.89×)** |
| **Say-A 4.00bpw** | RTX 5060 8G (CUDA BF16 `sm_120`) | 0/40 + LRU 58 | 7.11 GiB | 15.34 GiB | **27.55 ms/step (1.69×)** |
| **Say-A 4.00bpw** | GTX 1070 8G (CUDA FP16 `sm_61`) | 0/40 + LRU 61 | 6.94 GiB | 15.32 GiB | 48.05 ms/step (0.97×) |
| **Say-A 2.73bpw** | RTX 3090 Ti 24G (CUDA BF16) | 40/40 상주 | 12.83 GiB | 0.86 GiB | **8.33 ms/step (5.57×)** |
| **Say-A 2.73bpw** | RTX 4060 Ti 16G (CUDA BF16) | 40/40 상주 | 12.83 GiB | 0.92 GiB | **14.73 ms/step (3.15×)** |
| **Say-A 2.73bpw** | AMD RX 9060 XT 16G (HIP WSL2) | 40/40 상주 | 12.68 GiB | 1.06 GiB | **21.29 ms/step (2.18×)** |
| **Say-A 2.73bpw** | RTX 3060 12G (CUDA BF16) | 28/40 + LRU 81 | 10.90 GiB | 3.92 GiB | **15.82 ms/step (2.93×)** |
| **Say-A 2.73bpw** | RTX 5060 8G (CUDA BF16 `sm_120`) | 2/40 + LRU 80 | 7.09 GiB | 9.91 GiB | **18.64 ms/step (2.49×)** |
| **Say-A 2.73bpw** | RTX 2080 SUPER 8G (CUDA FP16 `sm_75`) | 2/40 + LRU 81 | 6.85 GiB | 9.83 GiB | **26.28 ms/step (1.77×)** |
| **Say-A 2.73bpw** | GTX 1070 8G (CUDA FP16 `sm_61`) | 3/40 + LRU 80 | 6.91 GiB | 9.61 GiB | **34.76 ms/step (1.34×)** |
| **Say-A 2.73bpw** | GTX 1070 8G (`--vram-cap 6144`, 6 GB 캡) | 0/40 + LRU 65 | 5.96 GiB | 10.17 GiB | **39.01 ms/step (1.19×)** |

## API 엔드포인트

`http://127.0.0.1:8877`에서 REST 및 OpenAI 호환 TTS API를 제공합니다(`/docs`에서 Swagger 문서 확인 가능). 외부 바인딩과 터널 사용 시 `SAY_A_API_KEY` / `--api-key` 인증이 필요합니다.

| 엔드포인트 | 네이티브 (`say-a serve`) | Python (`say_a`) | 설명 |
|---|:---:|:---:|---|
| `GET /v1/models` | ✓ | ✓ | 사용 가능한 모델 목록 및 현재 활성 모델 조회 |
| `POST /v1/tts` | ✓ (JSON, WAV/PCM, FIFO 대기열 ≤16) | ✓ (JSON/MsgPack, WAV/PCM/MP3/Opus) | 음성 합성 (`model` 자동 전환, `references` `start_sec`/`end_sec` 구간 커팅) |
| `POST /v1/tts/batch` | ✓ (1–32문장, WAV/PCM) | ✓ (1–32문장, WAV/PCM/MP3/Opus) | 순차 GPU 배치 합성 (모델 자동 전환 및 공용 참조 음성 1회 처리) |
| `POST /v1/audio/speech` | ✓ | ✓ | OpenAI TTS 호환 별칭 (`model` 자동 전환 지원) |
| `POST /api/model/switch` | ✓ | — | 활성 GPU 체크포인트 즉시 전환 |
| `POST /api/stream` | ✓ | — | 네이티브 웹 스튜디오 실시간 PCM16 스트리밍 |
| `WS /v1/tts/live` | — | ✓ | 양방향 실시간 스트리밍 (`start` → `text` → `flush` → `stop`) |
| `GET / POST / PATCH / DELETE /model` | — | ✓ | 로컬 보이스 모델 등록·관리 (`reference_id` 재사용) |
| `GET / POST /v1/memory*` | — | ✓ | 실시간 VRAM·RAM 조회, 캐시 정리, VRAM 0 B 언로드, 재로드 |
| `GET /docs`, `/openapi.json`, `/health` | ✓ | ✓ | 인터랙티브 API 문서 및 서버 상태 확인 |

```bash
curl -X POST http://127.0.0.1:8877/v1/tts \
  -H "Authorization: Bearer $SAY_A_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"drama3-fitq2-2.73bpw","text":"[chuckles] 다른 모델이 올라가 있으면 자동으로 전환해서 생성합니다!","format":"wav","seed":42}' \
  --output out.wav
```

## 지원 TTS 패밀리 & 백엔드

- **독립 네이티브 FITQ 2.0 (`native/fitq2/`):** Fish Audio Drama 3 전용 C++20 엔진 — NVIDIA CUDA(`sm_61+`: GTX 10xx / 16xx / RTX 20xx–50xx) 및 AMD ROCm/HIP(RDNA2/3/4, Strix Halo 통합 메모리, CDNA2/3) 지원, BLAS/PyTorch 의존성 없음.
- **`audio.cpp` GGUF:** Fish Drama 3, Irodori-TTS, CosyVoice 3, Chatterbox, Qwen3-TTS, F5-TTS, IndexTTS 2, Kokoro, MOSS-TTS, ZipVoice — AMD Vulkan · NVIDIA · Apple Metal · CPU-Only 지원.
- **네이티브 Irodori-TTS (`irodori_native`):** 48 kHz 단일·다중 화자 보이스 클로닝 및 4-스텝 MeanFlow(PyTorch + `requirements-fitq.txt` 필요).
- **HTTP 브리지:** GPT-SoVITS (`api_v2`), OpenAI / vLLM-Omni / SGLang-Omni (`/v1/audio/speech`).

## 라이선스 및 출처

- **코드:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ([LICENSE](LICENSE), [NOTICE](NOTICE)) — 개인·연구·비상업 용도로 자유롭게 사용할 수 있으며 상업적 이용은 별도 서면 허가 없이 금지됩니다. 내장 MIT 라이브러리(`yyjson`, `utf8proc`, `llama.cpp` 토크나이저 코어)는 원 MIT 라이선스를 유지합니다([THIRD_PARTY_LICENSES.txt](native/fitq2/THIRD_PARTY_LICENSES.txt)).
- **양자화 포맷:** 체크포인트는 [FITQ 2.0 (`Morrowmake/fitq`)](https://github.com/Morrowmake/fitq) 트렐리스 양자화 포맷으로 변환되었습니다.
- **모델 가중치:** 엔진과 별도로 배포되며 각 원본 라이선스를 따릅니다. [Fish Audio Drama 3 (`fishaudio/drama-3`)](https://huggingface.co/fishaudio/drama-3) 가중치 사용 시 Fish Audio Community License v1.0(*Built with Fish Audio*)을 준수해야 합니다.
