# Say-A Windows 실행 가이드 (독립 네이티브 `say-a.exe` · WSL2 · Python 스튜디오)

**Say-A** (`CC BY-NC-SA 4.0` 비상업 라이선스)를 **Windows 10/11** 환경에서 설치·실행하기 위한 안내서입니다.

> **어떤 방식을 선택할까요?**
> - **추천 1 — 독립 네이티브 엔진 (`say-a.exe`, Zero Python / Zero PyTorch, NVIDIA `sm_61+` GTX 10xx / 16xx / RTX 20xx–50xx)**
>   - Python · PyTorch · Triton · cuBLAS · cuDNN · MSVC 런타임 설치가 **전혀 필요 없는** 단일 실행 파일(`say-a.exe`)
>   - NVIDIA 드라이버(528.33+, 권장 572.61+)만 있으면 **6 GB~24 GB+ GPU**에서 웹 스튜디오 + `/docs` + REST / OpenAI 호환 API까지 단독 실행
> - **추천 2 — Windows WSL2 Ubuntu (AMD Radeon ROCm/HIP 네이티브 또는 NVIDIA Linux)**
>   - AMD Radeon (`gfx103x` / `gfx11xx` / `gfx12xx`, ROCm 7.2 WSL2)에서 rocBLAS·MIOpen 없이 **네이티브 HIP `say-a`** 직접 빌드·실행 가능
>   - WSL2 내부 `http://127.0.0.1:8877` 서버에 Windows 브라우저에서 그대로 접속 가능
> - **대안 — Python `say_a` 서버 (다중 TTS 패밀리 · `audio.cpp` GGUF · `irodori_native` · CPU-Only)**
>   - Drama 3 외 Irodori-TTS, CosyVoice 3, Kokoro 등 멀티 패밀리 GGUF나 CPU-Only 환경이 필요할 때 사용

---

## 1. 모델 체크포인트 다운로드 (공통 · 코덱 내장)

Hugging Face 저장소에 **오디오 코덱 `drama3_codec.safetensors` (`1.46 GiB`)가 이미 포함**되어 있어 저장소 하나만 받으면 바로 실행됩니다.

| 체크포인트 | Hugging Face 저장소 | 총 용량 | 추천 환경 |
|---|---|---:|---|
| **`drama3-fitq2-2.73bpw`** *(기본 추천)* | [applepines/drama3-fitq2-2.73bpw](https://huggingface.co/applepines/drama3-fitq2-2.73bpw) | `15.14 GiB` | **6–16 GB+ 전 구간 지원** · 16 GB 풀 상주 · GGUF Q4_K 전 지표 상회 |
| **`drama3-fitq2-4.00bpw`** *(플래그십)* | [applepines/drama3-fitq2-4.00bpw](https://huggingface.co/applepines/drama3-fitq2-4.00bpw) | `20.01 GiB` | **24 GB 풀 상주 (`~5×`) · 16 GB 경량 오프로드** · `tw_KL 0.00262` · 크로스링궐 FP8 동점 |

```powershell
# PowerShell (Windows) — 기본 추천 2.73bpw
hf download applepines/drama3-fitq2-2.73bpw --local-dir .\models\drama3-fitq2-2.73bpw

# 두 번째 모델(4.00bpw)을 받을 때 코덱(1.46 GiB) 중복 다운로드 생략 (자동 공유)
hf download applepines/drama3-fitq2-4.00bpw --exclude drama3_codec.safetensors --local-dir .\models\drama3-fitq2-4.00bpw
```

```bash
# WSL2 (Ubuntu bash)
hf download applepines/drama3-fitq2-2.73bpw --local-dir ./models/drama3-fitq2-2.73bpw
```

---

## 2. 방법 1: 독립 네이티브 `say-a.exe` 실행 (가장 간편 · NVIDIA)

[GitHub Releases](https://github.com/applepines/say-a/releases)에서 `say-a-windows-x64.zip` 패키지(`say-a.exe` + 원클릭 실행기 `run_windows.bat` 동봉)를 압축 해제하거나, [`native/fitq2/BUILD.md`](../native/fitq2/BUILD.md) 안내대로 직접 빌드합니다.

**원클릭 실행 (가장 쉬움):** 압축을 푼 폴더에서 `run_windows.bat`를 더블클릭하면 모델 탐색/다운로드 후 스튜디오(`http://127.0.0.1:8877/`)를 자동으로 엽니다. `4.00bpw`를 쓰려면 터미널에서 `run_windows.bat 4.00bpw`로 실행하세요.

```powershell
# 직접 CLI로 실행할 때:
# 1) GPU 및 VRAM 감지 확인
.\say-a.exe devices

# 2) 내장 웹 스튜디오 + REST/스트리밍 API 실행 (기본 포트 8877, 로컬 루프백 전용)
#    모델 폴더 내 drama3_codec.safetensors 자동 인식 · 한/영 & 화이트/다크 UI + 헤더 모델 스위처 + /docs 내장
#    같은 models\ 폴더(또는 --models-dir)의 다른 체크포인트도 자동 인식해 UI·API("model") 요청으로 자동 전환
.\say-a.exe serve -m .\models\drama3-fitq2-2.73bpw --models-dir .\models --port 8877

# 3) (선택) Cloudflare 임시 터널 열기 (기본값: 꺼짐 · SAY_A_API_KEY 필수)
$env:SAY_A_API_KEY = "my-secret-token"
.\say-a.exe serve -m .\models\drama3-fitq2-2.73bpw --port 8877 --cloudflare-tunnel

# 4) (선택) 단발 CLI 보이스 클로닝 음성 합성
.\say-a.exe synth `
  -m .\models\drama3-fitq2-2.73bpw `
  --ref .\samples\ref.wav `
  --ref-text "참조 음성의 대본 텍스트" `
  --text "안녕하세요! Windows 네이티브 Say-A 엔진 테스트입니다." `
  -o output.wav `
  --seed 42
```

실행 후 브라우저에서 **`http://127.0.0.1:8877/`** (스튜디오) 또는 **`http://127.0.0.1:8877/docs`** (API 문서)로 접속합니다.

---

## 3. 방법 2: Windows WSL2 (Ubuntu) — AMD Radeon ROCm/HIP 네이티브 또는 NVIDIA

AMD Radeon GPU(RX 9060 XT / RX 7900 시리즈 등)는 Windows에 공식 ROCm for WSL2 드라이버 설치 후, WSL2 Ubuntu에서 **rocBLAS · MIOpen 없이** 네이티브 HIP 엔진을 직접 빌드해 실행할 수 있습니다. *(ROCm 7.2.4 이상에서는 호스트 컴파일러도 `/opt/rocm/llvm/bin/clang++` 지정 권장)*

```bash
git clone https://github.com/applepines/say-a.git
cd say-a

# AMD ROCm/HIP 네이티브 빌드 (예: RX 9060 XT = gfx1200, RX 7900 = gfx1100, Strix Halo = gfx1151)
cmake -S native/fitq2 -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSAY_A_BACKEND=HIP \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES="gfx1200"
cmake --build build-hip --parallel

# 실행 (Windows 브라우저에서 http://127.0.0.1:8877 그대로 접속)
./build-hip/say-a serve -m ./models/drama3-fitq2-2.73bpw --port 8877
```

---

## 4. 방법 3: Python `say_a` 웹 스튜디오 & REST API 서버 (멀티 패밀리 GGUF / `irodori_native`)

```powershell
git clone https://github.com/applepines/say-a.git
cd say-a

# 원클릭 설치 (.venv + 의존성 + 자가진단)
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1

# 기본 실행 (127.0.0.1:8877, 자동 VRAM 최적화, 터널 꺼짐)
powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -Autoload

# VRAM 절약 모드 또는 수동 상한(GiB)
powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -MemoryMode vram_save -Autoload
powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -VramBudget 10 -Autoload

# 선택: Cloudflare 임시 터널 열기 (API 키 필수)
powershell -ExecutionPolicy Bypass -File .\scripts\run_windows.ps1 -ModelDir .\models -CloudflareTunnel -ApiKey "my-secret-token" -Autoload
```

---

## 5. PowerShell API 호출 예시 (`http://127.0.0.1:8877`)

LAN 외부 바인딩(`--host 0.0.0.0`)이나 `--cloudflare-tunnel` 사용 시에는 반드시 `SAY_A_API_KEY` / `--api-key` 인증이 요구됩니다.

```powershell
# 동기 WAV 생성 (네이티브 & Python 서버 공용 · model 자동 전환 및 참조 구간 커팅 지원)
$body = @{
  model = "drama3-fitq2-2.73bpw"
  text = "안녕하세요! 윈도우에서 테스트 중입니다."
  format = "wav"
  seed = 42
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8877/v1/tts `
  -ContentType "application/json; charset=utf-8" -Body $body -OutFile out.wav

# Python 서버 메모리 관리 엔드포인트 (조회 / 캐시 정리 / VRAM 0 B 완전 반납 / 재로드)
Invoke-RestMethod http://127.0.0.1:8877/v1/memory | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post http://127.0.0.1:8877/v1/memory/unload
```

---

## 6. 실기 검증 기준표 (네이티브 FITQ 2.0 `say-a`)

| GPU & 백엔드 | 체크포인트 | 배치 모드 | 피크 VRAM | 호스트 RAM (`RssAnon`) | 디코드 속도 |
|---|---|---|---:|---:|---:|
| RTX 3090 Ti 24G (CUDA BF16) | 4.00bpw | 40/40 풀 상주 | 17.69 GiB | 1.25 GiB | **8.55 ms (5.43× RTx)** |
| RTX 4060 Ti 16G (CUDA BF16) | 4.00bpw | 자동 오프로드 (30/40) | 14.54 GiB | 5.61 GiB | **18.89 ms (2.46× RTx)** |
| AMD RX 9060 XT 16G (HIP WSL2) | 4.00bpw | 자동 오프로드 (31/40) | 14.77 GiB | 5.25 GiB | **24.62 ms (1.89× RTx)** |
| RTX 5060 8G (CUDA BF16) | 4.00bpw | 자동 오프로드 (0/40) | 7.11 GiB | 15.34 GiB | **27.55 ms (1.69× RTx)** |
| RTX 3090 Ti 24G (CUDA BF16) | 2.73bpw | 40/40 풀 상주 | 12.83 GiB | 0.86 GiB | **8.33 ms (5.57× RTx)** |
| RTX 4060 Ti 16G (CUDA BF16) | 2.73bpw | 40/40 풀 상주 | 12.83 GiB | 0.92 GiB | **14.73 ms (3.15× RTx)** |
| AMD RX 9060 XT 16G (HIP WSL2) | 2.73bpw | 40/40 풀 상주 | 12.68 GiB | 1.06 GiB | **21.29 ms (2.18× RTx)** |
| RTX 3060 12G (CUDA BF16) | 2.73bpw | 자동 오프로드 (28/40) | 10.90 GiB | 3.92 GiB | **15.82 ms (2.93× RTx)** |
| RTX 5060 8G (CUDA BF16) | 2.73bpw | 자동 오프로드 (2/40) | 7.09 GiB | 9.91 GiB | **18.64 ms (2.49× RTx)** |
| RTX 2080 SUPER 8G (CUDA FP16) | 2.73bpw | 자동 오프로드 (2/40) | 6.85 GiB | 9.83 GiB | **26.28 ms (1.77× RTx)** |
| GTX 1070 8G (CUDA FP16 `sm_61`) | 2.73bpw | 자동 오프로드 (3/40) | 6.91 GiB | 9.61 GiB | **34.76 ms (1.34× RTx)** |

---

## 7. 자주 겪는 문제 해결 (Troubleshooting)

1. **`--cloudflare-tunnel` 또는 `--host 0.0.0.0` 실행 시 보안 오류로 종료됨:**
   - 외부 노출 시 인증이 강제됩니다. `$env:SAY_A_API_KEY="비밀키"` 설정 또는 `--api-key` 옵션을 함께 전달하세요.
2. **네이티브 `say-a`에서 `Missing --codec` 오류:**
   - `applepines/drama3-fitq2-2.73bpw` / `4.00bpw` 저장소 전체를 내려받으면 `drama3_codec.safetensors`가 모델 폴더 안에 포함되어 자동 인식됩니다. 별도 위치에 있다면 `--codec <경로>`로 지정하세요.
3. **Python 서버에서 `Streaming audio output requires ffmpeg`:**
   - `pip install -U imageio-ffmpeg` 설치 후 재실행하면 내장 `ffmpeg`를 자동 연결합니다.
4. **8 GB 이하 GPU에서 `4.00bpw` 실행 시 시스템 RAM 사용량 또는 끊김이 느껴질 때:**
   - 6–12 GB GPU에서는 **`2.73bpw`**(GTX 1070 8G `1.34×`, RTX 5060 8G `2.49×`, RTX 3060 12G `2.93×`, 호스트 RAM `3.9–9.9 GiB`) 사용을 권장하며, 스튜디오 UI가 `1×` 미만 환경에서도 자동으로 프리버퍼링을 조절해 끊김 없이 재생합니다.
