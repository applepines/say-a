# Say-A Quantitative Evaluation Suite (`benchmarks/`)

Say-A 코어 엔진은 **0-PyTorch**(`gradio`, `fastapi`, `uvicorn`, `numpy`)를 유지하며, 정량 품질·시스템 벤치마크 도구만 이 폴더의 별도 환경(`requirements-eval.txt`)으로 분리되어 있습니다.

## 평가 원칙 (Methodological Integrity)

1. **생존자 편향 차단:** 크래시/OOM(`rc != 0`)을 포함한 **전체 시도 건수**를 분모로 True Completion Rate를 산출하며, 5종 실패 유형(`crash_oom`, `truncation`, `loop_tail`, `dead_air`, `gibberish`)을 전수 분해합니다.
2. **비교 공정성:** 프롬프트 수·구성이 다른 모델 간 비교 시 자동으로 **공통 매칭 서브셋(Exact Matched Subset)**을 별도 집계하고, 기준선 대비 $\Delta$의 **Paired Bootstrap 95% CI (10,000회)** 및 **Wilcoxon Signed-Rank p-value**를 산출합니다.
3. **표준 다중 지표 (Seed-TTS-Eval + ITU-T P.835 계열):**
   - **발음 정확도:** `openai/whisper-large-v3-turbo` — 영어 **WER**, 한국어 **CER**, 일본어 **stdlib NFKC+Kana CER** (Zero-GPL 순수 Python 정규화; 모두 unclipped, **Plain vs Expressive 분리**)
   - **화자 유사도 (`SIM-o`):** `microsoft/wavlm-base-plus-sv` 코사인 유사도 (**동언어 vs 교차언어 분리** + Random Imposter 하한선 병기)
   - **지각 음질:** `utmos22_strong` (UTMOS 1–5) + Microsoft **DNSMOS P.835 ONNX** (`OVRL`, `SIG`, `BAK`) + 초고역 에너지 비율 (`8–22 kHz / 0–8 kHz`)
4. **공개 데이터 라이선스 준수:** 공개 벤치마크 오디오/레퍼런스에는 저작권 보호 음성(상업 게임·애니 등)을 절대 포함하지 않고 CC0 / CC-BY 퍼미시브 음성만 사용합니다.

## 실행 방법

```bash
# 1) 평가 전용 의존성 설치 (코어 환경과 분리 권장)
pip install -r benchmarks/requirements-eval.txt

# 2) 생성된 샘플 매니페스트 채점 (예: CUDA GPU)
python benchmarks/scripts/score_audio.py \
  --input path/to/generated_samples.json \
  --ref-dir path/to/ref_wavs \
  --baseline q4_k \
  --out-json benchmarks/results/eval_scored.json

# 3) Markdown 리포트 + Pareto SVG 차트 자동 렌더링
python benchmarks/scripts/render_report.py \
  --input benchmarks/results/eval_scored.json \
  --out-md BENCHMARKS.md \
  --out-svg benchmarks/figures/pareto_vram_vs_quality.svg
```
