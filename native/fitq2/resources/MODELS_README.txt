Say-A Models Directory / 모델 저장 폴더
=======================================

Place your downloaded Hugging Face model folder(s) inside this `models/` folder:
다운로드한 Hugging Face 모델 폴더를 이 `models/` 폴더 안에 넣어 주세요:

  models/
  ├── drama3-fitq2-2.73bpw/      (Recommended · 6–16 GB+ GPUs & Colab T4 / 기본 추천)
  └── drama3-fitq2-4.00bpw/      (Flagship · 16–24 GB+ GPUs / 최상위 품질 · 동시 보관 시 웹에서 전환 가능)

Download examples (each checkpoint already bundles drama3_codec.safetensors):
  hf download applepines/drama3-fitq2-2.73bpw --local-dir ./models/drama3-fitq2-2.73bpw
  hf download applepines/drama3-fitq2-4.00bpw --local-dir ./models/drama3-fitq2-4.00bpw

Skip duplicate 1.5 GB codec when downloading a second model (auto-shared):
두 번째 모델을 받을 때 코덱(1.5 GB) 중복 다운로드 생략 (자동 공유):
  hf download applepines/drama3-fitq2-4.00bpw --exclude drama3_codec.safetensors --local-dir ./models/drama3-fitq2-4.00bpw

Custom location / 다른 폴더에 두고 실행할 때:
  Set environment variable SAY_A_MODEL_DIR=/path/to/drama3-fitq2-2.73bpw
