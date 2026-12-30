#!/usr/bin/env bash
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Say-A FITQ 2.0 Native One-Click Launcher (Linux — NVIDIA CUDA & AMD ROCm/HIP)
#
# Usage:
#   ./run_native_linux.sh                     # Auto-detect binary & checkpoint, start Server Console on :8877
#   ./run_native_linux.sh 4.00bpw             # Use/download 4.00bpw instead of 2.73bpw
#   ./run_native_linux.sh --port 8877 --cloudflare-tunnel
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." 2>/dev/null && pwd || echo "${SCRIPT_DIR}")"

DEFAULT_VARIANT="2.73bpw"
EXPLICIT_VARIANT=0
PORT="${SAY_A_PORT:-8877}"
HOST="${SAY_A_HOST:-127.0.0.1}"
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    2.73|2.73bpw) DEFAULT_VARIANT="2.73bpw"; EXPLICIT_VARIANT=1 ;;
    4.00|4.0|4.00bpw) DEFAULT_VARIANT="4.00bpw"; EXPLICIT_VARIANT=1 ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

# 1) Locate say-a binary (with say-a-fitq2 fallback)
BIN_PATH="${SAY_A_BIN:-}"
if [[ -z "${BIN_PATH}" ]]; then
  for cand in \
    "${SCRIPT_DIR}/say-a" \
    "${REPO_ROOT}/say-a" \
    "${REPO_ROOT}/build-linux/say-a" \
    "${REPO_ROOT}/build-hip/say-a" \
    "${REPO_ROOT}/native/fitq2/build-linux/say-a" \
    "${REPO_ROOT}/native/fitq2/build-hip/say-a" \
    "${REPO_ROOT}/native/fitq2/build-release/say-a" \
    "${REPO_ROOT}/native/fitq2/build-native/say-a" \
    "${SCRIPT_DIR}/say-a-fitq2" \
    "${REPO_ROOT}/build-linux/say-a-fitq2" \
    "${REPO_ROOT}/build-hip/say-a-fitq2"; do
    if [[ -x "${cand}" ]]; then
      BIN_PATH="${cand}"
      break
    fi
  done
fi

if [[ -z "${BIN_PATH}" ]]; then
  echo "[Say-A] 'say-a' binary not found."
  echo "        Download a prebuilt package from GitHub Releases or build via native/fitq2/BUILD.md."
  exit 1
fi

# 2) Locate checkpoint directory (self-contained with drama3_codec.safetensors)
MODEL_DIR="${SAY_A_MODEL_DIR:-}"
if [[ -z "${MODEL_DIR}" ]]; then
  MODEL_NAME="drama3-fitq2-${DEFAULT_VARIANT}"
  for base in "${SCRIPT_DIR}/models" "${REPO_ROOT}/models" "${PWD}/models" "${SCRIPT_DIR}" "${REPO_ROOT}"; do
    if [[ -f "${base}/${MODEL_NAME}/fitq_manifest.json" ]]; then
      MODEL_DIR="${base}/${MODEL_NAME}"
      break
    fi
  done
fi

# Only fall back to the other local variant (or any valid checkpoint in models/) during automatic discovery.
if [[ -z "${MODEL_DIR}" && "${EXPLICIT_VARIANT}" == "0" ]]; then
  for alt in "drama3-fitq2-2.73bpw" "drama3-fitq2-4.00bpw"; do
    for base in "${SCRIPT_DIR}/models" "${REPO_ROOT}/models" "${PWD}/models"; do
      if [[ -f "${base}/${alt}/fitq_manifest.json" ]]; then
        MODEL_DIR="${base}/${alt}"
        break 2
      fi
    done
  done
fi
if [[ -z "${MODEL_DIR}" && "${EXPLICIT_VARIANT}" == "0" ]]; then
  for base in "${SCRIPT_DIR}/models" "${REPO_ROOT}/models" "${PWD}/models"; do
    if [[ -f "${base}/fitq_manifest.json" ]]; then
      MODEL_DIR="${base}"
      break
    fi
    if [[ -d "${base}" ]]; then
      for cand in "${base}"/*; do
        if [[ -f "${cand}/fitq_manifest.json" ]]; then
          MODEL_DIR="${cand}"
          break 2
        fi
      done
    fi
  done
fi

# 3) Offer automatic Hugging Face download if no local checkpoint was found
if [[ -z "${MODEL_DIR}" ]]; then
  if [[ -x "${SCRIPT_DIR}/say-a" || -x "${SCRIPT_DIR}/say-a-fitq2" ]]; then
    TARGET_DIR="${SCRIPT_DIR}/models/drama3-fitq2-${DEFAULT_VARIANT}"
  else
    TARGET_DIR="${REPO_ROOT}/models/drama3-fitq2-${DEFAULT_VARIANT}"
  fi
  HF_REPO="applepines/drama3-fitq2-${DEFAULT_VARIANT}"
  echo "[Say-A] No local checkpoint found."
  echo "        Target: ${HF_REPO} -> ${TARGET_DIR}"
  if command -v hf >/dev/null 2>&1; then
    echo "[Say-A] Downloading via 'hf download'..."
    hf download "${HF_REPO}" --local-dir "${TARGET_DIR}"
    MODEL_DIR="${TARGET_DIR}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    echo "[Say-A] Downloading via 'huggingface-cli download'..."
    huggingface-cli download "${HF_REPO}" --local-dir "${TARGET_DIR}"
    MODEL_DIR="${TARGET_DIR}"
  else
    echo "[Say-A] Install Hugging Face CLI first, then re-run:"
    echo "        pip install -U huggingface_hub"
    echo "        hf download ${HF_REPO} --local-dir ${TARGET_DIR}"
    exit 1
  fi
fi

# 4) Auto-generate API key if --cloudflare-tunnel is requested without SAY_A_API_KEY
WANT_TUNNEL=0
AUTO_GENERATED_KEY=0
for arg in "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; do
  if [[ "${arg}" == "--cloudflare-tunnel" ]]; then
    WANT_TUNNEL=1
  fi
done
if [[ "${WANT_TUNNEL}" == "1" && -z "${SAY_A_API_KEY:-}" ]]; then
  SAY_A_API_KEY="$(tr -dc 'A-Za-z0-9_-' </dev/urandom | head -c 24 || true)"
  export SAY_A_API_KEY
  AUTO_GENERATED_KEY=1
fi

echo "================================================================"
echo " Say-A"
echo " Binary : ${BIN_PATH}"
echo " Model  : ${MODEL_DIR}"
echo " Console: http://${HOST}:${PORT}/"
echo " Docs   : http://${HOST}:${PORT}/docs"
if [[ -z "${SAY_A_API_KEY:-}" ]]; then
  echo " Auth   : None (local 127.0.0.1 only - no password required)"
elif [[ "${AUTO_GENERATED_KEY}" == "1" ]]; then
  echo " Auth   : Enabled (auto-generated for tunnel)"
  if [[ -t 1 ]]; then
    echo " Pass   : ${SAY_A_API_KEY}"
  else
    echo " Pass   : (suppressed on non-interactive stdout; set SAY_A_API_KEY explicitly)"
  fi
else
  echo " Auth   : Enabled (using configured SAY_A_API_KEY)"
fi
echo "================================================================"

exec "${BIN_PATH}" serve \
  -m "${MODEL_DIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
