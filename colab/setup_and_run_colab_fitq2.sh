#!/usr/bin/env bash
# Say-A — Free Google Colab T4 (15 GiB VRAM, Turing sm_75) FITQ 2.0 `2.73bpw` Native Launcher
# License: CC BY-NC-SA 4.0 (see LICENSE and NOTICE in repository root)
#
# Builds (or reuses) the zero-Python `say-a` native CUDA binary targeting the detected
# Colab GPU architecture (e.g. `75-real` for Tesla T4, ~45s build, zero PyTorch dependency).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${SAY_A_WORK_DIR:-/content/say-a-work}"
if [[ ! -d /content && -z "${SAY_A_WORK_DIR:-}" ]]; then
  WORK_DIR="${REPO_ROOT}/.say-a-work"
fi
BIN_DIR="${WORK_DIR}/bin"
BUILD_DIR="${WORK_DIR}/build-fitq2"
BIN_PATH="${BIN_DIR}/say-a"

mkdir -p "${BIN_DIR}" "${WORK_DIR}/models" "${WORK_DIR}/samples"

echo "=================================================================="
echo " Say-A · FITQ 2.0 Native (2.73bpw) Colab Bootstrap"
echo "=================================================================="

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[Say-A] ERROR: NVIDIA GPU not detected. Switch Colab Runtime -> T4 / L4 / A100 GPU." >&2
  exit 1
fi

IFS=',' read -r GPU_NAME GPU_VRAM_MIB GPU_CC < <(
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n 1
)
GPU_NAME="$(echo "${GPU_NAME}" | xargs)"
GPU_VRAM_MIB="$(echo "${GPU_VRAM_MIB}" | xargs)"
GPU_CC_DIGITS="$(echo "${GPU_CC}" | tr -dc '0-9')"
echo "  - GPU : ${GPU_NAME} (${GPU_VRAM_MIB} MiB, sm_${GPU_CC_DIGITS})"

if [[ "${GPU_CC_DIGITS}" -lt 61 ]]; then
  echo "[Say-A] ERROR: FITQ 2.0 requires sm_61+ (Pascal/Turing T4 or newer), got sm_${GPU_CC_DIGITS}." >&2
  exit 1
fi

# Optional prebuilt binary URL or Google Drive path (skips build completely)
if [[ -n "${SAY_A_PREBUILT_BIN:-}" && -f "${SAY_A_PREBUILT_BIN}" ]]; then
  cp -f "${SAY_A_PREBUILT_BIN}" "${BIN_PATH}"
  chmod +x "${BIN_PATH}"
elif [[ -n "${SAY_A_PREBUILT_URL:-}" && ! -x "${BIN_PATH}" ]]; then
  echo "[1/2] Downloading prebuilt say-a binary..."
  curl -fSL --retry 3 "${SAY_A_PREBUILT_URL}" -o "${BIN_PATH}"
  chmod +x "${BIN_PATH}"
fi

if [[ ! -x "${BIN_PATH}" ]]; then
  echo "[1/2] Building standalone say-a targeting sm_${GPU_CC_DIGITS} (${GPU_CC_DIGITS}-real)..."
  if ! command -v ninja >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ninja-build >/dev/null 2>&1 || true
  fi
  NVCC_BIN="$(command -v nvcc || true)"
  if [[ -z "${NVCC_BIN}" && -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
  fi
  if [[ -z "${NVCC_BIN}" ]]; then
    echo "[Say-A] ERROR: nvcc not found on PATH or /usr/local/cuda/bin/nvcc." >&2
    exit 1
  fi
  GEN_ARGS=()
  if command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-G Ninja)
  fi
  cmake -S "${REPO_ROOT}/native/fitq2" -B "${BUILD_DIR}" "${GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="${NVCC_BIN}" \
    -DCMAKE_CUDA_ARCHITECTURES="${GPU_CC_DIGITS}-real" \
    -DBUILD_TESTING=OFF
  cmake --build "${BUILD_DIR}" --parallel --target say-a
  cp -f "${BUILD_DIR}/say-a" "${BIN_PATH}"
  chmod +x "${BIN_PATH}"
fi

echo "[2/2] Verifying binary & GPU..."
"${BIN_PATH}" --version
"${BIN_PATH}" devices

# Install lightweight cloudflared binary for optional Cloudflare Quick Tunnel (default OFF)
CF_BIN="${BIN_DIR}/cloudflared"
if [[ ! -x "${CF_BIN}" ]]; then
  echo "  - Downloading cloudflared (optional tunnel support)..."
  curl -fSL --retry 3 \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    -o "${CF_BIN}" && chmod +x "${CF_BIN}" || true
fi

echo "Done! Binary ready at: ${BIN_PATH}"
