#!/usr/bin/env bash
# Say-A — Free Google Colab T4 (15 GiB VRAM, Turing sm_75, 12.7 GiB RAM) & CPU Fallback Launcher
# License: CC BY-NC-SA 4.0 (see LICENSE and NOTICE in repository root)
#
# Usage examples:
#   # 1) Install runtime + audio.cpp binary only (used by Say_A_Colab_T4.ipynb)
#   bash colab/setup_and_run_colab_t4.sh --install-only
#
#   # 2) Run with a model stored in Google Drive (symlinked, zero extra disk copy)
#   MODEL_PATH="/content/drive/MyDrive/say-a/drama3-q2k-mix.gguf" \
#     SAY_A_SHARE=1 bash colab/setup_and_run_colab_t4.sh
#
#   # 3) Download from Hugging Face Hub or direct URL and start Gradio + REST API
#   HF_REPO_ID="your-org/say-a-models" \
#     HF_FILENAME="drama3-q2k-mix.gguf" \
#     SAY_A_SHARE=1 bash colab/setup_and_run_colab_t4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALL_ONLY=0
for arg in "$@"; do
  case "${arg}" in
    --install-only) INSTALL_ONLY=1 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "[Say-A] Unknown argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

WORK_DIR="${SAY_A_WORK_DIR:-/content/say-a-work}"
if [[ ! -d /content && -z "${SAY_A_WORK_DIR:-}" ]]; then
  WORK_DIR="${REPO_ROOT}/.say-a-work"
fi
BIN_DIR="${WORK_DIR}/bin"
MODEL_DIR="${SAY_A_MODEL_DIR:-${WORK_DIR}/models}"
REF_DIR="${SAY_A_REF_DIR:-${WORK_DIR}/samples}"
CUDA12_LIBS_DIR="${WORK_DIR}/cuda12-libs"
ENV_FILE="${WORK_DIR}/runtime.env"

AUDIOCPP_TAG="${AUDIOCPP_TAG:-v0.9.8-mr3-acemusic}"
CUDA_TARBALL_URL="https://github.com/0xShug0/audio.cpp/releases/download/${AUDIOCPP_TAG}/audio-${AUDIOCPP_TAG}-bin-ubuntu-x64-cuda12.8-colab.tar.gz"
CPU_TARBALL_URL="https://github.com/0xShug0/audio.cpp/releases/download/${AUDIOCPP_TAG}/audio-${AUDIOCPP_TAG}-bin-ubuntu-x64-cpu-portable.tar.gz"

PORT="${SAY_A_PORT:-8877}"
SAY_A_SHARE="${SAY_A_SHARE:-0}"
SAY_A_FAMILY="${SAY_A_FAMILY:-auto}"
MEMORY_MODE="${SAY_A_MEMORY_MODE:-}"

mkdir -p "${BIN_DIR}" "${MODEL_DIR}" "${REF_DIR}"

echo "=================================================================="
echo " Say-A · Google Colab T4 / CUDA / CPU-Fallback Bootstrap"
echo "=================================================================="
echo "[1/5] Detecting hardware..."

HAS_NVIDIA=0
GPU_NAME="None (CPU-Only)"
GPU_VRAM_MIB=0
GPU_CC=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits >/dev/null 2>&1; then
  IFS=',' read -r GPU_NAME GPU_VRAM_MIB GPU_CC < <(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n 1)
  GPU_NAME="$(echo "${GPU_NAME}" | xargs)"
  GPU_VRAM_MIB="$(echo "${GPU_VRAM_MIB}" | xargs)"
  GPU_CC="$(echo "${GPU_CC}" | xargs)"
  HAS_NVIDIA=1
fi

RAM_TOTAL_GIB="$(awk '/MemTotal:/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null || echo "0")"
RAM_AVAIL_GIB="$(awk '/MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null || echo "0")"
DISK_AVAIL_GIB="$(df -BG --output=avail "${WORK_DIR}" | tail -n 1 | tr -dc '0-9')"

echo "  - GPU : ${GPU_NAME} (${GPU_VRAM_MIB} MiB, sm_${GPU_CC:-none})"
echo "  - RAM : ${RAM_AVAIL_GIB} / ${RAM_TOTAL_GIB} GiB available"
echo "  - Disk: ${DISK_AVAIL_GIB} GiB free at ${WORK_DIR}"

if [[ -z "${MEMORY_MODE}" ]]; then
  if [[ "${HAS_NVIDIA}" -eq 1 && "${GPU_VRAM_MIB}" -le 16896 ]]; then
    # Tesla T4 (15360 MiB) or 16 GB GPU -> t4_safe enforces Turing FP32 codec + 5 CPU layers (Peak <= 14.0 GiB even on 28s+ref scripts)
    MEMORY_MODE="t4_safe"
  else
    MEMORY_MODE="auto"
  fi
fi
echo "  - Plan: MEMORY_MODE=${MEMORY_MODE} (family=${SAY_A_FAMILY})"

echo "[2/5] Installing Say-A lightweight Python dependencies (no PyTorch reinstall)..."
python3 -m pip install -q --upgrade pip >/dev/null 2>&1 || true
python3 -m pip install -q -r "${REPO_ROOT}/requirements.txt"

if [[ "${HAS_NVIDIA}" -eq 1 ]]; then
  TARGET_DIR="${BIN_DIR}/cuda12.8-colab"
  TARBALL="${WORK_DIR}/audio-cuda12.8-colab.tar.gz"
  AUDIOCPP_BIN="${TARGET_DIR}/audiocpp_server"
  DOWNLOAD_URL="${CUDA_TARBALL_URL}"
else
  TARGET_DIR="${BIN_DIR}/cpu-portable"
  TARBALL="${WORK_DIR}/audio-cpu-portable.tar.gz"
  AUDIOCPP_BIN="${TARGET_DIR}/audiocpp_server"
  DOWNLOAD_URL="${CPU_TARBALL_URL}"
fi

echo "[3/5] Fetching official Apache-2.0 audio.cpp (${AUDIOCPP_TAG}) prebuilt..."
if [[ ! -x "${AUDIOCPP_BIN}" ]]; then
  mkdir -p "${TARGET_DIR}"
  curl -fSL --retry 3 -C - "${DOWNLOAD_URL}" -o "${TARBALL}"
  tar -xzf "${TARBALL}" -C "${TARGET_DIR}"
  rm -f "${TARBALL}"
  # Handle tarballs that unpack either flat or inside one top-level folder
  FOUND_SRV="$(find "${TARGET_DIR}" -maxdepth 3 -type f -name 'audiocpp_server' | head -n 1 || true)"
  if [[ -n "${FOUND_SRV}" ]]; then
    AUDIOCPP_BIN="${FOUND_SRV}"
    chmod +x "${AUDIOCPP_BIN}"
  fi
  FOUND_CLI="$(find "${TARGET_DIR}" -maxdepth 3 -type f -name 'audiocpp_cli' | head -n 1 || true)"
  if [[ -n "${FOUND_CLI}" ]]; then
    chmod +x "${FOUND_CLI}"
  fi
fi

if [[ ! -x "${AUDIOCPP_BIN}" ]]; then
  echo "[Say-A] ERROR: audiocpp_server binary not found after extraction under ${TARGET_DIR}" >&2
  exit 1
fi
echo "  - Binary: ${AUDIOCPP_BIN}"

echo "[4/5] Verifying shared library dependencies (CUDA 12 auto-shim for CUDA 13 VMs)..."
SAY_A_CUDA_LIB_DIR=""
if [[ "${HAS_NVIDIA}" -eq 1 ]]; then
  SAY_A_CUDA_LIB_DIR="$(python3 - "${AUDIOCPP_BIN}" "${CUDA12_LIBS_DIR}" <<'PY'
import os, subprocess, sys
from pathlib import Path

binary = Path(sys.argv[1])
lib_root = Path(sys.argv[2])
pkg_map = {
    "libcublas": "nvidia-cublas-cu12",
    "libcudart": "nvidia-cuda-runtime-cu12",
    "libcufft": "nvidia-cufft-cu12",
    "libcurand": "nvidia-curand-cu12",
    "libnvrtc": "nvidia-cuda-nvrtc-cu12",
}

def collect_dirs(root: Path):
    if not root.is_dir():
        return []
    return sorted({str(p.parent) for p in root.rglob("lib*.so*")})

def find_missing(extra_dirs):
    env = os.environ.copy()
    dirs = [str(binary.parent)] + extra_dirs
    if env.get("LD_LIBRARY_PATH"):
        dirs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(dirs)
    out = subprocess.run(["ldd", str(binary)], env=env, capture_output=True, text=True).stdout
    miss = []
    for line in out.splitlines():
        if "not found" in line and "libcuda.so" not in line:
            miss.append(line.split("=>")[0].strip())
    return sorted(set(miss))

existing_dirs = collect_dirs(lib_root)
missing = find_missing(existing_dirs)
if missing:
    pkgs = sorted({
        pkg for lib in missing
        for prefix, pkg in pkg_map.items()
        if lib.split(".so")[0].startswith(prefix)
    })
    if pkgs:
        sys.stderr.write(f"  - Installing missing CUDA 12 runtime wheels: {', '.join(pkgs)}\n")
        lib_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(lib_root), *pkgs],
            check=True,
        )
        existing_dirs = collect_dirs(lib_root)
        missing = find_missing(existing_dirs)
if missing:
    sys.stderr.write(f"  - WARNING: unresolved shared libraries: {', '.join(missing)}\n")
print(":".join(existing_dirs))
PY
)"
fi

if [[ -n "${SAY_A_CUDA_LIB_DIR}" ]]; then
  echo "  - CUDA 12 shims: ${SAY_A_CUDA_LIB_DIR}"
fi

# Persist resolved runtime variables for notebook cells
cat > "${ENV_FILE}" <<EOF
export SAY_A_AUDIOCPP_BIN="${AUDIOCPP_BIN}"
export SAY_A_AUDIOCPP_SERVER_BIN="${AUDIOCPP_BIN}"
export SAY_A_CUDA_LIB_DIR="${SAY_A_CUDA_LIB_DIR}"
export SAY_A_MODEL_DIR="${MODEL_DIR}"
export SAY_A_REF_DIR="${REF_DIR}"
export SAY_A_MEMORY_MODE="${MEMORY_MODE}"
export SAY_A_HAS_NVIDIA="${HAS_NVIDIA}"
EOF
echo "  - Saved runtime environment to ${ENV_FILE}"

# Copy bundled reference samples if present in repo/portable kit
if [[ -d "${REPO_ROOT}/samples" && -z "$(ls -A "${REF_DIR}" 2>/dev/null || true)" ]]; then
  cp -rn "${REPO_ROOT}/samples/." "${REF_DIR}/" || true
fi

if [[ "${INSTALL_ONLY}" -eq 1 ]]; then
  echo "[5/5] --install-only complete. Ready to load a .gguf model and start Say-A!"
  exit 0
fi

echo "[5/5] Preparing model & starting Say-A server..."
if [[ -n "${MODEL_PATH:-}" ]]; then
  if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "[Say-A] ERROR: MODEL_PATH not found: ${MODEL_PATH}" >&2
    exit 1
  fi
  RESOLVED_MODEL="$(readlink -f "${MODEL_PATH}")"
  MODEL_DIR="$(dirname "${RESOLVED_MODEL}")"
  echo "  - Using local/Drive model directory directly (0 B copy, no external symlink): ${MODEL_DIR}"
elif [[ -n "${HF_REPO_ID:-}" && -n "${HF_FILENAME:-}" ]]; then
  if [[ "${DISK_AVAIL_GIB}" -lt 16 ]]; then
    echo "[Say-A] WARNING: Only ${DISK_AVAIL_GIB} GiB free disk; Drama 3 Q2_K-Mix (13.4 GiB) needs ~13.4 GiB." >&2
  fi
  python3 -m pip install -q huggingface_hub
  python3 - "${HF_REPO_ID}" "${HF_FILENAME}" "${MODEL_DIR}" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, filename, model_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
path = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    local_dir=str(model_dir),
    token=os.environ.get("HF_TOKEN") or None,
)
print(f"  - Downloaded from Hugging Face: {path}")
PY
elif [[ -n "${MODEL_URL:-}" ]]; then
  if [[ "${DISK_AVAIL_GIB}" -lt 16 ]]; then
    echo "[Say-A] WARNING: Only ${DISK_AVAIL_GIB} GiB free disk; Drama 3 Q2_K-Mix (13.4 GiB) needs ~13.4 GiB." >&2
  fi
  OUT_NAME="${MODEL_FILENAME:-$(basename "${MODEL_URL%%\?*}")}"
  [[ "${OUT_NAME}" == *.gguf ]] || OUT_NAME="${OUT_NAME}.gguf"
  DEST="${MODEL_DIR}/${OUT_NAME}"
  if [[ ! -f "${DEST}" ]]; then
    if command -v aria2c >/dev/null 2>&1; then
      aria2c -x 8 -s 8 -k 4M --continue=true -d "${MODEL_DIR}" -o "${OUT_NAME}" "${MODEL_URL}"
    else
      curl -fSL --retry 3 -C - "${MODEL_URL}" -o "${DEST}"
    fi
  fi
  echo "  - Ready model: ${DEST}"
fi

GGUF_COUNT="$(find "${MODEL_DIR}" -maxdepth 1 \( -type f -o -type l \) -name '*.gguf' | wc -l | tr -d ' ')"
if [[ "${GGUF_COUNT}" -eq 0 ]]; then
  echo "[Say-A] WARNING: No .gguf found in ${MODEL_DIR}. Set MODEL_PATH, MODEL_URL, or HF_REPO_ID+HF_FILENAME."
  echo "        Server will still start in dry_run mode until a .gguf is placed in ${MODEL_DIR}."
fi

export SAY_A_CUDA_LIB_DIR="${SAY_A_CUDA_LIB_DIR}"
export SAY_A_AUDIOCPP_SERVER_BIN="${AUDIOCPP_BIN}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CMD=(
  python3 -m say_a
  --host 127.0.0.1
  --port "${PORT}"
  --audiocpp-bin "${AUDIOCPP_BIN}"
  --model-dir "${MODEL_DIR}"
  --allowed-ref-dir "${REF_DIR}"
  --memory-mode "${MEMORY_MODE}"
  --family "${SAY_A_FAMILY}"
)
if [[ "${GGUF_COUNT}" -gt 0 ]]; then
  CMD+=(--autoload)
fi
if [[ "${SAY_A_SHARE}" == "1" || "${SAY_A_SHARE}" == "true" ]]; then
  if [[ -z "${SAY_A_API_KEY:-}" ]]; then
    echo "[Say-A] ERROR: SAY_A_SHARE=1 requires SAY_A_API_KEY to protect the public tunnel." >&2
    echo "        Set an API key first, e.g.: export SAY_A_API_KEY=\"\$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')\"" >&2
    exit 1
  fi
  CMD+=(--share)
fi
if [[ -n "${SAY_A_API_KEY:-}" ]]; then
  export SAY_A_API_KEY
  echo "  - Auth: SAY_A_API_KEY configured via environment (redacted)"
fi

echo "  - Launching: ${CMD[*]}"
exec "${CMD[@]}"
