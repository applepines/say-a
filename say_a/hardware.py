"""Universal multi-vendor GPU (CUDA / ROCm / XPU / Vulkan / MPS) + first-class CPU detector
and format-aware memory planner grounded in actual measured tensor sizes.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .catalog import infer_format_from_filename
from .config import FORMAT_SPECS

MEMORY_MODES = (
    "auto",
    "vram_save",
    "t4_safe",
    "ssd_cache_16",
    "ssd_cache_32",
    "ssd_cache_48",
    "ssd_cache_64",
    "ssd_cache_96",
    "ssd_cache_128",
    "full_vram",
)


def compute_vram_save_cap_gib(vram_gib: float) -> float:
    """Compute a coexistence-friendly VRAM budget cap for `memory_mode='vram_save'`.

    Keeps smooth real-time streaming while leaving substantial VRAM free for concurrent apps
    (ComfyUI, local LLMs, games):
      - > 12.5 GiB GPUs (16G/24G/32G/48G/80G): cap to 12.0 GiB (hybrid ~10-11 GiB peak)
      - > 8.5 GiB GPUs (10G/12G): cap to 8.0 GiB (lean offload ~5.5-6.0 GiB peak)
      - <= 8.5 GiB GPUs: already minimal offload (keep device VRAM)
    """
    v = float(vram_gib or 0.0)
    if v <= 0.0:
        return 0.0
    if v > 12.5:
        return min(v, 12.0)
    if v > 8.5:
        return 8.0
    return v


@dataclass
class GPUDeviceInfo:
    index: int
    vendor: str           # "nvidia" | "amd" | "intel" | "apple" | "vulkan" | "cpu"
    backend: str          # "cuda" | "rocm" | "xpu" | "vulkan" | "mps" | "cpu"
    name: str
    vram_gib: float
    compute_cap: str = ""
    needs_fp32_safe_mode: bool = False


@dataclass
class RuntimePlan:
    preset: str           # "Full VRAM" | "Hybrid Offload" | "Low VRAM" | "SSD Expert Cache" | "CPU Only"
    backend: str          # "audiocpp" | "gptsovits_http" | "http_omni" | "dry_run"
    model_format: str     # key in FORMAT_SPECS
    device_label: str
    vram_gib: float
    host_ram_gib: float
    est_gpu_vram_gib: float
    est_cpu_expert_layers: int
    fp32_safe_mode: bool
    notes: List[str]
    moe_disk_experts: bool = False
    moe_disk_cache_slots: int = 32
    moe_pin_experts: bool = True
    cpu_threads: int = 4


def get_system_ram_gib() -> Tuple[float, float]:
    """Return (total_gib, available_gib) across Linux, Windows, and macOS (stdlib-first)."""
    if os.path.exists("/proc/meminfo"):
        total_kb = avail_kb = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
        if total_kb > 0:
            return total_kb / (1024 ** 2), avail_kb / (1024 ** 2)
    if platform.system() == "Windows":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024 ** 3), stat.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        return vm.total / (1024 ** 3), vm.available / (1024 ** 3)
    except Exception:
        return 16.0, 10.0


def _infer_vendor(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "cmp", "tesla", "quadro")):
        return "nvidia"
    if any(k in low for k in ("amd", "radeon", "rx ", "ryzen")):
        return "amd"
    if any(k in low for k in ("intel", "arc", "xe", "uhd", "iris")):
        return "intel"
    if "apple" in low:
        return "apple"
    return "vulkan"


def _is_pre_ampere_nvidia(name: str) -> bool:
    low = (name or "").lower()
    return any(
        k in low
        for k in (
            "tesla t4", " t4", "v100", "p100", "p40", "p4",
            "rtx 20", "gtx 16", "gtx 10", "titan rtx", "quadro rtx",
        )
    )


def _detect_audiocpp_devices(audiocpp_bin: str = "") -> List[GPUDeviceInfo]:
    """Query `audiocpp_cli --list-devices --json` (works on Windows/Linux/macOS with zero PyTorch)."""
    cli = (
        audiocpp_bin
        or os.environ.get("SAY_A_AUDIOCPP_BIN", "")
        or os.environ.get("AUDIOCPP_BIN", "")
        or shutil.which("audiocpp_cli")
        or shutil.which("audiocpp_cli.exe")
        or ""
    )
    if not cli or not os.path.isfile(cli):
        return []
    # Colab prebuilt bundles only ship audiocpp_server, which does not accept --list-devices
    if os.path.basename(cli).lower().startswith("audiocpp_server"):
        return []
    try:
        out = subprocess.check_output(
            [cli, "--list-devices", "--json"],
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=8,
        )
    except Exception:
        return []
    payload = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("{") and '"devices"' in s:
            try:
                payload = json.loads(s)
                break
            except Exception:
                continue
    if not isinstance(payload, dict):
        return []
    devs: List[GPUDeviceInfo] = []
    for d in payload.get("devices", []):
        backend = str(d.get("backend", "")).lower()
        if backend == "hip":
            backend = "rocm"
        if backend not in ("cuda", "vulkan", "rocm", "metal"):
            continue
        desc = str(d.get("description") or d.get("name") or f"{backend.upper()} #{d.get('index', 0)}")
        low = desc.lower()
        if "llvmpipe" in low or "lavapipe" in low or "microsoft basic" in low:
            continue
        mem = d.get("memory") or {}
        total_b = float(mem.get("total_bytes") or 0)
        vram_gib = round(total_b / (1024 ** 3), 2) if total_b > 0 else 8.0
        devs.append(GPUDeviceInfo(
            index=int(d.get("index", 0)),
            vendor=_infer_vendor(desc),
            backend=backend,
            name=f"{desc} ({backend.upper()})",
            vram_gib=vram_gib,
            compute_cap=backend,
            needs_fp32_safe_mode=(backend == "vulkan" or (backend == "cuda" and _is_pre_ampere_nvidia(desc))),
        ))
    return devs


def _detect_nvidia_smi() -> List[GPUDeviceInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
    except Exception:
        return []
    devs: List[GPUDeviceInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        cc = parts[3] if len(parts) > 3 else ""
        try:
            idx = int(parts[0])
            mem_mib = float(parts[2])
        except ValueError:
            continue
        try:
            cc_num = float(cc)
        except Exception:
            cc_num = 0.0
        devs.append(GPUDeviceInfo(
            index=idx, vendor="nvidia", backend="cuda", name=parts[1],
            vram_gib=round(mem_mib / 1024.0, 2), compute_cap=cc,
            needs_fp32_safe_mode=(0.0 < cc_num < 8.0),
        ))
    return devs


def _detect_vulkan_gpus() -> List[GPUDeviceInfo]:
    if not shutil.which("vulkaninfo"):
        return []
    try:
        out = subprocess.check_output(
            ["vulkaninfo", "--summary"],
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
    except Exception:
        return []
    devs: List[GPUDeviceInfo] = []
    for line in out.splitlines():
        s = line.strip()
        if not s.startswith("deviceName"):
            continue
        name = s.split("=", 1)[1].strip()
        low = name.lower()
        if "llvmpipe" in low or "lavapipe" in low:
            continue
        devs.append(GPUDeviceInfo(
            index=len(devs), vendor=_infer_vendor(name), backend="vulkan", name=f"{name} (Vulkan)",
            vram_gib=8.0, compute_cap="vulkan", needs_fp32_safe_mode=True,
        ))
    return devs


def detect_gpus(audiocpp_bin: str = "") -> List[GPUDeviceInfo]:
    devices: List[GPUDeviceInfo] = []
    seen: set[Tuple[str, int]] = set()

    def _add(dev: GPUDeviceInfo) -> None:
        key = (dev.backend, dev.index)
        if key not in seen:
            seen.add(key)
            devices.append(dev)

    for d in _detect_audiocpp_devices(audiocpp_bin):
        _add(d)

    try:
        import torch  # type: ignore
        is_rocm = bool(getattr(torch.version, "hip", None))
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                _add(GPUDeviceInfo(
                    index=i, vendor="amd" if is_rocm else "nvidia",
                    backend="rocm" if is_rocm else "cuda", name=p.name,
                    vram_gib=round(p.total_memory / (1024 ** 3), 2),
                    compute_cap=f"{p.major}.{p.minor}",
                    needs_fp32_safe_mode=(not is_rocm and p.major < 8),
                ))
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            for i in range(torch.xpu.device_count()):
                p = torch.xpu.get_device_properties(i)
                _add(GPUDeviceInfo(
                    index=i, vendor="intel", backend="xpu",
                    name=getattr(p, "name", f"Intel XPU #{i}"),
                    vram_gib=round(getattr(p, "total_memory", 8 * 1024 ** 3) / (1024 ** 3), 2),
                    compute_cap="xpu",
                ))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            total_ram, _ = get_system_ram_gib()
            _add(GPUDeviceInfo(
                index=0, vendor="apple", backend="mps",
                name="Apple Silicon (MPS)", vram_gib=round(total_ram * 0.75, 2), compute_cap="metal",
            ))
    except Exception:
        pass

    nvidia_devs = _detect_nvidia_smi()
    nvidia_by_idx = {d.index: d for d in nvidia_devs}
    for d in devices:
        if d.backend == "cuda" and d.index in nvidia_by_idx:
            nv = nvidia_by_idx[d.index]
            if nv.compute_cap:
                d.compute_cap = nv.compute_cap
                d.needs_fp32_safe_mode = nv.needs_fp32_safe_mode
            elif nv.needs_fp32_safe_mode:
                d.needs_fp32_safe_mode = True
    if not any(d.backend == "cuda" for d in devices):
        for d in nvidia_devs:
            _add(d)
    if not any(d.backend == "vulkan" for d in devices):
        for d in _detect_vulkan_gpus():
            _add(d)

    # Always expose CPU as a first-class selectable backend (even when GPUs exist)
    cpu_cores = os.cpu_count() or 4
    _add(GPUDeviceInfo(
        index=0, vendor="cpu", backend="cpu",
        name=f"CPU Only ({platform.processor() or platform.machine()}, {cpu_cores}T)",
        vram_gib=0.0, compute_cap="cpu", needs_fp32_safe_mode=True,
    ))
    return devices


def build_runtime_plan(
    device: GPUDeviceInfo,
    model_format: str = "gguf_q2k_mix",
    backend_override: str = "Auto",
    vram_cap_gib: Optional[float] = None,
    memory_mode: str = "auto",
    ram_override_gib: Optional[Tuple[float, float]] = None,
) -> RuntimePlan:
    """Compute realistic VRAM/offload/SSD-cache/CPU placement from measured format byte budgets."""
    total_ram, avail_ram = ram_override_gib if ram_override_gib is not None else get_system_ram_gib()
    vram_save_active = False
    if vram_cap_gib is not None and float(vram_cap_gib) > 0.0:
        vram = min(device.vram_gib, float(vram_cap_gib)) if device.vram_gib > 0.0 else float(vram_cap_gib)
    elif memory_mode == "vram_save" and device.backend != "cpu":
        vram = compute_vram_save_cap_gib(device.vram_gib)
        vram_save_active = (vram < device.vram_gib - 0.05)
    else:
        vram = device.vram_gib
    spec = FORMAT_SPECS.get(model_format, FORMAT_SPECS["gguf_q2k_mix"])
    backend = "audiocpp" if backend_override == "Auto" else backend_override

    os_reserve = 0.85 if vram <= 12.5 else (1.10 if vram <= 17.0 else 1.50)
    usable = max(0.0, vram - os_reserve)
    full_need = spec["total_gib"] + spec["kv_ws_gib"]

    notes: List[str] = []
    if vram_save_active:
        notes.append(f"VRAM 절약 모드 활성 (상한 {vram:.1f} GiB / 장치 {device.vram_gib:.1f} GiB · 타 앱/LLM 공존 최적화)")
    elif vram_cap_gib is not None and float(vram_cap_gib) > 0.0 and device.backend != "cpu":
        notes.append(f"수동 VRAM 상한 적용 ({vram:.1f} GiB)")
    moe_disk_experts = False
    moe_disk_cache_slots = 32
    moe_pin_experts = True
    fp32_safe_mode = bool(device.needs_fp32_safe_mode)
    logical_cpus = os.cpu_count() or 8
    cpu_threads = max(1, min(16, logical_cpus // 2 if logical_cpus >= 8 else logical_cpus))

    def _compute_hybrid(target_usable: float, min_cpu_layers: int = 0) -> Tuple[int, int, float, float]:
        avail_exp = max(0.0, target_usable - spec["fixed_gib"] - spec["kv_ws_gib"])
        gpu_frac = min(1.0, avail_exp / max(spec["experts_gib"], 1e-6))
        g_layers = max(0, min(40 - min_cpu_layers, int(gpu_frac * 40)))
        c_layers = 40 - g_layers
        gpu_est = spec["fixed_gib"] + spec["kv_ws_gib"] + spec["experts_gib"] * (g_layers / 40.0)
        ram_offload = spec["experts_gib"] * (c_layers / 40.0)
        return g_layers, c_layers, gpu_est, ram_offload

    if device.backend == "cpu":
        cpu_layers = 0
        est_gpu = 0.0
        if memory_mode.startswith("ssd_cache_") or (
            memory_mode in ("auto", "t4_safe") and spec["experts_gib"] > 0 and (total_ram <= 20.0 or avail_ram < spec["total_gib"] + 1.5)
        ):
            slots = int(memory_mode.rsplit("_", 1)[1]) if memory_mode.startswith("ssd_cache_") else (16 if avail_ram < 8.5 else 32)
            preset = f"CPU + SSD Expert Cache ({slots} slots)"
            moe_disk_experts = True
            moe_disk_cache_slots = slots
            moe_pin_experts = False
            notes.append(f"CPU 전용 + SSD 전문가 캐시({slots}슬롯, threads={cpu_threads}) · 저메모리 안전 실행")
        else:
            preset = "CPU Only"
            notes.append(f"CPU 전용 실행 (RAM mmap 상주, threads={cpu_threads}, 예상 RAM ~{spec['total_gib'] + 1.5:.1f} GiB)")
    elif memory_mode.startswith("ssd_cache_"):
        slots = int(memory_mode.rsplit("_", 1)[1])
        preset = f"SSD Expert Cache ({slots} slots)"
        cpu_layers = 0
        moe_disk_experts = True
        moe_disk_cache_slots = slots
        moe_pin_experts = False
        est_gpu = min(max(usable, 2.0), spec["fixed_gib"] + spec["kv_ws_gib"] + 1.5)
        notes.append(f"SSD 전문가 캐시 활성화 (슬롯 {slots}개, pin=false · 16 GB 노트북/저VRAM 최적화)")
    elif memory_mode == "t4_safe" and spec["experts_gib"] > 0:
        # Colab T4 (15.0 GiB VRAM, Turing sm_75, 12.7 GiB RAM) safe budget:
        # Live-verified on 28s 900-token + voice-ref script: 5 CPU expert layers (~1.12 GiB RAM) keeps delta VRAM <= 13.8 GiB!
        fp32_safe_mode = True
        t4_usable = min(max(0.0, vram - 1.65), 13.35)
        min_cpu = 5 if (vram <= 16.5 and full_need > t4_usable) else 0
        gpu_layers, cpu_layers, est_gpu, ram_offload = _compute_hybrid(t4_usable, min_cpu_layers=min_cpu)
        if ram_offload > max(1.0, avail_ram - 2.2):
            slots = 32 if avail_ram >= 8.5 else 16
            preset = f"SSD Expert Cache ({slots} slots)"
            cpu_layers = 0
            moe_disk_experts = True
            moe_disk_cache_slots = slots
            moe_pin_experts = False
            est_gpu = min(max(t4_usable, 2.0), spec["fixed_gib"] + spec["kv_ws_gib"] + 1.5)
            notes.append(
                f"Colab T4 안전 모드: 오프로드({ram_offload:.1f} GiB)가 가용 RAM({avail_ram:.1f} GiB)을 초과하여 "
                f"SSD 전문가 캐시({slots}슬롯)로 자동 전환"
            )
        elif cpu_layers == 0:
            preset = "Full VRAM"
            notes.append(f"T4 안전 모드 · 전원 VRAM 상주 (예상 {est_gpu:.2f} GiB, FP32 코덱 누적 강제)")
        else:
            preset = "Colab T4 Safe" if gpu_layers >= 12 else "Low VRAM"
            notes.append(
                f"Colab T4 안전 모드: GPU {gpu_layers}층 / CPU {cpu_layers}층 "
                f"(예상 VRAM {est_gpu:.2f} GiB · RAM 오프로드 {ram_offload:.2f} GiB · 20초 장문 OOM 방지)"
            )
    elif memory_mode == "full_vram" or usable >= full_need or spec["experts_gib"] == 0.0:
        preset = "Full VRAM"
        cpu_layers = 0
        est_gpu = full_need
        notes.append(f"전원 VRAM 상주 (예상 {est_gpu:.2f} GiB)")
    else:
        gpu_layers, cpu_layers, est_gpu, ram_offload = _compute_hybrid(usable)
        # Integrated/Vulkan GPUs share host RAM; discrete GPUs only need RAM for the CPU-offloaded expert layers
        shared_mem_pressure = (device.backend == "vulkan") and (total_ram <= 20.0 or avail_ram < spec["total_gib"])
        discrete_ram_pressure = (device.backend != "vulkan") and (ram_offload > max(1.0, avail_ram - 2.5))
        if shared_mem_pressure or discrete_ram_pressure:
            slots = 16 if avail_ram < 8.5 else 32
            preset = f"SSD Expert Cache ({slots} slots)"
            cpu_layers = 0
            moe_disk_experts = True
            moe_disk_cache_slots = slots
            moe_pin_experts = False
            est_gpu = min(max(usable, 2.0), spec["fixed_gib"] + spec["kv_ws_gib"] + 1.2)
            notes.append(f"자동 저메모리 보호 (RAM {total_ram:.1f} GiB): SSD 전문가 캐시({slots}슬롯) 적용")
        else:
            preset = "Hybrid Offload" if gpu_layers >= 12 else "Low VRAM"
            notes.append(
                f"MoE 오프로드: GPU {gpu_layers}층 / CPU {cpu_layers}층 "
                f"(예상 VRAM {est_gpu:.2f} GiB · RAM 오프로드 {ram_offload:.2f} GiB)"
            )

    if device.backend == "vulkan":
        notes.append("Vulkan 모드: Drama 3 FP32 코덱 누적 자동 활성화")
    elif fp32_safe_mode and device.backend == "cuda":
        notes.append("CUDA Turing/Pre-Ampere 안전 모드: Drama 3 FP32 코덱 누적 자동 활성화")
    if spec["experts_gib"] > 0 and avail_ram < 10.0 and vram < spec["total_gib"]:
        notes.append(
            f"⚠ 현재 가용 RAM {avail_ram:.1f} GiB: 35B Drama 3는 SSD 스래싱으로 매우 느릴 수 있습니다 "
            "(가용 5 GiB 미만 환경은 Irodori-TTS / Kokoro / Qwen3-TTS 등 경량 모델 권장)"
        )

    return RuntimePlan(
        preset=preset,
        backend=backend,
        model_format=model_format,
        device_label=f"[{device.vendor.upper()}/{device.backend}] {device.name} ({vram:.1f} GiB)",
        vram_gib=round(vram, 2),
        host_ram_gib=round(total_ram, 1),
        est_gpu_vram_gib=round(est_gpu, 2),
        est_cpu_expert_layers=cpu_layers,
        fp32_safe_mode=fp32_safe_mode,
        notes=notes,
        moe_disk_experts=moe_disk_experts,
        moe_disk_cache_slots=moe_disk_cache_slots,
        moe_pin_experts=moe_pin_experts,
        cpu_threads=cpu_threads,
    )


def device_choices(devices: List[GPUDeviceInfo]) -> List[str]:
    return [f"{i}: [{d.vendor.upper()}/{d.backend}] {d.name} ({d.vram_gib:.1f} GiB)" for i, d in enumerate(devices)]
