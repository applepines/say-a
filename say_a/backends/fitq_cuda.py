# Copyright 2026 Say-A Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Say-A FITQ v3.0 Native CUDA C++ Driver Launcher (Zero PyTorch C++ ABI dependency!).

Compiles `fitq_cuda_kernels.cu` once via `nvcc --fatbin` into a hash-keyed cache and loads
kernel functions directly through `libcuda.so.1` (`cuModuleLoadData` + `cuLaunchKernel`) on
PyTorch's active CUDA stream (100% CUDA-Graph-capture safe, zero PyTorch/CUDA version clash!).
Gracefully disables itself when `nvcc` / NVIDIA CUDA is absent (falling back to Pure Triton).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

_CU_SRC_PATH = Path(__file__).resolve().with_name("fitq_cuda_kernels.cu")
_LIBCUDA: Optional[ctypes.CDLL] = None
_FATBIN_CACHE: Dict[Tuple[int, int], Optional[bytes]] = {}
_MOD_CACHE: Dict[int, Tuple[ctypes.c_void_p, Dict[str, ctypes.c_void_p]]] = {}

_KERNELS_COMMON = (
    "fitq_splitk_epilogue_cuda",
    "fitq_gemv_2lane_t3p5_m1",
    "fitq_gemv_2lane_t3p5_m2",
    "fitq_gemv_2lane_t3p5_m4",
    "fitq_gemv_2lane_t2_m1",
    "fitq_gemv_2lane_t2_m2",
    "fitq_gemv_2lane_t2_m4",
    "fitq_moe_2lane_t3p5",
    "fitq_moe_2lane_t2",
)
_KERNELS_SM80 = (
    "fitq_mmq_t3p5_n1",
    "fitq_mmq_t3p5_n2",
    "fitq_mmq_t3p5_n4",
    "fitq_mmq_t2_n1",
    "fitq_mmq_t2_n2",
    "fitq_mmq_t2_n4",
    "fitq_moe_sort_tiles_256",
    "fitq_moe_grouped_gu_t3p5",
    "fitq_moe_grouped_dn_t3p5",
    "fitq_moe_grouped_gu_t2",
    "fitq_moe_grouped_dn_t2",
)


def _load_libcuda() -> Optional[ctypes.CDLL]:
    global _LIBCUDA
    if _LIBCUDA is not None:
        return _LIBCUDA
    for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            lib = ctypes.CDLL(name)
            lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            lib.cuModuleLoadData.restype = ctypes.c_int
            lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
            lib.cuModuleGetFunction.restype = ctypes.c_int
            lib.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
            ]
            lib.cuLaunchKernel.restype = ctypes.c_int
            _LIBCUDA = lib
            return lib
        except OSError:
            continue
    return None


def _nvcc_bin() -> Optional[str]:
    env_nvcc = os.environ.get("SAY_A_NVCC", "").strip()
    if env_nvcc and os.path.isfile(env_nvcc):
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"):
        if os.path.isfile(cand):
            return cand
    return None


def _compile_or_load_fatbin(major: int, minor: int) -> Optional[bytes]:
    key = (major, minor)
    if key in _FATBIN_CACHE:
        return _FATBIN_CACHE[key]
    if not _CU_SRC_PATH.is_file():
        _FATBIN_CACHE[key] = None
        return None
    nvcc = _nvcc_bin()
    if not nvcc:
        _FATBIN_CACHE[key] = None
        return None

    src_bytes = _CU_SRC_PATH.read_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
    sm_num = major * 10 + minor
    native_sm = min(sm_num, 90)
    if native_sm not in (75, 80, 86, 87, 89, 90):
        native_sm = 80 if sm_num >= 80 else 75
    cache_dir = Path(os.environ.get("SAY_A_CUDA_CACHE_DIR", "")) if os.environ.get("SAY_A_CUDA_CACHE_DIR") else (Path(tempfile.gettempdir()) / "say_a_cuda_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    fatbin_path = cache_dir / f"fitq_v3_sm{native_sm}_{src_hash}.fatbin"

    if not fatbin_path.is_file():
        tmp_path = cache_dir / f"fitq_v3_sm{native_sm}_{src_hash}.{os.getpid()}.fatbin"
        cmd = [
            nvcc, "-O3", "--fatbin", "--use_fast_math", "-std=c++17",
            "-gencode", f"arch=compute_{native_sm},code=sm_{native_sm}",
            "-gencode", f"arch=compute_{native_sm},code=compute_{native_sm}",
            str(_CU_SRC_PATH), "-o", str(tmp_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            os.replace(tmp_path, fatbin_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            _FATBIN_CACHE[key] = None
            return None

    data = fatbin_path.read_bytes()
    _FATBIN_CACHE[key] = data
    return data


def _get_device_funcs(device) -> Optional[Dict[str, ctypes.c_void_p]]:
    if os.environ.get("FITQ_DISABLE_CUDA_CPP", "").strip().lower() in ("1", "true", "yes"):
        return None
    import torch
    if device.type != "cuda" or not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _MOD_CACHE.get(dev_idx)
    if cached is not None:
        return cached[1]

    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major * 10 + minor < 75:
        return None
    lib = _load_libcuda()
    if lib is None:
        return None
    fatbin = _compile_or_load_fatbin(major, minor)
    if fatbin is None:
        return None

    with torch.cuda.device(dev_idx):
        # Ensure primary CUDA context exists before cuModuleLoadData
        torch.empty((1,), device=device, dtype=torch.int8)
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(fatbin, len(fatbin))
        res = lib.cuModuleLoadData(ctypes.byref(mod), buf)
        if res != 0:
            return None
        funcs: Dict[str, ctypes.c_void_p] = {}
        names = list(_KERNELS_COMMON) + (list(_KERNELS_SM80) if major >= 8 else [])
        for fn_name in names:
            fn = ctypes.c_void_p()
            if lib.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name.encode("ascii")) == 0:
                funcs[fn_name] = fn
        _MOD_CACHE[dev_idx] = (mod, funcs)
        return funcs


def fitq_cuda_available(device) -> bool:
    return _get_device_funcs(device) is not None


def fitq_cuda_has_mmq(device) -> bool:
    funcs = _get_device_funcs(device)
    return funcs is not None and "fitq_mmq_t3p5_n1" in funcs


def _dtype_code(dt) -> int:
    import torch
    if dt == torch.bfloat16:
        return 0
    if dt == torch.float16:
        return 1
    return 2


def _launch(fn: ctypes.c_void_p, grid: Tuple[int, int, int], block: Tuple[int, int, int], stream: int, c_args) -> None:
    lib = _LIBCUDA
    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
    rc = lib.cuLaunchKernel(
        fn,
        int(grid[0]), int(grid[1]), int(grid[2]),
        int(block[0]), int(block[1]), int(block[2]),
        0, ctypes.c_void_p(stream), arr, None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed with CUDA error {rc}")


def _launch_splitk_epilogue(funcs, partials, amax, suma, s_eff, dummy_s, out, M, N, sk, is_t2, rot_out, dt_code, stream):
    c256 = 32347 if is_t2 else 5376
    epi_args = (
        ctypes.c_void_p(partials.data_ptr()),
        ctypes.c_void_p(amax.data_ptr()),
        ctypes.c_void_p(suma.data_ptr()),
        ctypes.c_void_p(s_eff.data_ptr()),
        ctypes.c_void_p(dummy_s.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(sk),
        ctypes.c_int(c256), ctypes.c_int(rot_out), ctypes.c_int(dt_code),
    )
    _launch(funcs["fitq_splitk_epilogue_cuda"], (N // 128, (M + 3) // 4, 1), (128, 1, 1), stream, epi_args)


def fitq_cuda_linear(
    aq,
    amax,
    suma,
    streams_bn128,
    s_eff,
    signs_out,
    code: str,
    N: int,
    K: int,
    rot_out: int,
    out_dtype,
    split_k_override: Optional[int] = None,
):
    """Run Exp 3 (M=1..4 8-warp 2-Lane GEMV) or Exp 2A (M>=5 8-warp FITQ-MMQ) via native CUDA C++."""
    import torch
    dev = aq.device
    funcs = _get_device_funcs(dev)
    if funcs is None:
        return None

    M = int(aq.shape[0])
    is_t2 = code == "t2"
    out = torch.empty((M, N), device=dev, dtype=out_dtype)
    dummy_s = signs_out if signs_out is not None else s_eff
    dt_code = _dtype_code(out_dtype)
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    sm_cnt = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    n_blocks = N // 128

    # Path A: Exp 3 (M = 1..3, or Turing sm_75 M <= 4) — 4-Warp Zero-Shuffle __ldg GEMV + Lock-Free Split-K!
    has_mmq = "fitq_mmq_t3p5_n1" in funcs and (K % 32 == 0)
    if (M <= 3) or (not has_mmq):
        if M > 4:
            return None
        k_tiles = K // 16
        if split_k_override is not None:
            sk = int(split_k_override)
        else:
            sk = 1
            target_ctas = max(256, min(2048, sm_cnt * 14))
            for cand in (16, 8, 4, 2):
                if n_blocks * cand <= target_ctas and k_tiles >= cand * 8 and (k_tiles % cand == 0):
                    sk = cand
                    break

        m_tag = "m1" if M == 1 else ("m2" if M == 2 else "m4")
        fn = funcs[f"fitq_gemv_2lane_{'t2' if is_t2 else 't3p5'}_{m_tag}"]
        dst = torch.empty((sk, M, N), device=dev, dtype=torch.int32) if sk > 1 else out
        c_args = (
            ctypes.c_void_p(aq.data_ptr()),
            ctypes.c_void_p(amax.data_ptr()),
            ctypes.c_void_p(suma.data_ptr()),
            ctypes.c_void_p(streams_bn128.data_ptr()),
            ctypes.c_void_p(s_eff.data_ptr()),
            ctypes.c_void_p(dummy_s.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
            ctypes.c_int(sk), ctypes.c_int(rot_out), ctypes.c_int(dt_code),
        )
        _launch(fn, (n_blocks, sk, 1), (128, 1, 1), stream, c_args)
        if sk > 1:
            _launch_splitk_epilogue(funcs, dst, amax, suma, s_eff, dummy_s, out, M, N, sk, is_t2, rot_out, dt_code, stream)
        return out

    # Path B: Exp 2A (M >= 5, sm_80+) — 8-Warp 3-Stage cp.async Branchless FITQ-MMQ!
    if M <= 8:
        n_steps, bm_tile = 1, 8
    elif M <= 16:
        n_steps, bm_tile = 2, 16
    else:
        n_steps, bm_tile = 4, 32
    grid_m = (M + bm_tile - 1) // bm_tile
    k_pairs = K // 32

    if split_k_override is not None:
        sk = int(split_k_override)
    else:
        sk = 1
        target_ctas = max(256, min(1024, sm_cnt * 8))
        for cand in (16, 8, 4, 2):
            if n_blocks * grid_m * cand <= target_ctas and k_pairs >= cand * 4 and (k_pairs % cand == 0):
                sk = cand
                break

    fn = funcs[f"fitq_mmq_{'t2' if is_t2 else 't3p5'}_n{n_steps}"]
    dst = torch.empty((sk, M, N), device=dev, dtype=torch.int32) if sk > 1 else out
    c_args = (
        ctypes.c_void_p(aq.data_ptr()),
        ctypes.c_void_p(amax.data_ptr()),
        ctypes.c_void_p(suma.data_ptr()),
        ctypes.c_void_p(streams_bn128.data_ptr()),
        ctypes.c_void_p(s_eff.data_ptr()),
        ctypes.c_void_p(dummy_s.data_ptr()),
        ctypes.c_void_p(dst.data_ptr()),
        ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
        ctypes.c_int(sk), ctypes.c_int(rot_out), ctypes.c_int(dt_code),
    )
    _launch(fn, (n_blocks, sk, grid_m), (256, 1, 1), stream, c_args)
    if sk > 1:
        _launch_splitk_epilogue(funcs, dst, amax, suma, s_eff, dummy_s, out, M, N, sk, is_t2, rot_out, dt_code, stream)
    return out


def fitq_cuda_moe_2lane(
    aq, amax, suma, eid, streams, seff, sout, out,
    code: str, P: int, N: int, K: int, x_broadcast: bool, split_k: int, rot_out: int,
) -> bool:
    """Exp 3 MoE 8-warp 2-Lane-Per-Row __ldg + shf.r.wrap kernel for T = 1..4."""
    import torch
    dev = aq.device
    funcs = _get_device_funcs(dev)
    if funcs is None:
        return False
    fn = funcs["fitq_moe_2lane_t2" if code == "t2" else "fitq_moe_2lane_t3p5"]
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    c_args = (
        ctypes.c_void_p(aq.data_ptr()),
        ctypes.c_void_p(amax.data_ptr()),
        ctypes.c_void_p(suma.data_ptr()),
        ctypes.c_void_p(eid.data_ptr()),
        ctypes.c_void_p(streams.data_ptr()),
        ctypes.c_void_p(seff.data_ptr()),
        ctypes.c_void_p(sout.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(P), ctypes.c_int(N), ctypes.c_int(K),
        ctypes.c_int(1 if x_broadcast else 0),
        ctypes.c_int(split_k), ctypes.c_int(rot_out),
    )
    _launch(fn, (N // 128, split_k, P), (256, 1, 1), stream, c_args)
    return True


def fitq_cuda_moe_sort_tiles(eids_r, top_k: int):
    """Exp 2B: 1-CTA CUDA-Graph-safe counting sort + tile descriptor builder (0 host sync!)."""
    import torch
    dev = eids_r.device
    funcs = _get_device_funcs(dev)
    if funcs is None or "fitq_moe_sort_tiles_256" not in funcs:
        return None
    P_r = int(eids_r.numel())
    sorted_tok_idx = torch.empty((P_r,), device=dev, dtype=torch.int32)
    sorted_pair_idx = torch.empty((P_r,), device=dev, dtype=torch.int32)
    sorted_eid = torch.empty((P_r,), device=dev, dtype=torch.int64)
    tile_eid = torch.empty((P_r,), device=dev, dtype=torch.int32)
    tile_start = torch.empty((P_r,), device=dev, dtype=torch.int32)
    tile_len = torch.empty((P_r,), device=dev, dtype=torch.int32)
    num_tiles = torch.empty((1,), device=dev, dtype=torch.int32)
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    c_args = (
        ctypes.c_void_p(eids_r.data_ptr()),
        ctypes.c_void_p(sorted_tok_idx.data_ptr()),
        ctypes.c_void_p(sorted_pair_idx.data_ptr()),
        ctypes.c_void_p(sorted_eid.data_ptr()),
        ctypes.c_void_p(tile_eid.data_ptr()),
        ctypes.c_void_p(tile_start.data_ptr()),
        ctypes.c_void_p(tile_len.data_ptr()),
        ctypes.c_void_p(num_tiles.data_ptr()),
        ctypes.c_int(P_r), ctypes.c_int(top_k),
    )
    _launch(funcs["fitq_moe_sort_tiles_256"], (1, 1, 1), (256, 1, 1), stream, c_args)
    return sorted_tok_idx, sorted_pair_idx, sorted_eid, tile_eid, tile_start, tile_len, num_tiles


def fitq_cuda_moe_grouped_mmq(
    aq, amax, suma, idx, tile_eid, tile_start, tile_len, num_tiles,
    streams, seff, sout, out,
    code: str, N: int, K: int, rot_out: int, is_gate_up: bool, max_grid_tiles: int = 256,
) -> bool:
    """Exp 2B: Persistent 8-Warp Token-Sorted Grouped FITQ-MMQ."""
    import torch
    dev = aq.device
    funcs = _get_device_funcs(dev)
    if funcs is None or "fitq_moe_grouped_gu_t3p5" not in funcs:
        return False
    tag = f"fitq_moe_grouped_{'gu' if is_gate_up else 'dn'}_{'t2' if code == 't2' else 't3p5'}"
    fn = funcs[tag]
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    P_cap = int(tile_eid.numel())
    grid_tiles = min(P_cap, max_grid_tiles)
    c_args = (
        ctypes.c_void_p(aq.data_ptr()),
        ctypes.c_void_p(amax.data_ptr()),
        ctypes.c_void_p(suma.data_ptr()),
        ctypes.c_void_p(idx.data_ptr()),
        ctypes.c_void_p(tile_eid.data_ptr()),
        ctypes.c_void_p(tile_start.data_ptr()),
        ctypes.c_void_p(tile_len.data_ptr()),
        ctypes.c_void_p(num_tiles.data_ptr()),
        ctypes.c_void_p(streams.data_ptr()),
        ctypes.c_void_p(seff.data_ptr()),
        ctypes.c_void_p(sout.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(rot_out),
    )
    _launch(fn, (N // 128, grid_tiles, 1), (128, 1, 1), stream, c_args)
    return True
