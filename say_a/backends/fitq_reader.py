# SPDX-License-Identifier: Apache-2.0
"""Standalone pure-Python + NumPy FITQ 1.0 binary container reader for Say-A.

Implements the public FITQ 1.0 binary container specification directly (zero
external `fitq` repository dependency, zero PyTorch top-level import, zero
private `_raw`/`_fp16` hooks):
  - 16-byte prefix: magic `b"FITQ"` + container version `u32` (1) + header len `u64`
  - 64-byte aligned JSON header with optional SHA-256 header signature verification
  - Zero-copy `numpy.memmap` payload part views
  - Vectorized sign bit unpacking, exact dtype views (including BF16), and
    fp64 Walsh-Hadamard (FWHT) row unrotation for sliced `lm_head.weight`
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

FITQ_MAGIC = b"FITQ"
FITQ_VERSION = 1

_DEC = json.JSONDecoder()


def _align64(n: int) -> int:
    return (n + 63) // 64 * 64


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _object_spans(s: str, i: int) -> Dict[str, Tuple[int, int]]:
    if s[i] != "{":
        raise ValueError("JSON object expected")
    out: Dict[str, Tuple[int, int]] = {}
    i = _ws(s, i + 1)
    if s[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(s, i)
        i = _ws(s, i)
        if s[i] != ":":
            raise ValueError("':' expected in JSON object")
        a = _ws(s, i + 1)
        _, b = _DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = _ws(s, b)
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise ValueError("',' or '}' expected in JSON object")
        i = _ws(s, i + 1)


def _verify_header_signature_10(header_text: bytes) -> Tuple[str, str]:
    """Verify FITQ 1.0 stored header signature (sha256 with meta.signature digits zeroed)."""
    s = header_text.decode("latin-1")
    top = _object_spans(s, _ws(s, 0))
    if "meta" not in top:
        raise ValueError("FITQ header missing 'meta'")
    meta_spans = _object_spans(s, top["meta"][0])
    if "signature" not in meta_spans:
        raise ValueError("FITQ meta missing 'signature'")
    a, b = meta_spans["signature"]
    # Strip quotes around the 64-hex string
    sig_val = json.loads(s[a:b])
    if not isinstance(sig_val, str) or len(sig_val) != 64:
        raise ValueError(f"Invalid FITQ meta.signature: {sig_val!r}")
    zeroed = header_text[: a + 1] + (b"0" * 64) + header_text[b - 1 :]
    computed = hashlib.sha256(zeroed).hexdigest()
    return sig_val, computed


def _f8_e4m3_lut() -> np.ndarray:
    out = np.empty(256, dtype=np.float32)
    for v in range(256):
        sgn = -1.0 if (v & 0x80) else 1.0
        exp = (v >> 3) & 0x0F
        man = v & 0x07
        if exp == 15 and man == 7:
            out[v] = np.nan
        elif exp == 0:
            out[v] = sgn * man * (2.0 ** -9)
        else:
            out[v] = sgn * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return out


_F8_E4M3_LUT = _f8_e4m3_lut()

_EXACT_NP_DTYPE: Dict[str, str] = {
    "BOOL": "u1",
    "U8": "u1",
    "I8": "i1",
    "U16": "<u2",
    "I16": "<i2",
    "U32": "<u4",
    "I32": "<i4",
    "U64": "<u8",
    "I64": "<i8",
    "F16": "<f2",
    "BF16": "<u2",
    "F32": "<f4",
    "F64": "<f8",
    "F8_E4M3": "u1",
}


def unpack_sign_bits_pm1(raw_u8: np.ndarray, n: int) -> np.ndarray:
    """Unpack little-endian packed sign bits -> int8 array of length n in {-1, +1}."""
    raw = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1)
    if n < 0 or n > raw.size * 8:
        raise ValueError(f"Invalid FITQ sign bit count n={n} for {raw.size} bytes")
    if n == 0:
        return np.empty((0,), dtype=np.int8)
    bits = np.unpackbits(raw, count=n, bitorder="little")
    return (1 - 2 * bits.astype(np.int8))


def fwht_last_axis_f64(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform along the last axis in float64."""
    if block <= 1:
        return x
    m, n = x.shape
    y = x.reshape(m, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(m, n // block, block // (2 * h), 2, h)
        a = y[:, :, :, 0, :]
        c = y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(float(block))


class StandaloneFitqFile:
    """Zero-dependency pure Apache-2.0 FITQ 1.0 binary file reader."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        verify_header: bool = True,
        drop_cache_on_close: bool = True,
    ) -> None:
        self._drop_cache_on_close = bool(drop_cache_on_close)
        p = Path(path)
        if p.is_dir():
            fitqs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix == ".fitq")
            if len(fitqs) != 1:
                raise FileNotFoundError(f"Expected 1 .fitq file in {p}, found {len(fitqs)}")
            p = fitqs[0]
        if not p.is_file():
            raise FileNotFoundError(f"FITQ file not found: {p}")

        self.path = p
        self.size = p.stat().st_size
        with open(p, "rb") as fh:
            pre = fh.read(16)
            if len(pre) < 16 or pre[:4] != FITQ_MAGIC:
                raise ValueError(f"Not a FITQ file (bad magic): {p}")
            (cver,) = struct.unpack("<I", pre[4:8])
            if cver != FITQ_VERSION:
                raise ValueError(f"Unsupported FITQ container version {cver} (expected {FITQ_VERSION})")
            (hlen,) = struct.unpack("<Q", pre[8:16])
            if (16 + hlen) % 64 != 0 or 16 + hlen > self.size:
                raise ValueError(f"Invalid FITQ header length {hlen} for file size {self.size}")
            raw_hdr = fh.read(hlen)

        hdr_text = raw_hdr.rstrip(b" ")
        if _align64(16 + len(hdr_text)) - 16 != hlen:
            raise ValueError("FITQ header padding is not minimal 64-byte aligned")

        hdr = json.loads(hdr_text.decode("utf-8"))
        if hdr.get("format") != "FITQ" or hdr.get("version") != 1:
            raise ValueError(f"Unsupported FITQ header format/version: {hdr.get('format')}/{hdr.get('version')}")

        self.meta: Dict[str, Any] = hdr["meta"]
        self.tensors: Dict[str, Dict[str, Any]] = hdr["tensors"]
        if verify_header and self.meta.get("snapshot", "1.0") == "1.0" and "signature" in self.meta:
            stored_sig, comp_sig = _verify_header_signature_10(hdr_text)
            if stored_sig != comp_sig:
                raise ValueError(f"FITQ 1.0 header signature mismatch: stored={stored_sig} != computed={comp_sig}")

        self.payload_offset = 16 + hlen
        self._fd: Optional[int] = None
        try:
            self._fd = os.open(p, os.O_RDONLY)
        except Exception:
            self._fd = None
        self._mm: Optional[np.memmap] = np.memmap(p, dtype=np.uint8, mode="r")
        if hasattr(self._mm, "_mmap") and hasattr(mmap, "MADV_SEQUENTIAL"):
            try:
                self._mm._mmap.madvise(mmap.MADV_SEQUENTIAL)
            except Exception:
                pass
        self._payload = self._mm[self.payload_offset :]

    def drop_page_cache(self, *, drop_os_cache: bool = False) -> None:
        """Release mapped process pages (MADV_DONTNEED) and optionally advise OS page cache release.

        Prevents 19+ GiB of dead read-once checkpoint pages from inflating process VmHWM or
        causing host memory pressure/compression against active repacked expert arrays.
        """
        mm = getattr(self, "_mm", None)
        if mm is not None and hasattr(mm, "_mmap") and hasattr(mmap, "MADV_DONTNEED"):
            try:
                mm._mmap.madvise(mmap.MADV_DONTNEED)
            except Exception:
                pass
        if drop_os_cache and self._fd is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass

    def release_consumed_range(self, payload_offset: int, length: int, *, drop_os_cache: bool = False) -> None:
        """Advise release of a completed byte range [payload_offset, payload_offset + length)."""
        if length <= 0:
            return
        try:
            ps = os.sysconf("SC_PAGE_SIZE")
        except Exception:
            ps = 4096
        abs_start = self.payload_offset + int(payload_offset)
        abs_end = min(self.size, abs_start + int(length))
        aligned_start = (abs_start + ps - 1) // ps * ps
        aligned_end = abs_end // ps * ps
        if aligned_end <= aligned_start:
            return
        aligned_len = aligned_end - aligned_start
        mm = getattr(self, "_mm", None)
        if mm is not None and hasattr(mm, "_mmap") and hasattr(mmap, "MADV_DONTNEED"):
            try:
                mm._mmap.madvise(mmap.MADV_DONTNEED, aligned_start, aligned_len)
            except Exception:
                pass
        if drop_os_cache and self._fd is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self._fd, aligned_start, aligned_len, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass

    def close(self) -> None:
        if self._drop_cache_on_close:
            self.drop_page_cache(drop_os_cache=True)
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm._mmap.close()
            except Exception:
                pass
            self._mm = None
            self._payload = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None

    def __enter__(self) -> "StandaloneFitqFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def entry(self, name: str) -> Dict[str, Any]:
        return self.tensors[name]

    def part_bytes(self, name: str, part: str) -> np.ndarray:
        """Return a zero-copy 1D uint8 NumPy view of the named tensor part."""
        if self._payload is None:
            raise RuntimeError("StandaloneFitqFile is closed")
        off, length = self.tensors[name]["parts"][part]
        return self._payload[off : off + length]

    def part_i32(self, name: str, part: str, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        arr = self.part_bytes(name, part).view("<i4")
        return arr.reshape(shape) if shape is not None else arr

    def part_f16(self, name: str, part: str) -> np.ndarray:
        return self.part_bytes(name, part).view("<f2")

    def part_u8(self, name: str, part: str = "u8", shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        arr = self.part_bytes(name, part)
        if shape is not None:
            return arr.reshape(shape)
        if part == "u8" and "shape" in self.tensors[name]:
            return arr.reshape(tuple(self.tensors[name]["shape"]))
        return arr

    def signs_pm1(self, sign_name: str) -> np.ndarray:
        """Return int8 {-1, +1} array for a `kind == 'signs'` record."""
        rec = self.tensors[sign_name]
        return unpack_sign_bits_pm1(self.part_bytes(sign_name, "bits"), int(rec["n"]))

    def unpack_out_signs_pm1(self, tensor_name: str, n: int) -> np.ndarray:
        return unpack_sign_bits_pm1(self.part_bytes(tensor_name, "out_signs"), n)

    def exact_torch(self, name: str, device=None, dtype=None):
        """Load a `kind == 'exact'` tensor directly into a PyTorch tensor (BF16-lossless)."""
        import torch

        rec = self.tensors[name]
        if rec["kind"] != "exact":
            raise ValueError(f"Tensor {name!r} has kind={rec['kind']!r}, expected 'exact'")
        dt = str(rec["dtype"])
        shape = tuple(int(x) for x in rec["shape"])
        raw = self.part_bytes(name, "data")
        if dt == "BF16":
            u16 = np.array(raw.view("<u2").reshape(shape), copy=True)
            t = torch.from_numpy(u16).view(torch.bfloat16)
        elif dt == "F8_E4M3":
            f32 = _F8_E4M3_LUT[raw].reshape(shape).copy()
            t = torch.from_numpy(f32)
        else:
            np_dt = _EXACT_NP_DTYPE[dt]
            arr = np.array(raw.view(np_dt).reshape(shape), copy=True)
            t = torch.from_numpy(arr)
        if device is not None or dtype is not None:
            t = t.to(device=device, dtype=dtype)
        return t

    def dequant_plain8_rows(self, name: str, row_indices: Sequence[int]) -> np.ndarray:
        """Dequantize and input-unrotate selected rows of a `plain8` matrix -> float32 [len(rows), K]."""
        rec = self.tensors[name]
        if rec["kind"] != "plain8":
            raise ValueError(f"Expected plain8 for {name!r}, got {rec['kind']!r}")
        idx = np.asarray(list(row_indices), dtype=np.int64)
        u8_sub = np.array(self.part_u8(name, "u8")[idx], dtype=np.float64)
        sr_sub = np.array(self.part_f16(name, "s_row")[idx], dtype=np.float64)
        w = (u8_sub - 128.0) * sr_sub[:, None]
        rot_in = int(rec.get("rot_in", 1))
        if rot_in > 1:
            w = fwht_last_axis_f64(w, rot_in)
        sign_in_key = rec.get("sign_in")
        if sign_in_key is not None:
            w *= self.signs_pm1(sign_in_key).astype(np.float64)[None, :]
        rot_out = int(rec.get("rot_out", 1))
        if rot_out > 1:
            raise ValueError(f"Row slicing not supported when rot_out={rot_out} > 1 for {name!r}")
        return w.astype(np.float32)

    def summarize_drama3_layout(self, num_layers: int) -> Dict[str, Any]:
        """Accurately inspect ALL layers' non-MoE linear bytes and shared-expert fusion compatibility."""
        non_moe_linear_bytes = 0
        w8_linear_count = 0
        packed_linear_count = 0
        shared_w8_layers = 0
        shared_packed_layers = 0
        for name, rec in self.tensors.items():
            if not name.startswith("model.language_model.layers."):
                continue
            if ".mlp.experts." in name:
                continue
            role = rec.get("role", "")
            kind = rec.get("kind", "")
            if role in ("linear_attn", "attn", "shared") and kind in ("packed", "plain8", "exact"):
                for _p, (_off, length) in rec.get("parts", {}).items():
                    non_moe_linear_bytes += int(length)
                if kind in ("plain8", "exact"):
                    w8_linear_count += 1
                else:
                    packed_linear_count += 1

        for li in range(num_layers):
            sg = self.tensors.get(f"model.language_model.layers.{li}.mlp.shared_expert.gate_proj.weight", {})
            su = self.tensors.get(f"model.language_model.layers.{li}.mlp.shared_expert.up_proj.weight", {})
            sd = self.tensors.get(f"model.language_model.layers.{li}.mlp.shared_expert.down_proj.weight", {})
            if all(e.get("kind") in ("plain8", "exact") for e in (sg, su, sd)):
                shared_w8_layers += 1
            elif all(e.get("kind") == "packed" for e in (sg, su, sd)):
                shared_packed_layers += 1

        e0 = self.tensors.get("model.language_model.layers.0.mlp.experts.0.gate_up", {})
        emb_e = self.tensors.get("model.language_model.embed_tokens.weight", {})
        return {
            "primary_code": str(e0.get("code", "t3p5")),
            "emb_is_int8": emb_e.get("kind") == "int8row",
            "non_moe_linear_gib": non_moe_linear_bytes / (1024 ** 3),
            "w8_linear_count": w8_linear_count,
            "packed_linear_count": packed_linear_count,
            "shared_fused": (shared_packed_layers == num_layers and shared_w8_layers == 0),
            "shared_w8_layers": shared_w8_layers,
        }
