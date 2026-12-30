"""MessagePack codec with ormsgpack -> msgpack -> zero-dep stdlib fallback."""
from __future__ import annotations

import struct
from typing import Any, Dict, Optional, Tuple


def _pure_pack(obj: Any, out: bytearray) -> None:
    if obj is None:
        out.append(0xC0)
    elif obj is False:
        out.append(0xC2)
    elif obj is True:
        out.append(0xC3)
    elif isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            out.append(obj)
        elif -32 <= obj < 0:
            out.append(obj & 0xFF)
        elif 0 <= obj <= 0xFF:
            out.extend(struct.pack(">BB", 0xCC, obj))
        elif 0 <= obj <= 0xFFFF:
            out.extend(struct.pack(">BH", 0xCD, obj))
        elif 0 <= obj <= 0xFFFFFFFF:
            out.extend(struct.pack(">BI", 0xCE, obj))
        elif obj >= 0:
            out.extend(struct.pack(">BQ", 0xCF, obj))
        elif -128 <= obj < 0:
            out.extend(struct.pack(">Bb", 0xD0, obj))
        elif -32768 <= obj < 0:
            out.extend(struct.pack(">Bh", 0xD1, obj))
        elif -2147483648 <= obj < 0:
            out.extend(struct.pack(">Bi", 0xD2, obj))
        else:
            out.extend(struct.pack(">Bq", 0xD3, obj))
    elif isinstance(obj, float):
        out.extend(struct.pack(">Bd", 0xCB, obj))
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        n = len(b)
        if n <= 31:
            out.append(0xA0 | n)
        elif n <= 0xFF:
            out.extend(struct.pack(">BB", 0xD9, n))
        elif n <= 0xFFFF:
            out.extend(struct.pack(">BH", 0xDA, n))
        else:
            out.extend(struct.pack(">BI", 0xDB, n))
        out.extend(b)
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        b = bytes(obj)
        n = len(b)
        if n <= 0xFF:
            out.extend(struct.pack(">BB", 0xC4, n))
        elif n <= 0xFFFF:
            out.extend(struct.pack(">BH", 0xC5, n))
        else:
            out.extend(struct.pack(">BI", 0xC6, n))
        out.extend(b)
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            out.append(0x90 | n)
        elif n <= 0xFFFF:
            out.extend(struct.pack(">BH", 0xDC, n))
        else:
            out.extend(struct.pack(">BI", 0xDD, n))
        for item in obj:
            _pure_pack(item, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            out.append(0x80 | n)
        elif n <= 0xFFFF:
            out.extend(struct.pack(">BH", 0xDE, n))
        else:
            out.extend(struct.pack(">BI", 0xDF, n))
        for k, v in obj.items():
            _pure_pack(k, out)
            _pure_pack(v, out)
    else:
        raise TypeError(f"Unsupported msgpack type: {type(obj).__name__}")


MAX_MSGPACK_DEPTH = 64
MAX_MSGPACK_ITEMS = 100_000


def _need_bytes(buf: bytes, pos: int, n: int) -> None:
    if n < 0 or pos + n > len(buf):
        raise ValueError("Truncated msgpack payload")


def _pure_unpack_at(
    buf: bytes,
    pos: int,
    *,
    depth: int = 0,
    budget: Optional[list[int]] = None,
) -> Tuple[Any, int]:
    if depth > MAX_MSGPACK_DEPTH:
        raise ValueError("Msgpack nesting depth limit exceeded")
    if budget is None:
        budget = [MAX_MSGPACK_ITEMS]
    if budget[0] <= 0:
        raise ValueError("Msgpack item count limit exceeded")
    budget[0] -= 1
    if pos >= len(buf):
        raise ValueError("Truncated msgpack payload")
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        if n > budget[0]:
            raise ValueError("Msgpack item count limit exceeded")
        d: Dict[Any, Any] = {}
        for _ in range(n):
            k, pos = _pure_unpack_at(buf, pos, depth=depth + 1, budget=budget)
            v, pos = _pure_unpack_at(buf, pos, depth=depth + 1, budget=budget)
            d[k] = v
        return d, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        if n > budget[0]:
            raise ValueError("Msgpack item count limit exceeded")
        arr = []
        for _ in range(n):
            v, pos = _pure_unpack_at(buf, pos, depth=depth + 1, budget=budget)
            arr.append(v)
        return arr, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        _need_bytes(buf, pos, n)
        return buf[pos : pos + n].decode("utf-8"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        fmt, sz = {0xC4: (">B", 1), 0xC5: (">H", 2), 0xC6: (">I", 4)}[b]
        _need_bytes(buf, pos, sz)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        _need_bytes(buf, pos, n)
        return bytes(buf[pos : pos + n]), pos + n
    if b == 0xCA:
        _need_bytes(buf, pos, 4)
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        _need_bytes(buf, pos, 8)
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        fmt, sz = {
            0xCC: (">B", 1), 0xCD: (">H", 2), 0xCE: (">I", 4), 0xCF: (">Q", 8),
            0xD0: (">b", 1), 0xD1: (">h", 2), 0xD2: (">i", 4), 0xD3: (">q", 8),
        }[b]
        _need_bytes(buf, pos, sz)
        return struct.unpack_from(fmt, buf, pos)[0], pos + sz
    if b in (0xD9, 0xDA, 0xDB):
        fmt, sz = {0xD9: (">B", 1), 0xDA: (">H", 2), 0xDB: (">I", 4)}[b]
        _need_bytes(buf, pos, sz)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        _need_bytes(buf, pos, n)
        return buf[pos : pos + n].decode("utf-8"), pos + n
    if b in (0xDC, 0xDD):
        fmt, sz = {0xDC: (">H", 2), 0xDD: (">I", 4)}[b]
        _need_bytes(buf, pos, sz)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        if n > budget[0]:
            raise ValueError("Msgpack item count limit exceeded")
        arr = []
        for _ in range(n):
            v, pos = _pure_unpack_at(buf, pos, depth=depth + 1, budget=budget)
            arr.append(v)
        return arr, pos
    if b in (0xDE, 0xDF):
        fmt, sz = {0xDE: (">H", 2), 0xDF: (">I", 4)}[b]
        _need_bytes(buf, pos, sz)
        n = struct.unpack_from(fmt, buf, pos)[0]
        pos += sz
        if n > budget[0]:
            raise ValueError("Msgpack item count limit exceeded")
        d = {}
        for _ in range(n):
            k, pos = _pure_unpack_at(buf, pos, depth=depth + 1, budget=budget)
            v, pos = _pure_unpack_at(buf, pos, depth=depth + 1, budget=budget)
            d[k] = v
        return d, pos
    raise ValueError(f"Unsupported msgpack tag: 0x{b:02x}")


def pack_msgpack(obj: Any) -> bytes:
    try:
        import ormsgpack  # type: ignore
    except ImportError:
        ormsgpack = None
    if ormsgpack is not None:
        return ormsgpack.packb(obj)
    try:
        import msgpack  # type: ignore
    except ImportError:
        msgpack = None
    if msgpack is not None:
        return msgpack.packb(obj, use_bin_type=True)
    out = bytearray()
    _pure_pack(obj, out)
    return bytes(out)


def unpack_msgpack(raw: bytes) -> Any:
    try:
        import ormsgpack  # type: ignore
    except ImportError:
        ormsgpack = None
    if ormsgpack is not None:
        return ormsgpack.unpackb(raw)
    try:
        import msgpack  # type: ignore
    except ImportError:
        msgpack = None
    if msgpack is not None:
        return msgpack.unpackb(raw, raw=False)
    val, end_pos = _pure_unpack_at(raw, 0)
    if end_pos != len(raw):
        raise ValueError(f"Trailing bytes in msgpack payload ({len(raw) - end_pos} extra bytes)")
    return val
