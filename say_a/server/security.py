"""Security invariants, auth checks, ingress bounds, and safe header helpers for Say-A."""
from __future__ import annotations

import base64
import hmac
import urllib.parse
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request, WebSocket

from ..config import (
    MAX_HTTP_BODY_BYTES,
    MAX_REFS as _CFG_MAX_REFS,
    PYTHON_MAX_REF_AUDIO_BYTES,
    PYTHON_MAX_TEXT_CHARS,
)

MAX_TEXT_CHARS = PYTHON_MAX_TEXT_CHARS
MAX_REF_TEXT_CHARS = 1000
MAX_REFS = _CFG_MAX_REFS
MAX_AUDIO_B64_BYTES = 20 * 1024 * 1024  # ~15 MiB decoded audio
MAX_AUDIO_RAW_BYTES = PYTHON_MAX_REF_AUDIO_BYTES
MAX_BODY_BYTES = MAX_HTTP_BODY_BYTES
MAX_DYNAMIC_VOICES = 128
MAX_VOICE_STORE_BYTES = 256 * 1024 * 1024
ALLOWED_SAMPLE_RATES = (8000, 16000, 24000, 32000, 44100, 48000)
ALLOWED_AUDIO_MAGICS = (b"RIFF", b"OggS", b"fLaC", b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def validate_bind_policy(
    host: str,
    api_key: str,
    allow_unauth_lan: bool,
    share: bool = False,
    cloudflare_tunnel: bool = False,
) -> None:
    if (share or cloudflare_tunnel) and not api_key:
        tunnel_flag = "--cloudflare-tunnel" if cloudflare_tunnel and not share else "--share"
        raise SystemExit(
            f"보안 정책: {tunnel_flag} 공개 터널을 열려면 SAY_A_API_KEY 환경변수(권장) 또는 --api-key가 필수입니다."
        )
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and not api_key and not allow_unauth_lan:
        raise SystemExit(
            "보안 정책: 127.0.0.1 외의 주소로 바인딩하려면 SAY_A_API_KEY 환경변수(권장) 또는 --api-key가 필수입니다 "
            "(명시적 우회는 --allow-unauthenticated-lan)."
        )


def _const_time_eq(a: str, b: str) -> bool:
    """UTF-8-safe constant-time comparison (never raises TypeError on non-ASCII credentials)."""
    try:
        ab = str(a).encode("utf-8")
        bb = str(b).encode("utf-8")
    except (TypeError, UnicodeEncodeError):
        return False
    return hmac.compare_digest(ab, bb)


def check_auth_header(api_key: str, authorization: Optional[str]) -> bool:
    if not api_key:
        return True
    if not authorization:
        return False
    if _const_time_eq(authorization, f"Bearer {api_key}"):
        return True
    if authorization.startswith("Basic "):
        try:
            decoded = base64.b64decode(authorization[6:].strip()).decode("utf-8", errors="replace")
            if ":" in decoded:
                _, pwd = decoded.split(":", 1)
                if _const_time_eq(pwd, api_key):
                    return True
        except Exception:
            return False
    return False


def check_ws_auth(api_key: str, websocket: WebSocket) -> bool:
    if not api_key:
        return True
    auth = websocket.headers.get("authorization") or ""
    qkey = websocket.query_params.get("api_key") or ""
    expected = f"Bearer {api_key}"
    return _const_time_eq(auth, expected) or (bool(qkey) and _const_time_eq(qkey, api_key))


def safe_header_val(val: str) -> str:
    """Percent-encode non-ASCII header values cleanly so Starlette Latin-1 encoding never crashes."""
    raw = str(val or "").replace("\r", "").replace("\n", "").strip()
    try:
        raw.encode("latin-1")
        return raw
    except UnicodeEncodeError:
        return urllib.parse.quote(raw, safe=" -_.:/@")


def validate_audio_magic(raw: bytes) -> None:
    if len(raw) < 16 or len(raw) > MAX_AUDIO_RAW_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Reference audio size out of allowed range (16 B .. 15 MiB).",
        )
    if not any(raw.startswith(m) for m in ALLOWED_AUDIO_MAGICS):
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format (allowed: WAV/OGG/FLAC/MP3).",
        )


def infer_audio_ext(raw: bytes) -> str:
    if raw.startswith(b"RIFF"):
        return ".wav"
    if raw.startswith(b"OggS"):
        return ".ogg"
    if raw.startswith(b"fLaC"):
        return ".flac"
    return ".mp3"


async def read_bounded_body(request: Request, max_bytes: int = MAX_BODY_BYTES) -> bytes:
    """Stream-read HTTP body enforcing `max_bytes` BEFORE full materialization (handles chunked encoding)."""
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                raise HTTPException(status_code=413, detail="Request body exceeds 32 MiB limit.")
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Request body exceeds 32 MiB limit.")
        chunks.append(chunk)
    return b"".join(chunks)


async def read_bounded_multipart_form(
    request: Request,
    *,
    max_bytes: int = MAX_BODY_BYTES,
    max_files: int = MAX_REFS,
    max_fields: int = 64,
    max_part_size: int = MAX_AUDIO_RAW_BYTES,
) -> Any:
    """Parse multipart/form-data while enforcing aggregate receive bytes AND file/field limits."""
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                raise HTTPException(status_code=413, detail="Request body exceeds 32 MiB limit.")
        except ValueError:
            pass

    total = 0
    orig_receive = request._receive

    async def _bounded_receive() -> Any:
        nonlocal total
        msg = await orig_receive()
        if msg.get("type") == "http.request":
            body = msg.get("body") or b""
            total += len(body)
            if total > max_bytes:
                raise HTTPException(status_code=413, detail="Request body exceeds 32 MiB limit.")
        return msg

    bounded_req = Request(request.scope, _bounded_receive)
    try:
        return await bounded_req.form(
            max_files=max_files,
            max_fields=max_fields,
            max_part_size=max_part_size,
        )
    except HTTPException:
        raise
    except Exception as exc:
        msg_s = str(exc).lower()
        if "too many files" in msg_s or "too many fields" in msg_s or "max_files" in msg_s:
            raise HTTPException(status_code=400, detail=f"At most {max_files} voice samples allowed per model.")
        if "exceeded maximum size" in msg_s or "too large" in msg_s:
            raise HTTPException(status_code=413, detail="Multipart part exceeds size limit.")
        raise HTTPException(status_code=400, detail="Malformed multipart/form-data request.")


def sanitize_request_extra(extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip untrusted server-filesystem path keys from web-supplied extra dicts (e.g. extra.irodori.ref_wav)."""
    if not isinstance(extra, dict):
        return {}
    out = dict(extra)
    iro = out.get("irodori")
    if isinstance(iro, dict):
        clean_iro = {
            k: v for k, v in iro.items()
            if str(k).lower() not in ("ref_wav", "ref_wavs", "audio_path", "model_path", "checkpoint_path")
        }
        out["irodori"] = clean_iro
    for forbidden in (
        "endpoint",
        "upstream_url",
        "gptsovits_url",
        "audiocpp_bin",
        "allowed_model_root",
        "prefix_cache_save_ram",
    ):
        out.pop(forbidden, None)
    return out
