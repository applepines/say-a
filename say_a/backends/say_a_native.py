# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""Zero-PyTorch bridge backend wrapping the standalone C++20 `say-a` native binary.

Allows the unified Python `say_a` server to seamlessly load, synthesize, stream, and
unload FITQ 2.0 Drama 3 checkpoints alongside `irodori_native` and `audiocpp` GGUF
models with clean 0 B VRAM release on model switching.
"""
from __future__ import annotations

import base64
from collections import deque
import json
import logging
import os
import secrets
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np

from ..audio import SAMPLE_RATE, encode_wav_bytes, load_audio_44k_mono, read_wav_bytes
from ..config import (
    MAX_REFS,
    MAX_WAV_DECODE_SEC,
    NATIVE_DEFAULT_MAX_FRAMES,
    NATIVE_DEFAULT_TOP_K,
    NATIVE_MAX_MAX_FRAMES,
    NATIVE_MAX_REF_WAV_BYTES,
    NATIVE_MAX_STREAM_PACKET_BYTES,
    NATIVE_MAX_TOP_K,
    NATIVE_MAX_TOTAL_REFS,
    NATIVE_MIN_MAX_FRAMES,
)
from ..hardware import GPUDeviceInfo, RuntimePlan
from .base import (
    PCM,
    BackendEvent,
    BaseTTSBackend,
    CancelToken,
    Outcome,
    SynthesisRequest,
    SynthesisResult,
)

log = logging.getLogger("say_a.backends.say_a_native")


def find_say_a_native_binary(explicit: str = "") -> str:
    """Locate the standalone `say-a` native binary."""
    cands = []
    if explicit:
        cands.append(explicit)
    env_bin = os.environ.get("SAY_A_BIN", "").strip()
    if env_bin:
        cands.append(env_bin)
    repo_root = Path(__file__).resolve().parents[2]
    exe = "say-a.exe" if os.name == "nt" else "say-a"
    legacy = "say-a-fitq2.exe" if os.name == "nt" else "say-a-fitq2"
    for name in (exe, legacy):
        for rel in (
            repo_root / name,
            repo_root / "build-linux" / name,
            repo_root / "build-hip" / name,
            repo_root / "build-win" / name,
            repo_root / "native" / "fitq2" / "build-linux" / name,
            repo_root / "native" / "fitq2" / "build-hip" / name,
            repo_root / "native" / "fitq2" / "build-release" / name,
            repo_root / "native" / "fitq2" / "build-native" / name,
        ):
            cands.append(str(rel))
    for c in cands:
        p = Path(c)
        if p.is_file() and (os.name == "nt" or os.access(str(p), os.X_OK)):
            return str(p.resolve())
    for name in ("say-a", "say-a-fitq2"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class SayANativeBackend(BaseTTSBackend):
    """Managed loopback subprocess wrapper around the standalone `say-a` C++20 binary."""

    name = "say_a_native"
    license_tag = "CC-BY-NC-SA-4.0"
    supports_streaming = True

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._base_url: str = ""
        self._api_key: str = ""
        self._model_path: str = ""
        self._device_label: str = ""
        self._loaded: bool = False

    @property
    def loaded(self) -> bool:
        return bool(self._loaded and self._proc is not None and self._proc.poll() is None)

    def _auth_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def load(
        self,
        model_path: str,
        device: GPUDeviceInfo,
        plan: RuntimePlan,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        self.unload()
        ex = extra or {}
        bin_path = find_say_a_native_binary(str(ex.get("say_a_bin") or ""))
        if not bin_path:
            raise FileNotFoundError(
                "독립 네이티브 `say-a` 바이너리를 찾지 못했습니다. "
                "GitHub Releases에서 다운로드하거나 SAY_A_BIN 환경변수로 경로를 지정하세요."
            )
        ckpt_dir = Path(model_path).resolve()
        if not (ckpt_dir.is_dir() and (ckpt_dir / "fitq_manifest.json").is_file()):
            raise ValueError(f"유효한 FITQ 2.0 체크포인트 디렉터리가 아닙니다: {model_path}")
        if device.backend not in ("cuda", "rocm"):
            raise ValueError(
                f"say_a_native 백엔드는 NVIDIA CUDA 또는 AMD ROCm/HIP 장치만 지원합니다 (선택됨: {device.backend})."
            )

        port = _pick_ephemeral_port()
        api_key = secrets.token_urlsafe(18)
        cmd = [
            bin_path,
            "serve",
            "-m",
            str(ckpt_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-cloudflare-tunnel",
            "--no-open-browser",
        ]
        if device.backend in ("cuda", "rocm") and device.index >= 0:
            cmd.extend(["--device", str(int(device.index))])
        vram_cap = ex.get("vram_budget_gib")
        if vram_cap is not None and float(vram_cap) > 0.0:
            mib = max(1024, int(round(float(vram_cap) * 1024.0)))
            cmd.extend(["--vram-cap", str(mib)])
        codec_path = str(ex.get("codec_path") or "").strip()
        if codec_path:
            cmd.extend(["--codec", codec_path])

        env = os.environ.copy()
        env["SAY_A_API_KEY"] = api_key
        self._stderr_tail.clear()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )
        # Register immediately so any unexpected exception guarantees terminate/kill/wait cleanup.
        self._proc = proc
        self._api_key = api_key
        self._base_url = f"http://127.0.0.1:{port}"

        def _drain_stderr(pipe, ring: deque[str]) -> None:
            try:
                for raw_line in iter(pipe.readline, b""):
                    line = raw_line.decode("utf-8", errors="replace").rstrip()
                    if line:
                        ring.append(line)
            except Exception:
                pass
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass

        if proc.stderr is not None:
            t_drain = threading.Thread(
                target=_drain_stderr,
                args=(proc.stderr, self._stderr_tail),
                name="say-a-native-stderr",
                daemon=True,
            )
            t_drain.start()

        base_url = self._base_url
        deadline = time.monotonic() + 120.0
        ready = False
        try:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    time.sleep(0.05)
                    err_txt = "\n".join(self._stderr_tail)[-600:]
                    raise RuntimeError(f"say-a 네이티브 엔진 시작 실패 (rc={proc.returncode}): {err_txt}")
                try:
                    info_req = urllib.request.Request(
                        f"{base_url}/api/info",
                        headers={"Authorization": f"Bearer {api_key}"},
                        method="GET",
                    )
                    with urllib.request.urlopen(info_req, timeout=1.5) as resp:
                        if resp.status == 200:
                            info = json.loads(resp.read().decode("utf-8", errors="replace"))
                            m_name = str(info.get("model") or "").strip() if isinstance(info, dict) else ""
                            if isinstance(info, dict) and info.get("loaded") is True and m_name and m_name != "(unloaded)":
                                ready = True
                                break
                except Exception:
                    time.sleep(0.25)

            if not ready:
                raise RuntimeError("say-a 네이티브 엔진 준비 시간(120초) 초과")
        except BaseException:
            self.unload()
            raise

        self._model_path = str(ckpt_dir)
        self._device_label = plan.device_label or device.name
        self._loaded = True
        return f"Say-A Native 로드 완료: {ckpt_dir.name} ({self._device_label})"

    def unload(self) -> None:
        self._loaded = False
        proc = self._proc
        self._proc = None
        self._base_url = ""
        self._api_key = ""
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
            except Exception:
                log.exception("Failed to terminate say-a native child process")
            finally:
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass

    def _build_payload(self, req: SynthesisRequest) -> Dict[str, Any]:
        if len(req.references) > NATIVE_MAX_TOTAL_REFS:
            raise ValueError(
                f"At most {NATIVE_MAX_TOTAL_REFS} reference entries are supported (got {len(req.references)})."
            )
        refs_out = []
        for idx, r in enumerate(req.references):
            raw_bytes: Optional[bytes] = None
            audio_path = getattr(r, "audio_path", None)
            audio_bytes = getattr(r, "audio_bytes", None)
            if audio_bytes:
                if len(audio_bytes) > NATIVE_MAX_REF_WAV_BYTES:
                    raise ValueError(f"Reference audio #{idx + 1} exceeds {NATIVE_MAX_REF_WAV_BYTES} byte limit.")
                raw_bytes = bytes(audio_bytes)
            elif audio_path:
                p = Path(str(audio_path))
                if not p.is_file():
                    raise ValueError(f"Reference audio #{idx + 1} file not found.")
                fsize = p.stat().st_size
                if fsize > NATIVE_MAX_REF_WAV_BYTES:
                    raise ValueError(f"Reference audio #{idx + 1} exceeds {NATIVE_MAX_REF_WAV_BYTES} byte limit.")
                raw_bytes = p.read_bytes()
            else:
                raise ValueError(f"Reference audio #{idx + 1} has neither audio_bytes nor audio_path.")

            is_wav = len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE"
            if not is_wav:
                if audio_path and Path(str(audio_path)).is_file():
                    pcm = load_audio_44k_mono(str(audio_path), max_sec=MAX_WAV_DECODE_SEC)
                    raw_bytes = encode_wav_bytes(pcm, SAMPLE_RATE)
                    if len(raw_bytes) > NATIVE_MAX_REF_WAV_BYTES:
                        raise ValueError(f"Converted reference audio #{idx + 1} exceeds size limit.")
                else:
                    raise ValueError(f"Reference audio #{idx + 1} must be RIFF WAV or have a decodable audio_path.")
            refs_out.append({
                "speaker_id": int(getattr(r, "speaker_id", 0)),
                "wav_b64": base64.b64encode(raw_bytes).decode("ascii"),
                "text": r.transcript or "",
            })
        max_frames = (
            int(req.max_new_tokens)
            if (req.max_new_tokens and int(req.max_new_tokens) > 0)
            else NATIVE_DEFAULT_MAX_FRAMES
        )
        max_frames = max(NATIVE_MIN_MAX_FRAMES, min(NATIVE_MAX_MAX_FRAMES, max_frames))
        req_top_k = int(req.top_k) if int(req.top_k) > 0 else NATIVE_DEFAULT_TOP_K
        return {
            "text": req.script,
            "format": "wav",
            "temperature": float(req.temperature),
            "top_k": max(1, min(NATIVE_MAX_TOP_K, req_top_k)),
            "top_p": float(req.top_p),
            "seed": int(req.seed) if req.seed is not None else -1,
            "max_frames": max_frames,
            "references": refs_out,
        }

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if not self.loaded:
            raise RuntimeError("say_a_native 백엔드가 로드되지 않았습니다.")
        t0 = time.perf_counter()
        body = json.dumps(self._build_payload(req)).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self._base_url}/v1/tts",
            data=body,
            headers=self._auth_headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_req, timeout=300.0) as resp:
                wav_bytes = resp.read()
                rtx_hdr = resp.headers.get("X-SayA-Decode-RTx")
                hit_eos_hdr = (resp.headers.get("X-SayA-Hit-EOS") or "").strip().lower()
        except urllib.error.HTTPError as he:
            detail = he.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"say-a native HTTP {he.code}: {detail}") from he

        if hit_eos_hdr == "false":
            raise RuntimeError(
                "say-a native offline synthesis incomplete (X-SayA-Hit-EOS: false; "
                "frame limit reached or missing dialogue turn)."
            )

        audio, sr = read_wav_bytes(wav_bytes)
        el_s = max(1e-6, time.perf_counter() - t0)
        dur_s = len(audio) / float(max(sr, 1))
        rtf = round(el_s / max(dur_s, 1e-6), 3)
        rt_mult = round(dur_s / el_s, 3)
        return SynthesisResult(
            sample_rate=sr,
            audio=audio,
            duration_sec=round(dur_s, 3),
            elapsed_sec=round(el_s, 3),
            rtf=rtf,
            rt_mult=rt_mult,
            backend_used=self.name,
            telemetry={
                "audio_s": round(dur_s, 2),
                "elapsed_s": round(el_s, 3),
                "rtf": rtf,
                "rt_mult": rt_mult,
                "decode_rtx": float(rtx_hdr) if rtx_hdr else rt_mult,
                "hit_eos": hit_eos_hdr != "false",
            },
        )

    def events(
        self,
        req: SynthesisRequest,
        *,
        cancel: Optional[CancelToken] = None,
    ) -> Iterator[BackendEvent]:
        if not self.loaded:
            yield Outcome(status="failed", reason="say_a_native 백엔드가 로드되지 않았습니다.")
            return
        t0 = time.perf_counter()
        first_pcm_s: Optional[float] = None
        body = json.dumps(self._build_payload(req)).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self._base_url}/api/stream",
            data=body,
            headers=self._auth_headers(),
            method="POST",
        )
        seq = 0
        offset = 0
        cancelled = False
        stream_done = threading.Event()
        req_id_lock = threading.Lock()
        req_id_ready = threading.Event()
        active_req_id = [0]
        try:
            with urllib.request.urlopen(http_req, timeout=300.0) as resp:
                cancel_posted = threading.Event()

                def _post_scoped_cancel(rid: int) -> None:
                    if rid <= 0:
                        return
                    with req_id_lock:
                        if cancel_posted.is_set():
                            return
                        cancel_posted.set()
                    try:
                        c_req = urllib.request.Request(
                            f"{self._base_url}/api/cancel",
                            data=json.dumps({"request_id": rid}).encode("utf-8"),
                            headers=self._auth_headers(),
                            method="POST",
                        )
                        urllib.request.urlopen(c_req, timeout=2.0).read()
                    except Exception:
                        pass

                # Never call settimeout(1.0) on BufferedReader/SocketIO (poisons reader after 1s timeout, P0-B).
                # Instead, run a lightweight cancel watcher that posts scoped {"request_id": id} to /api/cancel (P1-12).
                def _watch_cancel() -> None:
                    if cancel is None:
                        return
                    while not stream_done.is_set():
                        if cancel.wait(timeout=0.05):
                            if not req_id_ready.is_set():
                                req_id_ready.wait(timeout=1.0)
                            with req_id_lock:
                                rid = active_req_id[0]
                            if rid > 0:
                                _post_scoped_cancel(rid)
                            return

                if cancel is not None:
                    threading.Thread(target=_watch_cancel, name="say-a-native-cancel", daemon=True).start()

                buf = bytearray()
                read_fn = getattr(resp, "read1", resp.read)
                while True:
                    if cancel is not None and cancel.is_set():
                        cancelled = True
                        # If cancelled before HTTP headers arrived, read the initial accepted 'J' packet
                        # so we still issue a scoped {"request_id": id} POST before closing (P1-12).
                        if not req_id_ready.is_set():
                            while len(buf) < 5:
                                hdr_chunk = read_fn(5 - len(buf))
                                if not hdr_chunk:
                                    break
                                buf.extend(hdr_chunk)
                            if len(buf) >= 5:
                                plen0 = struct.unpack_from("<I", buf, 1)[0]
                                if plen0 <= 65536 and chr(buf[0]) == "J":
                                    while len(buf) < 5 + plen0:
                                        more = read_fn((5 + plen0) - len(buf))
                                        if not more:
                                            break
                                        buf.extend(more)
                                    if len(buf) >= 5 + plen0:
                                        try:
                                            j0 = json.loads(bytes(buf[5 : 5 + plen0]).decode("utf-8", errors="replace"))
                                            rid0 = j0.get("request_id") if isinstance(j0, dict) else None
                                            if isinstance(rid0, int) and not isinstance(rid0, bool) and rid0 > 0:
                                                with req_id_lock:
                                                    active_req_id[0] = rid0
                                                req_id_ready.set()
                                                _post_scoped_cancel(rid0)
                                        except Exception:
                                            pass
                        else:
                            with req_id_lock:
                                rid_cur = active_req_id[0]
                            if rid_cur > 0:
                                _post_scoped_cancel(rid_cur)
                        break
                    chunk = read_fn(8192)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= 5:
                        tag = chr(buf[0])
                        plen = struct.unpack_from("<I", buf, 1)[0]
                        if plen > NATIVE_MAX_STREAM_PACKET_BYTES:
                            yield Outcome(
                                status="failed",
                                reason="native stream packet exceeds maximum size",
                                metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset},
                            )
                            return
                        if len(buf) < 5 + plen:
                            break
                        payload = bytes(buf[5 : 5 + plen])
                        del buf[: 5 + plen]
                        if tag == "J":
                            try:
                                j_obj = json.loads(payload.decode("utf-8", errors="replace"))
                                rid_val = j_obj.get("request_id") if isinstance(j_obj, dict) else None
                                if isinstance(rid_val, int) and not isinstance(rid_val, bool) and rid_val > 0:
                                    with req_id_lock:
                                        active_req_id[0] = rid_val
                                    req_id_ready.set()
                            except Exception:
                                pass
                        elif tag == "P":
                            if (plen & 1) != 0:
                                yield Outcome(
                                    status="failed",
                                    reason="malformed odd-byte PCM16 stream packet",
                                    metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset},
                                )
                                return
                            if plen >= 2:
                                arr = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
                                if arr.size > 0:
                                    if first_pcm_s is None:
                                        first_pcm_s = time.perf_counter() - t0
                                    pcm = PCM(seq=seq, offset=offset, sr=SAMPLE_RATE, audio=arr)
                                    seq += 1
                                    offset += int(pcm.audio.size)
                                    yield pcm
                        elif tag == "E":
                            err_obj = json.loads(payload.decode("utf-8", errors="replace"))
                            yield Outcome(
                                status="failed",
                                reason=str(err_obj.get("error") or "native stream error"),
                                metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset},
                            )
                            return
                        elif tag == "D":
                            done_obj = json.loads(payload.decode("utf-8", errors="replace"))
                            if (
                                not isinstance(done_obj, dict)
                                or not isinstance(done_obj.get("cancelled"), bool)
                                or not isinstance(done_obj.get("hit_eos"), bool)
                            ):
                                yield Outcome(
                                    status="failed",
                                    reason="malformed native terminal done packet",
                                    metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset},
                                )
                                return
                            el_s = max(1e-6, time.perf_counter() - t0)
                            dur_s = offset / float(SAMPLE_RATE)
                            is_cancel = bool(cancelled or done_obj["cancelled"])
                            hit_eos = done_obj["hit_eos"]
                            # Strict outcome classification (P0-04 / P0-C): require explicit hit_eos is True for success.
                            if is_cancel:
                                out_status = "cancelled"
                                out_reason = cancel.reason if (cancel and cancel.reason) else "cancelled"
                            elif offset == 0:
                                out_status = "failed"
                                out_reason = "zero_frames_eos"
                            elif hit_eos is not True:
                                out_status = "incomplete"
                                out_reason = "frame_limit"
                            else:
                                out_status = "succeeded"
                                out_reason = "eos"
                            yield Outcome(
                                status=out_status,
                                reason=out_reason,
                                metrics={
                                    "audio_s": round(dur_s, 2),
                                    "duration_s": round(dur_s, 3),
                                    "elapsed_s": round(el_s, 3),
                                    "first_pcm_s": first_pcm_s,
                                    "emitted_samples": offset,
                                    "rtf": round(el_s / max(dur_s, 1e-6), 3),
                                    "rt_mult": round(dur_s / el_s, 3),
                                    "decode_rtx": float(done_obj.get("realtime_x") or 0.0),
                                    "hit_eos": hit_eos,
                                    "delivery": "incremental",
                                },
                            )
                            return
        except Exception as exc:
            yield Outcome(
                status="failed",
                reason=str(exc),
                metrics={"elapsed_s": time.perf_counter() - t0, "emitted_samples": offset},
            )
            return
        finally:
            stream_done.set()

        el_s = max(1e-6, time.perf_counter() - t0)
        dur_s = offset / 44100.0
        if cancelled:
            yield Outcome(
                status="cancelled",
                reason=(cancel.reason if (cancel and cancel.reason) else "cancelled"),
                metrics={
                    "audio_s": round(dur_s, 2),
                    "duration_s": round(dur_s, 3),
                    "elapsed_s": round(el_s, 3),
                    "first_pcm_s": first_pcm_s,
                    "emitted_samples": offset,
                    "delivery": "incremental",
                },
            )
            return
        yield Outcome(
            status="failed",
            reason="native stream closed before terminal done packet",
            metrics={
                "audio_s": round(dur_s, 2),
                "duration_s": round(dur_s, 3),
                "elapsed_s": round(el_s, 3),
                "first_pcm_s": first_pcm_s,
                "emitted_samples": offset,
                "delivery": "incremental",
            },
        )

    def memory_info(self) -> Dict[str, Any]:
        if not self.loaded:
            return {"loaded": False}
        try:
            http_req = urllib.request.Request(
                f"{self._base_url}/api/info",
                headers={"Authorization": f"Bearer {self._api_key}"},
                method="GET",
            )
            with urllib.request.urlopen(http_req, timeout=2.0) as resp:
                info = json.loads(resp.read().decode("utf-8"))
                return {
                    "loaded": bool(info.get("loaded")),
                    "model": info.get("model"),
                    "plan": info.get("plan"),
                    "vram": {
                        "total_gib": info.get("vram_total_gib"),
                        "allocated_gib": info.get("vram_used_gib"),
                    },
                }
        except Exception:
            return {"loaded": self.loaded}
