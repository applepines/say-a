"""Single source of truth for PCM16/WAV/MP3/Opus I/O, resampling, prosody, and streaming headers."""
from __future__ import annotations

import atexit
from collections import deque
import io
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np

SAMPLE_RATE = 44100
_FFMPEG_BIN_CACHE: Optional[str] = None
_FFMPEG_SHIM_DIR: Optional[str] = None

AUDIO_MEDIA_TYPES = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
}


def ensure_ffmpeg_on_path() -> Optional[str]:
    """Locate system ffmpeg or expose imageio-ffmpeg's bundled static binary on PATH (zero-setup Windows/Linux/macOS)."""
    global _FFMPEG_BIN_CACHE, _FFMPEG_SHIM_DIR
    existing = shutil.which("ffmpeg")
    if existing:
        _FFMPEG_BIN_CACHE = existing
        return existing
    if _FFMPEG_BIN_CACHE and os.path.isfile(_FFMPEG_BIN_CACHE):
        return _FFMPEG_BIN_CACHE
    try:
        import imageio_ffmpeg  # type: ignore

        src_exe = str(imageio_ffmpeg.get_ffmpeg_exe() or "").strip()
        if src_exe and os.path.isfile(src_exe):
            shim_dir = tempfile.mkdtemp(prefix="say_a_ffmpeg_")
            _FFMPEG_SHIM_DIR = shim_dir
            atexit.register(lambda d=shim_dir: shutil.rmtree(d, ignore_errors=True))
            exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
            dst_exe = os.path.join(shim_dir, exe_name)
            if os.name == "nt":
                try:
                    os.link(src_exe, dst_exe)
                except OSError:
                    shutil.copy2(src_exe, dst_exe)
            else:
                try:
                    os.symlink(src_exe, dst_exe)
                except OSError:
                    shutil.copy2(src_exe, dst_exe)
                    os.chmod(dst_exe, 0o755)
            cur_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{shim_dir}{os.pathsep}{cur_path}" if cur_path else shim_dir
            resolved = shutil.which("ffmpeg") or dst_exe
            _FFMPEG_BIN_CACHE = resolved
            return resolved
    except Exception:
        pass
    return None


def float32_to_int16_array(audio: np.ndarray) -> np.ndarray:
    """Convert float32 waveform to fixed-scale PCM16 array (prevents Gradio per-chunk peak normalization jumps)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int16)
    return np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    return float32_to_int16_array(audio).astype("<i2", copy=False).tobytes()


def resample_float32(audio: np.ndarray, src_sr: int, dst_sr: Optional[int]) -> tuple[np.ndarray, int]:
    """Resample mono float32 waveform to dst_sr (prefers scipy polyphase, falls back to numpy interp)."""
    if dst_sr is None or int(dst_sr) <= 0 or int(dst_sr) == int(src_sr) or len(audio) == 0:
        return audio.astype(np.float32, copy=False), int(src_sr)
    target = int(dst_sr)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(src_sr), target)
        out = resample_poly(audio.astype(np.float32, copy=False), target // g, int(src_sr) // g)
        return out.astype(np.float32, copy=False), target
    except Exception:
        n_out = max(1, int(round(len(audio) * (target / float(src_sr)))))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float64)
        out = np.interp(x_new, x_old, audio.astype(np.float64)).astype(np.float32)
        return out, target


def apply_prosody(
    audio: np.ndarray,
    sample_rate: int,
    speed: float = 1.0,
    volume_db: float = 0.0,
) -> np.ndarray:
    """Apply Fish Audio prosody (speed multiplier 0.5..2.0 and volume gain in dB)."""
    out = audio.astype(np.float32, copy=False)
    if len(out) == 0:
        return out

    spd = float(speed)
    if abs(spd - 1.0) > 1e-3:
        spd = min(2.0, max(0.5, spd))
        ffmpeg = ensure_ffmpeg_on_path()
        if ffmpeg:
            try:
                proc = subprocess.run(
                    [
                        ffmpeg, "-v", "error",
                        "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
                        "-filter:a", f"atempo={spd:.4f}",
                        "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate), "-ac", "1", "pipe:1",
                    ],
                    input=out.astype("<f4", copy=False).tobytes(),
                    capture_output=True,
                    timeout=30,
                    check=True,
                )
                out = np.frombuffer(proc.stdout, dtype="<f4").copy()
            except Exception:
                # Pitch-coupled linear fallback if ffmpeg filter fails
                n_out = max(1, int(round(len(out) / spd)))
                out = np.interp(
                    np.linspace(0.0, 1.0, n_out, endpoint=False),
                    np.linspace(0.0, 1.0, len(out), endpoint=False),
                    out,
                ).astype(np.float32)
        else:
            n_out = max(1, int(round(len(out) / spd)))
            out = np.interp(
                np.linspace(0.0, 1.0, n_out, endpoint=False),
                np.linspace(0.0, 1.0, len(out), endpoint=False),
                out,
            ).astype(np.float32)

    vol = float(volume_db)
    if abs(vol) > 1e-3:
        vol = min(20.0, max(-20.0, vol))
        gain = float(10.0 ** (vol / 20.0))
        out = np.clip(out * gain, -1.0, 1.0).astype(np.float32, copy=False)
    return out


def make_streaming_wav_header(
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    bits_per_sample: int = 16,
) -> bytes:
    """Standard RIFF WAV header with unknown length (0xFFFFFFFF) for HTTP chunked streaming."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample,
        b"data", 0xFFFFFFFF,
    )


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 mono waveform to standard PCM16 WAV bytes (stdlib wave, zero extra deps)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(float32_to_pcm16_bytes(audio))
    return buf.getvalue()


def encode_audio_bytes(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    fmt: str = "wav",
    mp3_bitrate: int = 128,
    opus_bitrate: int = -1000,
    target_sample_rate: Optional[int] = None,
    speed: float = 1.0,
    volume_db: float = 0.0,
) -> tuple[bytes, str, int]:
    """Encode float32 mono waveform into official Fish Audio formats: wav, pcm, mp3, opus.

    Returns (payload_bytes, content_type, actual_sample_rate).
    """
    fmt_l = (fmt or "wav").lower().strip()
    if fmt_l not in AUDIO_MEDIA_TYPES:
        raise ValueError(f"Unsupported audio format: {fmt!r}")

    wav_f32 = apply_prosody(audio, sample_rate, speed=speed, volume_db=volume_db)
    # Opus natively encodes at 48/24/16/12/8 kHz; default to 48000 if caller didn't specify
    dst_sr = target_sample_rate
    if fmt_l == "opus" and dst_sr is None:
        dst_sr = 48000
    wav_f32, out_sr = resample_float32(wav_f32, sample_rate, dst_sr)

    if fmt_l == "wav":
        return encode_wav_bytes(wav_f32, out_sr), AUDIO_MEDIA_TYPES["wav"], out_sr
    if fmt_l == "pcm":
        return float32_to_pcm16_bytes(wav_f32), AUDIO_MEDIA_TYPES["pcm"], out_sr

    ffmpeg = ensure_ffmpeg_on_path()
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg is required to encode format={fmt_l!r} (use format='wav' or 'pcm' without ffmpeg).")

    pcm_in = float32_to_pcm16_bytes(wav_f32)
    if fmt_l == "mp3":
        br = int(mp3_bitrate) if int(mp3_bitrate) in (64, 128, 192) else 128
        cmd = [
            ffmpeg, "-v", "error",
            "-f", "s16le", "-ar", str(out_sr), "-ac", "1", "-i", "pipe:0",
            "-c:a", "libmp3lame", "-b:a", f"{br}k",
            "-f", "mp3", "pipe:1",
        ]
    else:  # opus (Ogg Opus container, matching Fish Audio)
        cmd = [
            ffmpeg, "-v", "error",
            "-f", "s16le", "-ar", str(out_sr), "-ac", "1", "-i", "pipe:0",
            "-c:a", "libopus",
        ]
        if int(opus_bitrate) > 0:
            cmd += ["-b:a", f"{int(opus_bitrate)}k"]
        cmd += ["-f", "opus", "pipe:1"]

    proc = subprocess.run(cmd, input=pcm_in, capture_output=True, timeout=30, check=True)
    return proc.stdout, AUDIO_MEDIA_TYPES[fmt_l], out_sr


def read_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode standard PCM WAV bytes (8/16/24/32-bit) to float32 mono waveform."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 3:
        raw_u8 = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        pad = np.where((raw_u8[:, 2:3] & 0x80) != 0, np.uint8(0xFF), np.uint8(0x00))
        i32 = np.concatenate((raw_u8, pad), axis=1).view("<i4").reshape(-1)
        arr = i32.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def load_audio_44k_mono(path: str, max_sec: float = 180.0) -> np.ndarray:
    """Load wav/mp3/ogg/flac as 44.1 kHz mono float32 via ffmpeg (bounded to max_sec)."""
    ffmpeg = ensure_ffmpeg_on_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode non-WAV audio files (install ffmpeg or imageio-ffmpeg).")
    cmd = [ffmpeg, "-v", "error", "-i", path]
    if max_sec and float(max_sec) > 0.0:
        cmd += ["-t", f"{float(max_sec):.3f}"]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"]
    raw = subprocess.check_output(cmd, timeout=30)
    return np.frombuffer(raw, dtype=np.float32).copy()


class StreamingResampler:
    """Phase-continuous stateful rational resampler matching single-pass `resample_poly` across chunks.

    Preserves exact integer input/output sample counts and continuous FIR filter state across
    arbitrary chunk partitions with zero boundary discontinuities or sample-count drift.
    """

    def __init__(self, src_sr: int, dst_sr: Optional[int]) -> None:
        self.src_sr = int(src_sr)
        self.dst_sr = int(dst_sr) if (dst_sr is not None and int(dst_sr) > 0) else self.src_sr
        self.noop = self.src_sr == self.dst_sr
        self._total_in = 0
        self._emitted_out = 0
        self._buf = np.zeros((0,), dtype=np.float64)
        self._buf_start = 0
        self._use_scipy = False
        self._up = 1
        self._down = 1
        self._half_len = 0
        self._h: Optional[np.ndarray] = None
        if not self.noop:
            g = math.gcd(self.src_sr, self.dst_sr)
            self._up = self.dst_sr // g
            self._down = self.src_sr // g
            try:
                from scipy.signal import firwin, upfirdn  # noqa: F401

                max_rate = max(self._up, self._down)
                self._half_len = 10 * max_rate
                self._h = (
                    firwin(2 * self._half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0)) * self._up
                ).astype(np.float64)
                self._use_scipy = True
            except Exception:
                self._use_scipy = False

    def _emit_scipy(self, m_end: int) -> np.ndarray:
        if m_end <= self._emitted_out or self._h is None:
            return np.zeros((0,), dtype=np.float32)
        from scipy.signal import upfirdn

        up = self._up
        down = self._down
        half_len = self._half_len
        p0 = self._emitted_out * down + half_len - self._buf_start * up
        pad_l = (down - (p0 % down)) % down
        q0 = (p0 + pad_l) // down
        n_emit = m_end - self._emitted_out
        h_s = np.concatenate((np.zeros(pad_l, dtype=np.float64), self._h)) if pad_l else self._h
        raw = upfirdn(h_s, self._buf, up=up, down=down)
        if q0 + n_emit > len(raw):
            raw = np.pad(raw, (0, q0 + n_emit - len(raw)))
        chunk = raw[q0 : q0 + n_emit].astype(np.float32)
        self._emitted_out = m_end
        new_start = max(self._buf_start, (self._emitted_out * down - half_len + up - 1) // up)
        drop = min(len(self._buf), max(0, new_start - self._buf_start))
        if drop > 0:
            self._buf = self._buf[drop:]
            self._buf_start += drop
        return chunk

    def _emit_linear(self, m_end: int) -> np.ndarray:
        if m_end <= self._emitted_out or self._buf.size == 0:
            return np.zeros((0,), dtype=np.float32)
        idx = np.arange(self._emitted_out, m_end, dtype=np.float64) * (self._down / float(self._up))
        local = idx - float(self._buf_start)
        i0 = np.floor(local).astype(np.int64)
        frac = local - i0
        last = len(self._buf) - 1
        i0_c = np.clip(i0, 0, last)
        i1_c = np.clip(i0 + 1, 0, last)
        out = (self._buf[i0_c] * (1.0 - frac) + self._buf[i1_c] * frac).astype(np.float32)
        self._emitted_out = m_end
        keep_from = max(self._buf_start, int(math.floor(self._emitted_out * (self._down / float(self._up)))))
        drop = min(max(0, len(self._buf) - 1), max(0, keep_from - self._buf_start))
        if drop > 0:
            self._buf = self._buf[drop:]
            self._buf_start += drop
        return out

    def push(self, audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)
        if self.noop:
            self._total_in += int(arr.size)
            self._emitted_out += int(arr.size)
            return arr.astype(np.float32, copy=False)
        c64 = arr.astype(np.float64, copy=False)
        self._buf = np.concatenate((self._buf, c64)) if self._buf.size else c64.copy()
        self._total_in += int(arr.size)
        if self._use_scipy:
            m_end = max(self._emitted_out, ((self._total_in * self._up - self._half_len - 1) // self._down) + 1)
            return self._emit_scipy(m_end)
        # Linear interpolation requires input sample floor(m * down / up) + 1 < total_in
        max_pos = max(0, self._total_in - 1)
        m_end = max(self._emitted_out, int(math.floor(max_pos * (self._up / float(self._down)))))
        return self._emit_linear(m_end)

    def finalize(self) -> np.ndarray:
        if self.noop or self._total_in == 0:
            return np.zeros((0,), dtype=np.float32)
        total_out = (self._total_in * self._up + self._down - 1) // self._down
        if self._use_scipy:
            return self._emit_scipy(total_out)
        return self._emit_linear(total_out)


class StreamingFfmpegPipe:
    """Single persistent FFmpeg subprocess pipe for continuous streaming prosody / MP3 / Opus encoding."""

    def __init__(
        self,
        *,
        src_sr: int,
        out_sr: int,
        fmt: str,
        mp3_bitrate: int = 128,
        opus_bitrate: int = -1000,
        speed: float = 1.0,
    ) -> None:
        ffmpeg = ensure_ffmpeg_on_path()
        if not ffmpeg:
            raise RuntimeError(f"ffmpeg is required to stream format={fmt!r} / speed={speed}")
        self._fmt = fmt
        self._closed = False
        self._out_lock = threading.Lock()
        self._out_chunks: Deque[bytes] = deque()
        self._out_ev = threading.Event()
        self._stderr_chunks: List[bytes] = []

        filters: List[str] = []
        spd = float(speed)
        if abs(spd - 1.0) > 1e-3:
            spd = min(2.0, max(0.5, spd))
            filters.append(f"atempo={spd:.4f}")
        if int(out_sr) != int(src_sr):
            filters.append(f"aresample={int(out_sr)}")

        cmd: List[str] = [
            ffmpeg, "-v", "error",
            "-f", "f32le", "-ar", str(int(src_sr)), "-ac", "1", "-i", "pipe:0",
        ]
        if filters:
            cmd += ["-af", ",".join(filters)]

        if fmt == "mp3":
            br = int(mp3_bitrate) if int(mp3_bitrate) in (64, 128, 192) else 128
            cmd += ["-c:a", "libmp3lame", "-b:a", f"{br}k", "-flush_packets", "1", "-f", "mp3", "pipe:1"]
        elif fmt == "opus":
            cmd += ["-c:a", "libopus", "-page_duration", "20000"]
            if int(opus_bitrate) > 0:
                cmd += ["-b:a", f"{int(opus_bitrate)}k"]
            cmd += ["-flush_packets", "1", "-f", "opus", "pipe:1"]
        else:
            # Continuous s16le output for wav/pcm when streaming with atempo speed != 1.0
            cmd += ["-c:a", "pcm_s16le", "-flush_packets", "1", "-f", "s16le", "pipe:1"]

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._stdout_thread = threading.Thread(target=self._drain_stdout, name="say-a-ff-out", daemon=True)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="say-a-ff-err", daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _drain_stdout(self) -> None:
        pipe = self._proc.stdout
        if pipe is None:
            return
        fd = pipe.fileno()
        try:
            while True:
                data = os.read(fd, 8192)
                if not data:
                    break
                with self._out_lock:
                    self._out_chunks.append(data)
                    self._out_ev.set()
        except OSError:
            pass
        finally:
            self._out_ev.set()

    def _drain_stderr(self) -> None:
        pipe = self._proc.stderr
        if pipe is None:
            return
        total = 0
        try:
            while True:
                data = pipe.read(4096)
                if not data:
                    break
                if total < 16384:
                    self._stderr_chunks.append(data)
                    total += len(data)
        except OSError:
            pass

    def _pop_available(self) -> bytes:
        with self._out_lock:
            if not self._out_chunks:
                self._out_ev.clear()
                return b""
            out = b"".join(self._out_chunks)
            self._out_chunks.clear()
            self._out_ev.clear()
            return out

    def push(self, audio_f32: np.ndarray) -> bytes:
        if self._closed:
            raise RuntimeError("StreamingFfmpegPipe already finalized/closed")
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return b""
        raw = arr.astype("<f4", copy=False).tobytes()
        stdin = self._proc.stdin
        if stdin is None:
            raise RuntimeError("StreamingFfmpegPipe stdin closed")
        stdin.write(raw)
        stdin.flush()
        # Brief wait for first flushed packet(s) so streaming responses yield promptly.
        self._out_ev.wait(timeout=0.015)
        return self._pop_available()

    def finalize(self) -> bytes:
        if self._closed:
            return b""
        self._closed = True
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            self._stdout_thread.join(timeout=15.0)
            self._stderr_thread.join(timeout=5.0)
            rc = self._proc.wait(timeout=15.0)
            tail = self._pop_available()
            if rc != 0:
                err_msg = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg streaming encoder failed (rc={rc}): {err_msg[:300]}")
            return tail
        finally:
            self.close()

    def close(self) -> None:
        self._closed = True
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        for th in (getattr(self, "_stdout_thread", None), getattr(self, "_stderr_thread", None)):
            if th is not None and th.is_alive():
                th.join(timeout=1.0)
