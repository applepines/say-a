"""Bounded reference audio loading, tidying, optional local ASR hook, and ref-code LRU cache."""
from __future__ import annotations

import hashlib
import io
import math
import os
import subprocess
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...audio import SAMPLE_RATE, ensure_ffmpeg_on_path, read_wav_bytes, resample_float32
from ..base import CancelToken, SpeakerRef
from ..drama3_prompt import with_speaker_tag
from .budget import MIB
from .resources import ResourceManager, _is_cuda_oom

MAX_REF_AUDIO_SECONDS = 45.0
REF_DURATION_MARGIN_SECONDS = 0.25
MAX_REF_CACHE_ENTRIES = 16
MAX_REF_CACHE_BYTES = 128 * MIB


class _RefDurationExceeded(ValueError):
    """Raised immediately when reference duration exceeds MAX_REF_AUDIO_SECONDS (never swallowed by fallback)."""


def _check_ref_duration(n_samples: int, sr: int, *, hint_exceeded: bool = False) -> None:
    dur_s = float(n_samples) / float(max(int(sr), 1))
    if hint_exceeded or dur_s > MAX_REF_AUDIO_SECONDS:
        raise _RefDurationExceeded(
            f"참조 음성이 너무 깁니다 ({dur_s:.1f}초 > 최대 {MAX_REF_AUDIO_SECONDS:.0f}초). "
            "3~15초 분량의 깔끔한 클립을 사용해 주세요."
        )


def _decode_wav_stream_bounded(stream: Any) -> Tuple[np.ndarray, int]:
    """Read WAV header FIRST and bound frame expansion to MAX_REF_AUDIO_SECONDS + margin (P1-11)."""
    with wave.open(stream, "rb") as w:
        sr = int(w.getframerate())
        nch = int(w.getnchannels())
        sw = int(w.getsampwidth())
        nframes = int(w.getnframes())
        if sr <= 0 or nch <= 0:
            raise ValueError("Invalid WAV header")
        # Reject immediately from header before allocating/reading sample data!
        if nframes > 0 and (float(nframes) / float(sr)) > MAX_REF_AUDIO_SECONDS:
            _check_ref_duration(nframes, sr, hint_exceeded=True)
        max_read = int(math.ceil((MAX_REF_AUDIO_SECONDS + REF_DURATION_MARGIN_SECONDS) * sr)) + 1
        to_read = min(nframes, max_read) if nframes > 0 else max_read
        raw = w.readframes(to_read)
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        pad = np.where((raw_u8[:, 2:3] & 0x80) != 0, np.uint8(0xFF), np.uint8(0x00))
        i32 = np.concatenate((raw_u8, pad), axis=1).view("<i4").reshape(-1)
        arr = i32.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    _check_ref_duration(int(arr.size), sr)
    return arr, sr


def _decode_ffmpeg_bounded(
    *,
    expected_sr: int,
    input_path: Optional[str] = None,
    input_bytes: Optional[bytes] = None,
) -> Optional[np.ndarray]:
    """Decode via ffmpeg with hard output duration `-t` AND byte read cap (P1-11)."""
    ffmpeg_bin = ensure_ffmpeg_on_path()
    if not ffmpeg_bin:
        return None
    cap_s = MAX_REF_AUDIO_SECONDS + REF_DURATION_MARGIN_SECONDS
    max_samples = int(math.ceil(cap_s * expected_sr)) + 1024
    max_out_bytes = max_samples * 4  # f32le = 4 bytes/sample

    in_arg = input_path if input_path is not None else "pipe:0"
    cmd = [
        ffmpeg_bin, "-v", "error",
        "-i", in_arg,
        "-t", f"{cap_s:.3f}",
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(int(expected_sr)),
        "pipe:1",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    chunks: List[bytes] = []
    total_read = 0
    truncated = False

    def _feed_stdin() -> None:
        assert proc.stdin is not None
        try:
            if input_bytes is not None:
                proc.stdin.write(input_bytes)
                proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    feeder: Optional[Any] = None
    if input_bytes is not None:
        import threading

        feeder = threading.Thread(target=_feed_stdin, name="say-a-ref-ff-in", daemon=True)
        feeder.start()

    try:
        assert proc.stdout is not None
        while True:
            rem = max_out_bytes + 4 - total_read
            if rem <= 0:
                truncated = True
                break
            blk = proc.stdout.read(min(65536, rem))
            if not blk:
                break
            chunks.append(blk)
            total_read += len(blk)
    finally:
        if truncated and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        else:
            try:
                proc.wait(timeout=30.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if feeder is not None:
            feeder.join(timeout=2.0)

    raw_out = b"".join(chunks)
    if not raw_out or (not truncated and proc.returncode != 0):
        return None
    usable = (len(raw_out) // 4) * 4
    arr = np.frombuffer(raw_out[:usable], dtype="<f4").copy()
    _check_ref_duration(int(arr.size), expected_sr, hint_exceeded=truncated)
    return arr


def tidy_ref_clip(wav_t: Any, sr: int = SAMPLE_RATE, top_db: float = 40.0, peak_target: float = 0.9, max_gain: float = 10.0) -> Any:
    """Trim leading/trailing silence (> top_db below peak RMS) and peak-normalize to 0.9 (matches Fish Space)."""
    import torch
    import torch.nn.functional as F

    _ = sr
    w = torch.nan_to_num(wav_t.float()).reshape(1, -1)
    if w.shape[-1] >= 1024:
        frame, hop = 1024, 256
        padded = F.pad(w.pow(2), (frame // 2, frame // 2))
        rms = padded.unfold(-1, frame, hop).mean(-1).sqrt()[0]
        thresh = rms.max().clamp(min=1e-5) * (10.0 ** (-top_db / 20.0))
        loud = (rms.clamp(min=1e-5) > thresh).nonzero(as_tuple=False).reshape(-1)
        if loud.numel() > 0:
            s0 = int(loud[0].item()) * hop
            s1 = min(int(w.shape[-1]), (int(loud[-1].item()) + 1) * hop)
            if s1 > s0:
                w = w[:, s0:s1]
    peak = float(w.abs().max().item())
    if peak > 0.0:
        w = w * min(float(max_gain), float(peak_target) / peak)
    return w.clamp(-1.0, 1.0)[0].contiguous()


def _decode_ref_bytes(raw: bytes, expected_sr: int) -> np.ndarray:
    """Decode in-memory audio bytes with bounded duration BEFORE expansion (zero disk writes, P1-11)."""
    arr: Optional[np.ndarray] = None
    sr = expected_sr
    if raw.startswith(b"RIFF"):
        try:
            arr, sr = _decode_wav_stream_bounded(io.BytesIO(raw))
        except _RefDurationExceeded:
            raise
        except Exception:
            arr = None
    if arr is None:
        arr = _decode_ffmpeg_bounded(expected_sr=expected_sr, input_bytes=raw)
        sr = int(expected_sr)
    if arr is None or arr.size == 0:
        raise ValueError("지원하지 않거나 손상된 인메모리 참조 음성 데이터입니다.")
    _check_ref_duration(int(arr.size), sr)
    if sr != expected_sr:
        arr, _ = resample_float32(arr, sr, expected_sr)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_ref_mono_torch(ref: SpeakerRef, expected_sr: int = SAMPLE_RATE) -> Any:
    """Load reference audio from in-memory `audio_bytes` (0 disk) or `audio_path` as bounded float32 1D tensor."""
    import torch

    if ref.audio_bytes is not None:
        return torch.from_numpy(_decode_ref_bytes(ref.audio_bytes, expected_sr))

    path = ref.audio_path or ""
    if not path or not os.path.isfile(path):
        raise ValueError("참조 음성 파일이 존재하지 않습니다.")

    arr: Optional[np.ndarray] = None
    sr: int = expected_sr
    try:
        arr, sr = _decode_wav_stream_bounded(path)
    except _RefDurationExceeded:
        raise
    except Exception:
        arr = None

    if arr is None:
        try:
            import soundfile as sf

            with sf.SoundFile(path, "r") as f:
                sr_sf = int(f.samplerate)
                if sr_sf <= 0:
                    raise ValueError("Invalid soundfile sample rate")
                if len(f) > 0 and (float(len(f)) / float(sr_sf)) > MAX_REF_AUDIO_SECONDS:
                    _check_ref_duration(len(f), sr_sf, hint_exceeded=True)
                max_frames = int(math.ceil((MAX_REF_AUDIO_SECONDS + REF_DURATION_MARGIN_SECONDS) * sr_sf)) + 1
                data_sf = f.read(frames=max_frames, dtype="float32", always_2d=True)
                arr = data_sf.mean(axis=1).astype(np.float32)
                sr = sr_sf
                _check_ref_duration(int(arr.size), sr)
        except _RefDurationExceeded:
            raise
        except Exception:
            arr = None

    if arr is None:
        try:
            import torchaudio

            sr_ta = expected_sr
            max_frames = int(math.ceil((MAX_REF_AUDIO_SECONDS + REF_DURATION_MARGIN_SECONDS) * 192000)) + 1
            if hasattr(torchaudio, "info"):
                info = torchaudio.info(path)
                if int(info.sample_rate) > 0:
                    sr_ta = int(info.sample_rate)
                    if int(info.num_frames) > 0 and (float(info.num_frames) / float(sr_ta)) > MAX_REF_AUDIO_SECONDS:
                        _check_ref_duration(int(info.num_frames), sr_ta, hint_exceeded=True)
                    max_frames = int(math.ceil((MAX_REF_AUDIO_SECONDS + REF_DURATION_MARGIN_SECONDS) * sr_ta)) + 1
            wav_ta, sr_loaded = torchaudio.load(path, frame_offset=0, num_frames=max_frames)
            wav_ta = wav_ta.mean(dim=0) if (wav_ta.ndim == 2 and wav_ta.shape[0] > 1) else wav_ta.reshape(-1)
            arr = wav_ta.detach().cpu().float().numpy()
            sr = int(sr_loaded)
            _check_ref_duration(int(arr.size), sr)
        except _RefDurationExceeded:
            raise
        except Exception:
            arr = None

    if arr is None:
        arr = _decode_ffmpeg_bounded(expected_sr=expected_sr, input_path=path)
        sr = int(expected_sr)

    if arr is None or arr.size == 0:
        raise ValueError(f"지원하지 않거나 손상된 참조 음성 파일입니다: {Path(path).name} (wav/mp3/ogg/flac/m4a 지원)")

    _check_ref_duration(int(arr.size), sr)
    if sr != expected_sr:
        arr, _ = resample_float32(arr, sr, expected_sr)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _ref_content_sha256(ref: SpeakerRef) -> str:
    h = hashlib.sha256()
    if ref.audio_bytes is not None:
        h.update(ref.audio_bytes)
        return h.hexdigest()
    assert ref.audio_path is not None
    with open(ref.audio_path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


class ReferenceEncoderCache:
    """Bounded ref-code LRU (capped by BOTH entry count AND byte size) with duration-aware admission."""

    def __init__(
        self,
        *,
        max_entries: int = MAX_REF_CACHE_ENTRIES,
        max_bytes: int = MAX_REF_CACHE_BYTES,
        transcriber: Optional[Callable[[np.ndarray, int, str, CancelToken], str]] = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(1, int(max_bytes))
        self._entries: "OrderedDict[Tuple[str, bool, int, str], Tuple[Any, int]]" = OrderedDict()
        self._total_bytes: int = 0
        self._transcriber = transcriber

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def _put(self, key: Tuple[str, bool, int, str], codes: Any) -> None:
        nbytes = int(codes.numel() * codes.element_size()) if hasattr(codes, "numel") else 1024
        if key in self._entries:
            _, old_b = self._entries.pop(key)
            self._total_bytes = max(0, self._total_bytes - old_b)
        while self._entries and (
            len(self._entries) >= self._max_entries or (self._total_bytes + nbytes) > self._max_bytes
        ):
            _, (_, ev_b) = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - ev_b)
        self._entries[key] = (codes, nbytes)
        self._total_bytes += nbytes

    def encode_refs(
        self,
        references: Sequence[SpeakerRef],
        *,
        codec: Any,
        resources: ResourceManager,
        tidy: bool = True,
        generation: int = 0,
        auto_transcribe: bool = False,
        cancel: Optional[CancelToken] = None,
    ) -> List[Tuple[str, Any]]:
        import torch

        tok = cancel or CancelToken()
        pref_dev = "cuda" if (resources.is_cuda and not resources.placement.codec_on_cpu) else "cpu"
        req_entries: List[Tuple[SpeakerRef, Tuple[str, bool, int, str], str]] = []
        local_codes: Dict[Tuple[str, bool, int, str], Any] = {}
        need_encode: List[Tuple[SpeakerRef, Tuple[str, bool, int, str]]] = []
        seen_miss: set = set()

        for r in references:
            has_data = (r.audio_bytes is not None) or (r.audio_path and os.path.isfile(r.audio_path))
            if not has_data:
                continue
            key = (_ref_content_sha256(r), bool(tidy), int(generation), pref_dev)
            req_entries.append((r, key, r.transcript or ""))
            if key in self._entries:
                self._entries.move_to_end(key)
                local_codes[key] = self._entries[key][0]
            elif key not in seen_miss:
                seen_miss.add(key)
                need_encode.append((r, key))

        transcribed_map: Dict[Tuple[str, bool, int, str], str] = {}
        if need_encode:
            loaded_wavs: List[Tuple[SpeakerRef, Tuple[str, bool, int, str], Any, float]] = []
            max_dur_s = 0.0
            for r, key in need_encode:
                if tok.is_set():
                    break
                wav_t = load_ref_mono_torch(r, SAMPLE_RATE)
                if tidy:
                    wav_t = tidy_ref_clip(wav_t, SAMPLE_RATE)
                n_samp = int(wav_t.numel()) if hasattr(wav_t, "numel") else (len(wav_t) if hasattr(wav_t, "__len__") else 0)
                dur_s = float(n_samp) / float(SAMPLE_RATE)
                max_dur_s = max(max_dur_s, dur_s)
                if auto_transcribe and not (r.transcript or "").strip() and self._transcriber is not None:
                    tr_out = self._transcriber(wav_t.cpu().numpy(), SAMPLE_RATE, r.lang, tok)
                    if tr_out and tr_out.strip():
                        transcribed_map[key] = tr_out.strip()
                loaded_wavs.append((r, key, wav_t, dur_s))

            enc_dev, moved_enc, _dec = resources.admit_encoder_for_refs(codec.model, max_dur_s)
            try:
                with torch.inference_mode():
                    for _r, key, wav_t, _dur_s in loaded_wavs:
                        if tok.is_set():
                            break
                        try:
                            codes = codec.model.encode(wav_t.unsqueeze(0).to(enc_dev))[0].cpu()
                        except BaseException as exc:
                            if getattr(enc_dev, "type", "cpu") != "cuda" or not _is_cuda_oom(exc):
                                raise
                            codec.model.to("cpu")
                            moved_enc = False
                            enc_dev = torch.device("cpu")
                            resources._empty_cache()
                            codes = codec.model.encode(wav_t.unsqueeze(0).to("cpu"))[0].cpu()
                        local_codes[key] = codes
                        self._put(key, codes)
                        del wav_t
            finally:
                resources.release_encoder(codec.model, moved_enc)

        out: List[Tuple[str, Any]] = []
        for r, key, orig_txt in req_entries:
            if key not in local_codes:
                continue
            final_txt = orig_txt if orig_txt.strip() else transcribed_map.get(key, "")
            out.append((with_speaker_tag(final_txt, int(r.speaker_id)), local_codes[key]))
        return out
