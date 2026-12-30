"""Thread-safe local voice library (/model CRUD) and reference staging with lease-safe deletion."""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException

from ..audio import SAMPLE_RATE, encode_wav_bytes, load_audio_44k_mono, read_wav_bytes
from ..backends.base import SpeakerRef
from ..config import MAX_REF_SEC, MAX_WAV_DECODE_SEC
from .security import (
    MAX_AUDIO_B64_BYTES,
    MAX_AUDIO_RAW_BYTES,
    MAX_DYNAMIC_VOICES,
    MAX_REF_TEXT_CHARS,
    MAX_REFS,
    MAX_VOICE_STORE_BYTES,
    infer_audio_ext,
    validate_audio_magic,
)

log = logging.getLogger("say_a.server.voices")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _slug_id(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return s[:48] or secrets.token_hex(8)


class VoiceModelStore:
    """Thread-safe local voice library backing Fish Audio `/model` CRUD & `reference_id`."""

    def __init__(self, allowed_ref_dir: Optional[Path] = None, voice_dir: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._ephemeral = voice_dir is None
        if voice_dir is not None:
            voice_dir.mkdir(parents=True, exist_ok=True)
            self._root = voice_dir.resolve()
        else:
            self._root = Path(tempfile.mkdtemp(prefix="say_a_voices_")).resolve()
        self._models: Dict[str, Dict[str, Any]] = {}
        self._dynamic_bytes: int = 0
        self._active_leases: Dict[str, int] = {}
        # Maps deleted model_id -> (directory_path, charged_bytes) while leases remain active.
        self._pending_delete_dirs: Dict[str, Tuple[Path, int]] = {}
        if allowed_ref_dir and allowed_ref_dir.is_dir():
            self._seed_from_ref_dir(allowed_ref_dir)

    def cleanup(self) -> None:
        with self._lock:
            pending = list(self._pending_delete_dirs.items())
            self._pending_delete_dirs.clear()
        freed_bytes = 0
        for _vid, (mdir, nbytes) in pending:
            if mdir.is_relative_to(self._root) and mdir.is_dir():
                shutil.rmtree(mdir, ignore_errors=True)
            if not mdir.exists():
                freed_bytes += nbytes
        with self._lock:
            self._dynamic_bytes = max(0, self._dynamic_bytes - freed_bytes)
        if self._ephemeral and self._root.is_dir():
            shutil.rmtree(self._root, ignore_errors=True)

    def _seed_from_ref_dir(self, ref_dir: Path) -> None:
        ref_root = ref_dir.resolve()
        manifest = (ref_root / "manifest.json").resolve()
        if manifest.is_relative_to(ref_root) and manifest.is_file():
            try:
                rows = json.loads(manifest.read_text(encoding="utf-8"))
                for row in rows:
                    fname = str(row.get("file", "")).strip()
                    cand = (ref_root / fname).resolve()
                    if fname and cand.is_relative_to(ref_root) and cand.is_file():
                        vid = str(row.get("id") or _slug_id(Path(fname).stem))
                        now = _utc_now_iso()
                        self._models[vid] = {
                            "_id": vid,
                            "type": "tts",
                            "title": str(row.get("label") or Path(fname).stem),
                            "description": str(row.get("description") or "Pre-loaded local reference voice"),
                            "visibility": "private",
                            "state": "trained",
                            "languages": [str(row.get("lang") or "auto")],
                            "tags": list(row.get("tags") or ["preset"]),
                            "created_at": now,
                            "updated_at": now,
                            "readonly": True,
                            "_bytes": 0,
                            "_samples": [
                                {
                                    "path": str(cand),
                                    "text": str(row.get("transcript", "")),
                                    "lang": str(row.get("lang") or "auto"),
                                }
                            ],
                        }
                return
            except Exception as exc:
                log.warning("Failed seeding VoiceModelStore from manifest.json: %s", exc)
        for wav in sorted(ref_root.glob("*.wav")):
            cand = wav.resolve()
            if not (cand.is_relative_to(ref_root) and cand.is_file()):
                continue
            vid = _slug_id(wav.stem)
            now = _utc_now_iso()
            self._models[vid] = {
                "_id": vid,
                "type": "tts",
                "title": wav.stem,
                "description": "Pre-loaded local reference voice",
                "visibility": "private",
                "state": "trained",
                "languages": ["auto"],
                "tags": ["preset"],
                "created_at": now,
                "updated_at": now,
                "readonly": True,
                "_bytes": 0,
                "_samples": [{"path": str(cand), "text": "", "lang": "auto"}],
            }

    @staticmethod
    def _public_view(item: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "_id": item["_id"],
            "type": item["type"],
            "title": item["title"],
            "description": item["description"],
            "visibility": item["visibility"],
            "state": item["state"],
            "languages": list(item["languages"]),
            "tags": list(item["tags"]),
            "samples": [{"title": Path(s["path"]).name, "text": s["text"]} for s in item["_samples"]],
            "created_at": item["created_at"],
            "updated_at": item["updated_at"],
        }

    def list_models(
        self,
        page_size: int = 20,
        page_number: int = 1,
        title: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            items = list(self._models.values())
        if title:
            q = title.strip().lower()
            items = [m for m in items if q in m["title"].lower() or q in m["_id"].lower()]
        if language:
            lq = language.strip().lower()
            items = [m for m in items if any(lq == x.lower() for x in m["languages"])]
        total = len(items)
        start = max(0, (page_number - 1) * page_size)
        page = items[start : start + page_size]
        return {"total": total, "items": [self._public_view(m) for m in page]}

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._models.get(model_id)
            return self._public_view(item) if item else None

    def resolve_speaker_ref(
        self,
        model_id: str,
        speaker_id: int,
        *,
        lease_ids: Optional[List[str]] = None,
    ) -> SpeakerRef:
        with self._lock:
            item = self._models.get(model_id)
            if not item or not item["_samples"]:
                raise HTTPException(status_code=404, detail=f"Voice model not found: {model_id!r}")
            s0 = dict(item["_samples"][0])
            if lease_ids is not None and not item.get("readonly"):
                self._active_leases[model_id] = self._active_leases.get(model_id, 0) + 1
                lease_ids.append(model_id)
        return SpeakerRef(
            speaker_id=speaker_id,
            audio_path=s0["path"],
            transcript=s0.get("text", ""),
            lang=s0.get("lang", "auto"),
        )

    def release_voice_leases(self, lease_ids: List[str]) -> None:
        if not lease_ids:
            return
        to_remove: List[Tuple[str, Path, int]] = []
        with self._lock:
            for vid in lease_ids:
                cur = self._active_leases.get(vid, 0) - 1
                if cur <= 0:
                    self._active_leases.pop(vid, None)
                    entry = self._pending_delete_dirs.pop(vid, None)
                    if entry is not None:
                        to_remove.append((vid, entry[0], entry[1]))
                else:
                    self._active_leases[vid] = cur
        freed_bytes = 0
        still_pending: List[Tuple[str, Path, int]] = []
        for vid, mdir, nbytes in to_remove:
            if mdir.is_relative_to(self._root) and mdir.is_dir():
                shutil.rmtree(mdir, ignore_errors=True)
            if not mdir.exists():
                freed_bytes += nbytes
            else:
                still_pending.append((vid, mdir, nbytes))
        if freed_bytes > 0 or still_pending:
            with self._lock:
                self._dynamic_bytes = max(0, self._dynamic_bytes - freed_bytes)
                for vid, mdir, nbytes in still_pending:
                    self._pending_delete_dirs[vid] = (mdir, nbytes)

    def create_model(
        self,
        title: str,
        audio_samples: List[Tuple[bytes, str]],
        description: str = "",
        visibility: str = "private",
        tags: Optional[List[str]] = None,
        languages: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not audio_samples:
            raise HTTPException(status_code=400, detail="At least one voice audio sample is required.")
        if len(audio_samples) > MAX_REFS:
            raise HTTPException(status_code=400, detail=f"At most {MAX_REFS} voice samples allowed per model.")
        added_bytes = 0
        for raw, _ in audio_samples:
            validate_audio_magic(raw)
            added_bytes += len(raw)

        with self._lock:
            dyn_count = (
                sum(1 for m in self._models.values() if not m.get("readonly"))
                + len(self._pending_delete_dirs)
            )
            if dyn_count >= MAX_DYNAMIC_VOICES:
                raise HTTPException(status_code=429, detail="Maximum local voice model limit reached.")
            if self._dynamic_bytes + added_bytes > MAX_VOICE_STORE_BYTES:
                raise HTTPException(status_code=429, detail="Local voice store byte quota exceeded.")
            vid = secrets.token_hex(16)
            mdir = (self._root / vid).resolve()
            saved_samples = []
            try:
                mdir.mkdir(parents=True, exist_ok=True)
                for idx, (raw, txt) in enumerate(audio_samples):
                    ext = infer_audio_ext(raw)
                    fp = mdir / f"sample_{idx}{ext}"
                    fp.write_bytes(raw)
                    saved_samples.append(
                        {
                            "path": str(fp),
                            "text": (txt or "")[:MAX_REF_TEXT_CHARS],
                            "lang": (languages[0] if languages else "auto"),
                        }
                    )
            except Exception:
                # Transactional rollback: remove partially written directory so disk & quota stay consistent (P1-13).
                if mdir.is_relative_to(self._root) and mdir.exists():
                    shutil.rmtree(mdir, ignore_errors=True)
                raise HTTPException(status_code=500, detail="Failed to store voice audio samples.")
            now = _utc_now_iso()
            item = {
                "_id": vid,
                "type": "tts",
                "title": (title or "Untitled Voice").strip()[:128],
                "description": (description or "").strip()[:1000],
                "visibility": visibility if visibility in ("public", "unlist", "private") else "private",
                "state": "trained",
                "languages": list(languages) if languages else ["auto"],
                "tags": [str(t)[:32] for t in (tags or [])[:16]],
                "created_at": now,
                "updated_at": now,
                "readonly": False,
                "_bytes": added_bytes,
                "_samples": saved_samples,
            }
            self._models[vid] = item
            self._dynamic_bytes += added_bytes
            return self._public_view(item)

    def patch_model(self, model_id: str, patch: Any) -> Dict[str, Any]:
        with self._lock:
            item = self._models.get(model_id)
            if not item:
                raise HTTPException(status_code=404, detail=f"Voice model not found: {model_id!r}")
            if item.get("readonly"):
                raise HTTPException(status_code=403, detail="Preset voice model is read-only.")
            if patch.title is not None:
                item["title"] = patch.title
            if patch.description is not None:
                item["description"] = patch.description
            if patch.visibility is not None:
                item["visibility"] = patch.visibility
            if patch.tags is not None:
                item["tags"] = [str(t)[:32] for t in patch.tags[:16]]
            item["updated_at"] = _utc_now_iso()
            return self._public_view(item)

    def delete_model(self, model_id: str) -> None:
        mdir_to_delete: Optional[Path] = None
        item_bytes = 0
        with self._lock:
            item = self._models.get(model_id)
            if not item:
                raise HTTPException(status_code=404, detail=f"Voice model not found: {model_id!r}")
            if item.get("readonly"):
                raise HTTPException(status_code=403, detail="Preset voice model is read-only.")
            del self._models[model_id]
            item_bytes = int(item.get("_bytes", 0))
            mdir = (self._root / model_id).resolve()
            if self._active_leases.get(model_id, 0) > 0:
                # Keep bytes and dynamic voice count charged until last lease releases & files are removed.
                self._pending_delete_dirs[model_id] = (mdir, item_bytes)
            else:
                mdir_to_delete = mdir
        if mdir_to_delete is not None:
            if mdir_to_delete.is_relative_to(self._root) and mdir_to_delete.is_dir():
                shutil.rmtree(mdir_to_delete, ignore_errors=True)
            with self._lock:
                if not mdir_to_delete.exists():
                    self._dynamic_bytes = max(0, self._dynamic_bytes - item_bytes)
                else:
                    self._pending_delete_dirs[model_id] = (mdir_to_delete, item_bytes)


def _trim_audio_to_temp_wav(
    resolved_path: Optional[str],
    raw: Optional[bytes],
    start_sec: Optional[float],
    end_sec: Optional[float],
    temp_files: List[str],
) -> Tuple[str, bytes]:
    """Slice reference audio to `[start_sec, end_sec]` and return `(temp_wav_path, wav_bytes)`."""
    s = float(start_sec) if start_sec is not None else 0.0
    e = float(end_sec) if end_sec is not None else 0.0
    if s < 0.0 or e < 0.0 or (e > 0.0 and e <= s):
        raise HTTPException(
            status_code=400,
            detail="Invalid reference trim range: require 0 <= start_sec < end_sec.",
        )

    is_wav = bool((raw is not None and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE") or (
        resolved_path and resolved_path.lower().endswith(".wav")
    ))
    try:
        if is_wav:
            if raw is not None:
                if len(raw) > MAX_AUDIO_RAW_BYTES:
                    raise HTTPException(status_code=413, detail="Reference audio exceeds size limit.")
                wav_src = raw
            else:
                p = Path(str(resolved_path))
                if not p.is_file():
                    raise HTTPException(status_code=400, detail="Reference audio file not found.")
                if p.stat().st_size > MAX_AUDIO_RAW_BYTES:
                    raise HTTPException(status_code=413, detail="Reference audio file exceeds size limit.")
                wav_src = p.read_bytes()
            audio, sr = read_wav_bytes(wav_src)
        else:
            if not resolved_path:
                raise RuntimeError("Missing audio path for non-WAV trim decode.")
            p = Path(str(resolved_path))
            if not p.is_file():
                raise HTTPException(status_code=400, detail="Reference audio file not found.")
            if p.stat().st_size > MAX_AUDIO_RAW_BYTES:
                raise HTTPException(status_code=413, detail="Reference audio file exceeds size limit.")
            audio = load_audio_44k_mono(resolved_path, max_sec=MAX_WAV_DECODE_SEC)
            sr = SAMPLE_RATE
    except HTTPException:
        raise
    except Exception:
        log.warning("Failed to decode reference audio for trimming", exc_info=True)
        raise HTTPException(status_code=400, detail="Failed to decode reference audio for trimming.")

    n = len(audio)
    dur_s = n / float(max(sr, 1))
    s_clamped = min(s, dur_s)
    e_clamped = min(e, dur_s) if e > 0.0 else dur_s
    i0 = min(n, int(round(s_clamped * sr))) if s_clamped > 0.0 else 0
    i1 = min(n, int(round(e_clamped * sr))) if e > 0.0 else n
    if i1 <= i0 or (i1 - i0) < int(sr * 0.2):
        raise HTTPException(status_code=400, detail="Trimmed reference audio is shorter than 0.2s.")
    max_samples = int(round(sr * MAX_REF_SEC))
    sliced = audio[i0 : min(i1, i0 + max_samples)]
    trimmed_bytes = encode_wav_bytes(sliced, sr)
    fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    temp_files.append(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tf:
            tf.write(trimmed_bytes)
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to stage trimmed reference audio.")
    return tmp_name, trimmed_bytes


def cleanup_files(files: List[str]) -> None:
    for tf in files:
        try:
            if os.path.exists(tf):
                os.remove(tf)
        except OSError:
            pass


def prepare_fish_refs(
    req: Any,
    allowed_ref_dir: Optional[Path],
    voice_store: VoiceModelStore,
) -> Tuple[List[SpeakerRef], List[str], List[str]]:
    """Stage references for a Fish API request. Returns `(refs, temp_files, voice_lease_ids)`."""
    if req.reference_id and req.references:
        raise HTTPException(status_code=400, detail="Do not combine reference_id and references in the same request.")

    temp_files: List[str] = []
    voice_leases: List[str] = []
    refs: List[SpeakerRef] = []

    if req.reference_id:
        ids = req.reference_id if isinstance(req.reference_id, list) else [req.reference_id]
        try:
            for idx, vid in enumerate(ids):
                refs.append(voice_store.resolve_speaker_ref(vid, speaker_id=idx, lease_ids=voice_leases))
        except Exception:
            voice_store.release_voice_leases(voice_leases)
            raise
        return refs, temp_files, voice_leases

    try:
        for idx, r in enumerate(req.references):
            sid = int(r.speaker_id) if r.speaker_id is not None else idx
            resolved_path: Optional[str] = None
            raw: Optional[bytes] = None

            if r.audio_path:
                if not allowed_ref_dir:
                    raise HTTPException(
                        status_code=403,
                        detail="Server-side audio_path is disabled; send inline audio bytes or base64.",
                    )
                cand = (allowed_ref_dir / r.audio_path).resolve()
                if not cand.is_relative_to(allowed_ref_dir) or not cand.is_file():
                    raise HTTPException(status_code=403, detail="Reference audio_path outside allowed directory.")
                resolved_path = str(cand)
            elif r.audio is not None:
                if isinstance(r.audio, (bytes, bytearray)):
                    raw = bytes(r.audio)
                elif isinstance(r.audio, str):
                    if len(r.audio) > MAX_AUDIO_B64_BYTES:
                        raise HTTPException(status_code=413, detail="Reference audio base64 exceeds limit.")
                    try:
                        raw = base64.b64decode(r.audio, validate=True)
                    except Exception:
                        raise HTTPException(status_code=400, detail="Invalid base64 in references[].audio.")
            elif r.audio_base64:
                try:
                    raw = base64.b64decode(r.audio_base64, validate=True)
                except Exception:
                    raise HTTPException(status_code=400, detail="Invalid base64 in references[].audio_base64.")

            if raw is not None:
                validate_audio_magic(raw)
                ext = infer_audio_ext(raw)
                fd, tmp_name = tempfile.mkstemp(suffix=ext)
                temp_files.append(tmp_name)
                with os.fdopen(fd, "wb") as tf:
                    tf.write(raw)
                resolved_path = tmp_name

            if resolved_path or raw is not None:
                r_start = getattr(r, "start_sec", None)
                r_end = getattr(r, "end_sec", None)
                if (r_start is not None and float(r_start) > 0.0) or (r_end is not None and float(r_end) > 0.0):
                    trimmed_path, trimmed_bytes = _trim_audio_to_temp_wav(
                        resolved_path, raw, r_start, r_end, temp_files
                    )
                    resolved_path = trimmed_path
                    raw = trimmed_bytes
                refs.append(
                    SpeakerRef(
                        speaker_id=sid,
                        audio_path=resolved_path,
                        transcript=r.text,
                        lang=r.lang,
                        audio_bytes=raw,
                    )
                )
    except Exception:
        cleanup_files(temp_files)
        voice_store.release_voice_leases(voice_leases)
        raise
    return refs, temp_files, voice_leases
