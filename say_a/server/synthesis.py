# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""Single-request Fish/OpenAI TTS synthesis orchestration (off-loop streaming & offline)."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, List, Optional, Tuple

from fastapi import HTTPException
from fastapi.responses import Response

from .. import __app_name__
from ..audio import ensure_ffmpeg_on_path
from ..backends.base import CancelToken, Outcome, PCM, SpeakerRef, SynthesisRequest
from ..config import PYTHON_DEFAULT_SEED
from .jobs import JobManager, OwnedStreamingResponse, WireEncoder
from .schemas import FishTTSRequest
from .security import safe_header_val, sanitize_request_extra
from .voices import VoiceModelStore, cleanup_files, prepare_fish_refs

log = logging.getLogger("say_a.server.synthesis")


def to_synth_request(req: FishTTSRequest, refs: List[SpeakerRef], model_hdr: str) -> SynthesisRequest:
    ext = sanitize_request_extra(req.extra)
    ext.setdefault("fish_model", model_hdr)
    ext.setdefault("chunk_length", req.chunk_length)
    ext.setdefault("normalize", req.normalize)
    ext.setdefault("latency", req.latency)
    ext.setdefault("repetition_penalty", req.repetition_penalty)
    return SynthesisRequest(
        script=req.text,
        references=refs,
        language=req.language,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        max_new_tokens=req.max_new_tokens,
        seed=PYTHON_DEFAULT_SEED if req.seed is None else int(req.seed),
        stream=req.is_streaming(),
        speaker_mode=req.speaker_mode,
        voice_guidance=req.voice_guidance,
        batch_size=req.batch_size,
        extra=ext,
    )


async def ensure_requested_model(
    state: Any,
    explicit_model: Optional[str],
    default_label: str,
) -> Tuple[str, bool, Optional[int]]:
    """Switch active model if `explicit_model` targets a different model; sanitize errors (P1-11)."""
    if not explicit_model or not explicit_model.strip():
        return (default_label, False, None)
    try:
        switched_model, _switched_be, model_switched, ensured_gen = await asyncio.to_thread(
            state.ensure_model_for_request,
            explicit_model.strip(),
        )
        return (switched_model or default_label, bool(model_switched), ensured_gen)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError:
        log.exception("Model switch failed for selector %r", explicit_model)
        raise HTTPException(status_code=409, detail="Model switch failed or server busy (check server logs).")
    except Exception:
        log.exception("Unexpected error during model switch for selector %r", explicit_model)
        raise HTTPException(status_code=500, detail="Internal model switch error (check server logs).")


async def execute_tts(
    state: Any,
    voice_store: VoiceModelStore,
    job_manager: JobManager,
    req: FishTTSRequest,
    model_hdr: str,
    *,
    explicit_model: Optional[str] = None,
    expected_gen: Optional[int] = None,
    pre_staged_refs: Optional[List[SpeakerRef]] = None,
) -> Response:
    if req.format in ("mp3", "opus") and ensure_ffmpeg_on_path() is None:
        raise HTTPException(
            status_code=400,
            detail=f"ffmpeg is required to encode format={req.format!r} (use format='wav' or 'pcm', or install imageio-ffmpeg).",
        )

    active_model_label, model_switched, ensured_gen = await ensure_requested_model(
        state, explicit_model, model_hdr
    )
    pinned_gen = ensured_gen if ensured_gen is not None else expected_gen
    safe_model_hdr = safe_header_val(active_model_label)

    if pre_staged_refs is not None:
        refs = pre_staged_refs
        temp_files: List[str] = []
        voice_leases: List[str] = []
    else:
        refs, temp_files, voice_leases = await asyncio.to_thread(
            prepare_fish_refs, req, state.cfg.allowed_ref_dir, voice_store
        )

    sreq = to_synth_request(req, refs, model_hdr)
    spd = req.prosody.speed if req.prosody else 1.0
    vol = req.prosody.volume if req.prosody else 0.0
    encoder = WireEncoder(
        fmt=req.format,
        target_sample_rate=req.sample_rate,
        mp3_bitrate=req.mp3_bitrate,
        opus_bitrate=req.opus_bitrate,
        speed=spd,
        volume_db=vol,
    )

    def _cleanup_refs() -> None:
        cleanup_files(temp_files)
        voice_store.release_voice_leases(voice_leases)

    if req.is_streaming():
        tok = CancelToken()
        job = await job_manager.open_stream(
            sreq,
            cancel=tok,
            timeout=30.0,
            expected_gen=pinned_gen,
            on_cleanup=_cleanup_refs,
        )

        async def _body_iter() -> AsyncIterator[bytes]:
            try:
                async for ev in job.events():
                    if isinstance(ev, PCM):
                        chunk_bytes = await encoder.push_async(ev)
                        if chunk_bytes:
                            yield chunk_bytes
                    elif isinstance(ev, Outcome):
                        if ev.status == "failed":
                            log.warning("Streaming /v1/tts ended with failure: %s", ev.reason)
                            raise RuntimeError(ev.reason or "Synthesis failed")
                tail_bytes = await encoder.finalize_async()
                if tail_bytes:
                    yield tail_bytes
            finally:
                await encoder.close_async()

        async def _close_stream() -> None:
            try:
                await job.aclose()
            finally:
                await encoder.close_async()

        return OwnedStreamingResponse(
            _body_iter(),
            on_close=_close_stream,
            cancel_token=tok,
            on_abandon=job.abandon,
            media_type=encoder.media_type,
            headers={
                "X-App": safe_header_val(__app_name__),
                "X-Model": safe_model_hdr,
                "X-Backend": safe_header_val(job.backend_name),
                "X-Model-Switched": "true" if model_switched else "false",
                "X-Streaming": "true",
            },
        )

    try:
        backend, sr, audio, outcome = await job_manager.run_offline(
            sreq,
            timeout=30.0,
            expected_gen=pinned_gen,
            on_cleanup=_cleanup_refs,
        )
        if outcome.status == "failed":
            if outcome.metrics.get("error_kind") == "value":
                raise HTTPException(status_code=422, detail=outcome.reason)
            raise HTTPException(status_code=500, detail="Internal synthesis error (check server logs).")
        if outcome.status == "cancelled":
            raise HTTPException(status_code=499, detail=outcome.reason or "Synthesis cancelled.")
        payload, media_type, out_sr = await encoder.encode_full_async(sr, audio)
        dur_s = len(audio) / float(max(sr, 1))
        el_s = max(1e-6, float(outcome.metrics.get("elapsed_s") or 1e-6))
        rtf = round(float(outcome.metrics.get("rtf") or (el_s / max(dur_s, 1e-6))), 3)
        rt_mult = round(float(outcome.metrics.get("rt_mult") or (dur_s / el_s)), 3)
        return Response(
            content=payload,
            media_type=media_type,
            headers={
                "X-App": safe_header_val(__app_name__),
                "X-Model": safe_model_hdr,
                "X-Backend": safe_header_val(backend.name),
                "X-Model-Switched": "true" if model_switched else "false",
                "X-Outcome-Status": safe_header_val(outcome.status),
                "X-Audio-Duration": str(round(dur_s, 3)),
                "X-Sample-Rate": str(out_sr),
                "X-RTF": str(rtf),
                "X-RT-Multiplier": str(rt_mult),
                "X-Streaming": "false",
            },
        )
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception:
        log.exception("Fish Audio /v1/tts synthesis failed")
        raise HTTPException(status_code=500, detail="Internal synthesis error (check server logs).")
