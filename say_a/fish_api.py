# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
#
# Licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
# International License (CC BY-NC-SA 4.0 — see LICENSE and NOTICE in repository root).
"""Fish Audio API-Compatible Router Facade for Say-A (CC BY-NC-SA 4.0, 0-PyTorch).

Implements the official Fish Audio HTTP & WebSocket contract 1-to-1:
  - POST /v1/tts          (JSON & MessagePack; `model` header; mp3/wav/pcm/opus; streaming)
  - POST /v1/tts/batch    (single-lease 1..32 sequential batch synthesis)
  - WS   /v1/tts/live     (MessagePack & JSON bidirectional streaming via `server.live`)
  - GET/POST/PATCH/DELETE /model  (local voice model registry via `server.voices`)
  - GET  /v1/health, /health, /v1/models, /v1/diagnostics, /v1/memory*
  - POST /v1/audio/speech (OpenAI TTS convenience alias)
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import ValidationError

from . import __app_name__, __version__
from .hardware import get_system_ram_gib
from .server.batch import execute_batch_tts
from .server.jobs import JobManager
from .server.live import register_live_ws_route
from .server.msgpack import pack_msgpack, unpack_msgpack
from .server.schemas import (
    FISH_AUDIO_MODEL_ALIASES,
    FishBatchItem,
    FishBatchTTSRequest,
    FishModelPatchRequest,
    FishProsody,
    FishReferenceAudio,
    FishTTSRequest,
    MemoryClearCacheRequest,
    MemoryReloadRequest,
    MemoryUnloadRequest,
    OpenAISpeechCompatRequest,
)
from .server.security import (
    ALLOWED_AUDIO_MAGICS,
    ALLOWED_SAMPLE_RATES,
    MAX_AUDIO_B64_BYTES,
    MAX_AUDIO_RAW_BYTES,
    MAX_BODY_BYTES,
    MAX_DYNAMIC_VOICES,
    MAX_REF_TEXT_CHARS,
    MAX_REFS,
    MAX_TEXT_CHARS,
    read_bounded_body,
    read_bounded_multipart_form,
    sanitize_request_extra,
    validate_audio_magic,
)
from .server.synthesis import execute_tts, to_synth_request
from .server.voices import VoiceModelStore, prepare_fish_refs

log = logging.getLogger("say_a.fish_api")


def register_fish_audio_routes(api: FastAPI, state: Any, voice_store: VoiceModelStore, require_auth: Any) -> None:
    cfg = state.cfg
    job_manager = JobManager(state)

    # ----- 1. Health & Model Discovery -----

    def _health_payload() -> Dict[str, Any]:
        return {
            "app": __app_name__,
            "version": __version__,
            "status": "ok",
            "api_spec": "fish-audio-v1",
            "loaded": state.backend.loaded,
            "backend": state.backend.name,
            "license": state.backend.license_tag,
            "auth_enabled": bool(cfg.api_key),
            "device": state.plan.device_label,
            "preset": state.plan.preset,
        }

    @api.get("/health")
    def health():
        return _health_payload()

    @api.get("/v1/health")
    def v1_health():
        return _health_payload()

    @api.get("/v1/models", dependencies=[Depends(require_auth)])
    def v1_models():
        status = state.memory_status()
        data = state.list_available_models()
        seen_ids = {str(item.get("id", "")) for item in data}
        for alias in FISH_AUDIO_MODEL_ALIASES:
            if alias not in seen_ids:
                data.append({
                    "id": alias,
                    "object": "model",
                    "owned_by": "fish-audio-compat",
                    "backend": "active",
                    "loaded": False,
                })
        return {
            "object": "list",
            "active_model": status.get("model_name") or "",
            "active_backend": status.get("backend") or "",
            "data": data,
        }

    @api.get("/v1/diagnostics", dependencies=[Depends(require_auth)])
    def v1_diagnostics():
        tot_ram, avail_ram = get_system_ram_gib()
        return {
            "app": __app_name__,
            "version": __version__,
            "api_spec": "fish-audio-v1",
            "ram_total_gib": round(tot_ram, 2),
            "ram_available_gib": round(avail_ram, 2),
            "devices": [d.__dict__ for d in state.devices],
            "active_backend": state.backend.name,
            "active_preset": state.plan.preset,
            "notes": state.plan.notes,
            "allowed_models": state.list_allowed_models(),
        }

    # ----- 1b. Memory & VRAM Management (`/v1/memory*`, API/MCP-friendly) -----

    @api.get("/v1/memory", dependencies=[Depends(require_auth)])
    async def v1_memory_status():
        return await asyncio.to_thread(state.memory_status)

    @api.post("/v1/memory/clear_cache", dependencies=[Depends(require_auth)])
    async def v1_memory_clear_cache(req: Optional[MemoryClearCacheRequest] = None):
        opts = req or MemoryClearCacheRequest()
        try:
            res = await asyncio.to_thread(
                state.clear_caches,
                clear_prefix=opts.clear_prefix,
                clear_refs=opts.clear_refs,
                release_runner=opts.release_runner,
                timeout=opts.timeout,
            )
            status = await asyncio.to_thread(state.memory_status)
            return {"ok": True, "result": res, "memory": status}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @api.post("/v1/memory/unload", dependencies=[Depends(require_auth)])
    async def v1_memory_unload(req: Optional[MemoryUnloadRequest] = None):
        opts = req or MemoryUnloadRequest()
        try:
            msg = await asyncio.to_thread(state.unload, opts.timeout)
            status = await asyncio.to_thread(state.memory_status)
            return {"ok": True, "message": msg, "memory": status}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @api.post("/v1/memory/reload", dependencies=[Depends(require_auth)])
    async def v1_memory_reload(req: Optional[MemoryReloadRequest] = None):
        opts = req or MemoryReloadRequest()
        try:
            msg = await asyncio.to_thread(
                state.reload_with_memory,
                memory_mode=opts.memory_mode,
                vram_budget_gib=opts.vram_budget_gib,
                clear_vram_budget=opts.clear_vram_budget,
                model_name=opts.model_name,
                dev_str=opts.device,
                backend_sel=opts.backend,
                family=opts.family,
                pin_experts=opts.pin_experts,
            )
            status = await asyncio.to_thread(state.memory_status)
            return {"ok": True, "message": msg, "memory": status}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError:
            log.exception("/v1/memory/reload failed")
            raise HTTPException(status_code=409, detail="Model reload failed or server busy (check server logs).")

    # ----- 2. Official Fish Audio POST /v1/tts & POST /v1/tts/batch -----

    @api.post("/v1/tts", dependencies=[Depends(require_auth)])
    async def v1_tts(
        request: Request,
        model: Optional[str] = Header(default=None),
    ):
        raw_body = await read_bounded_body(request, MAX_BODY_BYTES)
        if not raw_body:
            raise HTTPException(status_code=400, detail="Empty request body.")

        ctype = (request.headers.get("content-type") or "application/json").lower()
        try:
            if "msgpack" in ctype or "x-msgpack" in ctype:
                data = unpack_msgpack(raw_body)
            else:
                data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="Malformed JSON or MessagePack payload.")

        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="Request payload must be a JSON/MessagePack object.")

        try:
            req = FishTTSRequest.model_validate(data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_context=False, include_input=False))

        explicit_model = (req.model or model or "").strip() or None
        model_hdr = explicit_model or "drama-3"
        return await execute_tts(
            state, voice_store, job_manager, req, model_hdr, explicit_model=explicit_model
        )

    @api.post("/v1/tts/batch", dependencies=[Depends(require_auth)])
    async def v1_tts_batch(
        request: Request,
        model: Optional[str] = Header(default=None),
    ):
        raw_body = await read_bounded_body(request, MAX_BODY_BYTES)
        if not raw_body:
            raise HTTPException(status_code=400, detail="Empty request body.")
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="Malformed JSON payload.")
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="Request payload must be a JSON object.")
        try:
            breq = FishBatchTTSRequest.model_validate(data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_context=False, include_input=False))

        explicit_model = (breq.model or model or "").strip() or None
        return await execute_batch_tts(
            state, voice_store, job_manager, breq, explicit_model=explicit_model
        )

    # ----- 3. Official Fish Audio WebSocket WS /v1/tts/live -----

    register_live_ws_route(
        api,
        state,
        voice_store,
        job_manager,
        validate_tts_request=FishTTSRequest.model_validate,
        to_synth_request=to_synth_request,
    )

    # ----- 4. Official Fish Audio Voice Model Management (`/model`) -----

    @api.get("/model", dependencies=[Depends(require_auth)])
    def list_voice_models(
        page_size: int = Query(default=20, ge=1, le=100),
        page_number: int = Query(default=1, ge=1),
        title: Optional[str] = Query(default=None, max_length=128),
        language: Optional[str] = Query(default=None, max_length=16),
    ):
        return voice_store.list_models(page_size=page_size, page_number=page_number, title=title, language=language)

    @api.post("/model", status_code=201, dependencies=[Depends(require_auth)])
    async def create_voice_model(request: Request):
        ctype = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in ctype:
            form = await read_bounded_multipart_form(
                request,
                max_bytes=MAX_BODY_BYTES,
                max_files=MAX_REFS,
                max_fields=64,
                max_part_size=MAX_AUDIO_RAW_BYTES,
            )
            title = str(form.get("title") or "Untitled Voice")
            description = str(form.get("description") or "")
            visibility = str(form.get("visibility") or "private")
            tags = [str(t) for t in form.getlist("tags") if str(t).strip()]
            texts = [str(t) for t in form.getlist("texts")]
            voices = form.getlist("voices")
            if len(voices) > MAX_REFS:
                raise HTTPException(status_code=400, detail=f"At most {MAX_REFS} voice samples allowed per model.")
            audio_samples: List[Tuple[bytes, str]] = []
            agg_bytes = 0
            for idx, v in enumerate(voices):
                if hasattr(v, "read"):
                    raw = await v.read(MAX_AUDIO_RAW_BYTES + 1)
                    if len(raw) > MAX_AUDIO_RAW_BYTES:
                        raise HTTPException(status_code=413, detail="Reference audio exceeds 15 MiB limit.")
                    agg_bytes += len(raw)
                    if agg_bytes > MAX_BODY_BYTES:
                        raise HTTPException(status_code=413, detail="Request body exceeds 32 MiB limit.")
                    txt = texts[idx] if idx < len(texts) else ""
                    audio_samples.append((raw, txt))
            return voice_store.create_model(
                title=title,
                audio_samples=audio_samples,
                description=description,
                visibility=visibility,
                tags=tags,
            )

        raw_body = await read_bounded_body(request, MAX_BODY_BYTES)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="Expected multipart/form-data or JSON body.")
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="Body must be a JSON object.")

        voices_in = body.get("voices") or body.get("references") or []
        texts_in = body.get("texts") or []
        audio_samples = []
        for idx, v in enumerate(voices_in):
            if isinstance(v, dict):
                b64 = v.get("audio") or v.get("audio_base64") or ""
                txt = str(v.get("text") or (texts_in[idx] if idx < len(texts_in) else ""))
            else:
                b64 = str(v)
                txt = str(texts_in[idx] if idx < len(texts_in) else "")
            try:
                raw = base64.b64decode(b64, validate=True)
            except Exception:
                raise HTTPException(status_code=400, detail=f"Invalid base64 voice sample at index {idx}.")
            audio_samples.append((raw, txt))

        return voice_store.create_model(
            title=str(body.get("title") or "Untitled Voice"),
            audio_samples=audio_samples,
            description=str(body.get("description") or ""),
            visibility=str(body.get("visibility") or "private"),
            tags=list(body.get("tags") or []),
            languages=list(body.get("languages") or []) or None,
        )

    @api.get("/model/{model_id}", dependencies=[Depends(require_auth)])
    def get_voice_model(model_id: str):
        item = voice_store.get_model(model_id)
        if not item:
            raise HTTPException(status_code=404, detail=f"Voice model not found: {model_id!r}")
        return item

    @api.patch("/model/{model_id}", dependencies=[Depends(require_auth)])
    def patch_voice_model(model_id: str, patch: FishModelPatchRequest):
        return voice_store.patch_model(model_id, patch)

    @api.delete("/model/{model_id}", status_code=204, dependencies=[Depends(require_auth)])
    def delete_voice_model(model_id: str):
        voice_store.delete_model(model_id)
        return Response(status_code=204)

    # ----- 5. OpenAI `/v1/audio/speech` Convenience Alias -----

    @api.post("/v1/audio/speech", dependencies=[Depends(require_auth)])
    async def v1_audio_speech(request: Request):
        raw_body = await read_bounded_body(request, MAX_BODY_BYTES)
        if not raw_body:
            raise HTTPException(status_code=400, detail="Empty request body.")
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="Malformed JSON payload.")
        if not isinstance(data, dict):
            raise HTTPException(status_code=422, detail="Request payload must be a JSON object.")
        try:
            req = OpenAISpeechCompatRequest.model_validate(data)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_context=False, include_input=False))
        extra = sanitize_request_extra({"irodori": req.irodori}) if req.irodori else {}
        ref_id = req.voice if (req.voice and not req.references and voice_store.get_model(req.voice)) else None
        fish_req = FishTTSRequest(
            text=req.input,
            format=req.response_format,
            references=req.references,
            reference_id=ref_id,
            temperature=req.temperature,
            seed=req.seed,
            streaming=req.stream,
            prosody=FishProsody(speed=req.speed, volume=0.0),
            speaker_mode=req.speaker_mode,
            voice_guidance=req.voice_guidance,
            batch_size=req.batch_size,
            extra=extra,
        )
        explicit_model = (req.model or "").strip() or None
        return await execute_tts(
            state,
            voice_store,
            job_manager,
            fish_req,
            model_hdr=req.model or "drama-3",
            explicit_model=explicit_model,
        )


__all__ = [
    "ALLOWED_AUDIO_MAGICS",
    "ALLOWED_SAMPLE_RATES",
    "FISH_AUDIO_MODEL_ALIASES",
    "MAX_AUDIO_B64_BYTES",
    "MAX_AUDIO_RAW_BYTES",
    "MAX_BODY_BYTES",
    "MAX_DYNAMIC_VOICES",
    "MAX_REF_TEXT_CHARS",
    "MAX_REFS",
    "MAX_TEXT_CHARS",
    "FishBatchItem",
    "FishBatchTTSRequest",
    "FishModelPatchRequest",
    "FishProsody",
    "FishReferenceAudio",
    "FishTTSRequest",
    "OpenAISpeechCompatRequest",
    "VoiceModelStore",
    "pack_msgpack",
    "prepare_fish_refs",
    "register_fish_audio_routes",
    "unpack_msgpack",
    "validate_audio_magic",
]
