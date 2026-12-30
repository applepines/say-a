# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""Deadlock-free, cancellation-safe single-lease batch TTS execution (`POST /v1/tts/batch`)."""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from ..audio import ensure_ffmpeg_on_path
from ..backends.base import BaseTTSBackend, CancelToken, SpeakerRef, collect_events
from ..config import MAX_BATCH_AUDIO_BYTES
from .jobs import JobManager, WireEncoder
from .schemas import FishBatchItem, FishBatchTTSRequest, FishTTSRequest
from .synthesis import ensure_requested_model, to_synth_request
from .voices import VoiceModelStore, cleanup_files, prepare_fish_refs

log = logging.getLogger("say_a.server.batch")


async def execute_batch_tts(
    state: Any,
    voice_store: VoiceModelStore,
    job_manager: JobManager,
    breq: FishBatchTTSRequest,
    *,
    explicit_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a 1..32 item batch holding ONE single BackendLease (fixes P0-02, P0-03, P0-04, P0-05)."""
    if breq.format in ("mp3", "opus") and ensure_ffmpeg_on_path() is None:
        raise HTTPException(
            status_code=400,
            detail=f"ffmpeg is required to encode format={breq.format!r} (use format='wav' or 'pcm', or install imageio-ffmpeg).",
        )

    active_model_label, model_switched, ensured_gen = await ensure_requested_model(
        state, explicit_model, explicit_model or "drama-3"
    )
    pinned_gen = ensured_gen if ensured_gen is not None else state.backend_generation

    spd = breq.prosody.speed if breq.prosody else 1.0
    vol = breq.prosody.volume if breq.prosody else 0.0

    def _run_items_on_leased_backend(
        backend: BaseTTSBackend,
        _gen: int,
        cancel: CancelToken,
    ) -> Dict[str, Any]:
        # Stage shared refs inside the batch worker so cancellation can NEVER orphan temp files or voice leases (P1).
        shared_refs: List[SpeakerRef] = []
        shared_temp_files: List[str] = []
        shared_leases: List[str] = []
        try:
            if breq.references or breq.reference_id:
                shared_refs, shared_temp_files, shared_leases = prepare_fish_refs(
                    breq, state.cfg.allowed_ref_dir, voice_store
                )

            t0 = time.perf_counter()
            results: List[Dict[str, Any]] = []
            total_audio_s = 0.0
            total_out_bytes = 0
            budget_exhausted = False
            succeeded = 0
            incomplete = 0

            for idx, item in enumerate(breq.items):
                assert isinstance(item, FishBatchItem)
                if cancel.is_set():
                    results.append({"index": idx, "ok": False, "status": "cancelled", "error": "cancelled"})
                    continue
                if budget_exhausted:
                    results.append({
                        "index": idx,
                        "ok": False,
                        "status": "failed",
                        "error": f"Batch cumulative audio output budget ({MAX_BATCH_AUDIO_BYTES // (1024 * 1024)} MiB) exceeded.",
                    })
                    continue

                item_temp_files: List[str] = []
                item_voice_leases: List[str] = []
                try:
                    item_has_custom_refs = (item.references is not None) or (item.reference_id is not None)
                    sub_req = FishTTSRequest(
                        text=item.text,
                        model=None,
                        format=breq.format,
                        mp3_bitrate=breq.mp3_bitrate,
                        opus_bitrate=breq.opus_bitrate,
                        sample_rate=breq.sample_rate,
                        references=(item.references if item.references is not None else []),
                        reference_id=(item.reference_id if item.reference_id is not None else None),
                        streaming=False,
                        max_new_tokens=item.max_new_tokens if item.max_new_tokens is not None else breq.max_new_tokens,
                        top_p=item.top_p if item.top_p is not None else breq.top_p,
                        repetition_penalty=breq.repetition_penalty,
                        temperature=item.temperature if item.temperature is not None else breq.temperature,
                        top_k=item.top_k if item.top_k is not None else breq.top_k,
                        seed=item.seed,
                        prosody=breq.prosody,
                        speaker_mode=breq.speaker_mode,
                        voice_guidance=breq.voice_guidance,
                        language=breq.language,
                        extra=breq.extra,
                    )
                    if item_has_custom_refs:
                        use_refs, item_temp_files, item_voice_leases = prepare_fish_refs(
                            sub_req, state.cfg.allowed_ref_dir, voice_store
                        )
                    else:
                        use_refs = shared_refs

                    sreq = to_synth_request(sub_req, use_refs, active_model_label)
                    t_item0 = time.perf_counter()
                    sr, audio, outcome = collect_events(backend.events(sreq, cancel=cancel))
                    el_s = max(1e-6, float(outcome.metrics.get("elapsed_s") or (time.perf_counter() - t_item0)))

                    if outcome.status == "failed":
                        err_msg = (
                            outcome.reason
                            if outcome.metrics.get("error_kind") == "value"
                            else "Internal synthesis error (check server logs)."
                        )
                        results.append({"index": idx, "ok": False, "status": "failed", "error": err_msg})
                        continue
                    if outcome.status == "cancelled":
                        results.append({"index": idx, "ok": False, "status": "cancelled", "error": outcome.reason or "cancelled"})
                        continue

                    encoder = WireEncoder(
                        fmt=breq.format,
                        target_sample_rate=breq.sample_rate,
                        mp3_bitrate=breq.mp3_bitrate,
                        opus_bitrate=breq.opus_bitrate,
                        speed=spd,
                        volume_db=vol,
                    )
                    payload, _media_type, out_sr = encoder.encode_full(sr, audio)
                    if total_out_bytes + len(payload) > MAX_BATCH_AUDIO_BYTES:
                        budget_exhausted = True
                        results.append({
                            "index": idx,
                            "ok": False,
                            "status": "failed",
                            "error": f"Batch cumulative audio output budget ({MAX_BATCH_AUDIO_BYTES // (1024 * 1024)} MiB) exceeded.",
                        })
                        continue

                    total_out_bytes += len(payload)
                    dur_s = len(audio) / float(max(sr, 1))
                    rt_mult = float(outcome.metrics.get("rt_mult") or (dur_s / el_s))
                    total_audio_s += dur_s
                    is_succeeded = outcome.status == "succeeded"
                    if is_succeeded:
                        succeeded += 1
                    else:
                        incomplete += 1
                    results.append({
                        "index": idx,
                        "ok": is_succeeded,
                        "status": outcome.status,
                        "format": breq.format,
                        "sample_rate": out_sr,
                        "audio_sec": round(dur_s, 2),
                        "rt_mult": round(rt_mult, 2),
                        "audio_base64": base64.b64encode(payload).decode("ascii"),
                    })
                except HTTPException as he:
                    results.append({"index": idx, "ok": False, "status": "failed", "http_status": he.status_code, "error": str(he.detail)})
                except ValueError as ve:
                    results.append({"index": idx, "ok": False, "status": "failed", "error": str(ve)})
                except Exception:
                    log.exception("Batch TTS item %d failed", idx)
                    results.append({"index": idx, "ok": False, "status": "failed", "error": "Internal synthesis error (check server logs)."})
                finally:
                    cleanup_files(item_temp_files)
                    voice_store.release_voice_leases(item_voice_leases)

            return {
                "model": active_model_label,
                "backend": backend.name,
                "model_switched": model_switched,
                "execution_mode": "sequential_gpu_b1",
                "count": len(breq.items),
                "succeeded": succeeded,
                "incomplete": incomplete,
                "total_audio_sec": round(total_audio_s, 2),
                "total_elapsed_sec": round(time.perf_counter() - t0, 2),
                "results": results,
            }
        finally:
            cleanup_files(shared_temp_files)
            voice_store.release_voice_leases(shared_leases)

    return await job_manager.run_batch(
        _run_items_on_leased_backend,
        timeout=30.0,
        expected_gen=pinned_gen,
    )
