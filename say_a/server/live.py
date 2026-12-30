"""Fish Audio WebSocket WS /v1/tts/live session state machine (concurrent recv, off-loop inference & encoding)."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ..audio import ensure_ffmpeg_on_path
from ..backends.base import CancelToken, Outcome, PCM, SpeakerRef, SynthesisRequest
from .jobs import JobManager, StreamJob, WireEncoder
from .msgpack import pack_msgpack, unpack_msgpack
from .security import MAX_TEXT_CHARS, check_ws_auth
from .state import ServerState
from .voices import VoiceModelStore, cleanup_files, prepare_fish_refs

log = logging.getLogger("say_a.server.live")

_SENTENCE_END_CHARS = frozenset(".!?。！？\n")


def _split_ready_sentence(text_buf: str) -> Optional[tuple[str, str]]:
    """Protected-span-aware complete sentence scanner (>= 8 stripped chars).

    Tracks `[...]` acting tags and `<|...|>` control tags character-by-character so punctuation
    inside acting/control spans (e.g. `Hello [whispers. softly] okay`) never splits a tag (P2-06).
    """
    n = len(text_buf)
    i = 0
    bracket_depth = 0
    in_ctrl = False
    last_boundary: Optional[int] = None

    while i < n:
        ch = text_buf[i]
        if in_ctrl:
            if ch == "|" and i + 1 < n and text_buf[i + 1] == ">":
                in_ctrl = False
                i += 2
                continue
            i += 1
            continue
        if ch == "<" and i + 1 < n and text_buf[i + 1] == "|":
            in_ctrl = True
            i += 2
            continue
        if ch == "[":
            bracket_depth += 1
            i += 1
            continue
        if ch == "]":
            if bracket_depth > 0:
                bracket_depth -= 1
            i += 1
            continue
        if bracket_depth == 0 and ch in _SENTENCE_END_CHARS:
            j = i + 1
            while j < n and text_buf[j] in _SENTENCE_END_CHARS:
                j += 1
            last_boundary = j
            i = j
            continue
        i += 1

    if last_boundary is None:
        return None
    ready = text_buf[:last_boundary]
    tail = text_buf[last_boundary:]
    if len(ready.strip()) < 8:
        return None
    return ready, tail


def register_live_ws_route(
    api: FastAPI,
    state: ServerState,
    voice_store: VoiceModelStore,
    job_manager: JobManager,
    *,
    validate_tts_request: Callable[[Dict[str, Any]], Any],
    to_synth_request: Callable[[Any, List[SpeakerRef], str], SynthesisRequest],
) -> None:
    cfg = state.cfg

    @api.websocket("/v1/tts/live")
    async def v1_tts_live(websocket: WebSocket) -> None:
        if not check_ws_auth(cfg.api_key, websocket):
            await websocket.close(code=4401, reason="Unauthorized")
            return

        model_hdr = (websocket.headers.get("model") or "drama-3").strip() or "drama-3"
        await websocket.accept()

        use_msgpack = True
        session_cfg: Optional[Dict[str, Any]] = None
        pinned_gen: Optional[int] = None
        refs: List[SpeakerRef] = []
        temp_files: List[str] = []
        voice_leases: List[str] = []
        text_buf = ""
        encoder: Optional[WireEncoder] = None
        ws_state = "WAIT_START"
        had_error = False
        sent_finish = False
        active_cancel: Optional[CancelToken] = None
        active_job: Optional[StreamJob] = None

        cmd_q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=64)
        disconnected_ev = asyncio.Event()

        def _signal_disconnect(reason: str = "disconnect") -> None:
            disconnected_ev.set()
            if active_job is not None:
                active_job.abandon(reason)
            elif active_cancel is not None:
                active_cancel.cancel(reason)

        async def _recv_loop() -> None:
            nonlocal use_msgpack
            try:
                while True:
                    msg = await websocket.receive()
                    if msg.get("type") == "websocket.disconnect":
                        _signal_disconnect("disconnect")
                        return
                    if msg.get("bytes") is not None:
                        use_msgpack = True
                        try:
                            ev = unpack_msgpack(msg["bytes"])
                        except Exception:
                            await cmd_q.put({"_parse_error": "Malformed MessagePack payload"})
                            continue
                    elif msg.get("text") is not None:
                        use_msgpack = False
                        try:
                            ev = json.loads(msg["text"])
                        except Exception:
                            await cmd_q.put({"_parse_error": "Malformed JSON payload"})
                            continue
                    else:
                        continue
                    if isinstance(ev, dict):
                        await cmd_q.put(ev)
            except WebSocketDisconnect:
                _signal_disconnect("disconnect")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("WS receive loop ended: %s", exc)
                _signal_disconnect("disconnect")

        async def _send(payload: Dict[str, Any]) -> None:
            if disconnected_ev.is_set():
                raise WebSocketDisconnect(code=1006)
            if use_msgpack:
                await websocket.send_bytes(pack_msgpack(payload))
            else:
                out = dict(payload)
                if isinstance(out.get("audio"), (bytes, bytearray)):
                    out["audio"] = base64.b64encode(out["audio"]).decode("ascii")
                await websocket.send_text(json.dumps(out, ensure_ascii=False))

        async def _send_finish_once(reason: str, message: Optional[str] = None) -> None:
            nonlocal sent_finish
            if sent_finish or disconnected_ev.is_set():
                return
            sent_finish = True
            payload: Dict[str, Any] = {"event": "finish", "reason": reason}
            if message:
                payload["message"] = message
            try:
                await _send(payload)
            except Exception:
                pass

        async def _flush_text(segment: str) -> bool:
            """Synthesize one already-consumed text segment; returns True on success, False on failure."""
            nonlocal encoder, active_cancel, active_job, ws_state, had_error
            seg = segment.strip()
            if not seg or session_cfg is None or ws_state == "FAILED":
                return ws_state != "FAILED"
            t_seg = time.perf_counter()
            req_dict = {**session_cfg, "text": seg, "references": [], "reference_id": None}
            req_obj = validate_tts_request(req_dict)
            if req_obj.format in ("mp3", "opus") and ensure_ffmpeg_on_path() is None:
                had_error = True
                await _send({"event": "error", "message": f"ffmpeg required for format={req_obj.format}"})
                return False
            sreq = to_synth_request(req_obj, refs, model_hdr)
            sreq.stream = True
            spd = req_obj.prosody.speed if req_obj.prosody else 1.0
            vol = req_obj.prosody.volume if req_obj.prosody else 0.0
            if encoder is None:
                encoder = WireEncoder(
                    fmt=req_obj.format,
                    target_sample_rate=req_obj.sample_rate,
                    mp3_bitrate=req_obj.mp3_bitrate,
                    opus_bitrate=req_obj.opus_bitrate,
                    speed=spd,
                    volume_db=vol,
                )

            prev_state = ws_state
            ws_state = "FLUSHING"
            tok = CancelToken()
            active_cancel = tok
            if disconnected_ev.is_set():
                tok.cancel("disconnect")
                return False

            job: Optional[StreamJob] = None
            delivered_audio = False
            try:
                try:
                    job = await job_manager.open_stream(
                        sreq,
                        cancel=tok,
                        timeout=30.0,
                        expected_gen=pinned_gen,
                    )
                except HTTPException as he:
                    had_error = True
                    await _send({"event": "error", "message": str(he.detail)})
                    return False

                active_job = job
                if disconnected_ev.is_set():
                    job.abandon("disconnect")
                    return False

                async for ev in job.events():
                    if disconnected_ev.is_set():
                        job.abandon("disconnect")
                        return False
                    if isinstance(ev, PCM):
                        chunk_bytes = await encoder.push_async(ev)
                        if chunk_bytes:
                            delivered_audio = True
                            await _send(
                                {
                                    "event": "audio",
                                    "audio": chunk_bytes,
                                    "time": round((time.perf_counter() - t_seg) * 1000.0, 1),
                                }
                            )
                    elif isinstance(ev, Outcome):
                        if ev.status == "failed":
                            had_error = True
                            err_msg = ev.reason or "Synthesis failed"
                            await _send({"event": "error", "message": err_msg})
                            if delivered_audio:
                                # Partial audio already sent: enter terminal FAILED state (P1-03).
                                ws_state = "FAILED"
                                await _send_finish_once("error", err_msg)
                            return False
                return True
            except WebSocketDisconnect:
                _signal_disconnect("disconnect")
                raise
            finally:
                if job is not None:
                    await job.aclose()
                active_job = None
                active_cancel = None
                if ws_state == "FLUSHING":
                    ws_state = prev_state if prev_state != "WAIT_START" else "OPEN"

        async def _next_cmd() -> Optional[Dict[str, Any]]:
            if not cmd_q.empty():
                return cmd_q.get_nowait()
            if disconnected_ev.is_set():
                return None
            get_task = asyncio.create_task(cmd_q.get())
            disc_task = asyncio.create_task(disconnected_ev.wait())
            done, pending = await asyncio.wait(
                {get_task, disc_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if get_task in done and not get_task.cancelled():
                return get_task.result()
            return None

        recv_task = asyncio.create_task(_recv_loop())
        try:
            while not disconnected_ev.is_set():
                ev = await _next_cmd()
                if ev is None:
                    break
                if "_parse_error" in ev:
                    had_error = True
                    await _send({"event": "error", "message": str(ev["_parse_error"])})
                    continue

                etype = str(ev.get("event", "")).lower()

                if etype == "start":
                    if ws_state != "WAIT_START":
                        await _send({"event": "error", "message": "Duplicate start event ignored"})
                        continue
                    raw_req = ev.get("request") or {}
                    if not isinstance(raw_req, dict):
                        await _send_finish_once("error", "Invalid start request")
                        break
                    probe = {**raw_req, "text": (raw_req.get("text") or " ")}
                    try:
                        parsed = validate_tts_request(probe)
                        req_model = (getattr(parsed, "model", None) or "").strip()
                        ensured_gen = None
                        if req_model and hasattr(state, "ensure_model_for_request"):
                            _m, _be, _sw, ensured_gen = await asyncio.to_thread(
                                state.ensure_model_for_request,
                                req_model,
                            )
                        # Stage & decode references off the event loop (P1-14).
                        refs, temp_files, voice_leases = await asyncio.to_thread(
                            prepare_fish_refs, parsed, cfg.allowed_ref_dir, voice_store
                        )
                    except (ValidationError, HTTPException, ValueError, FileNotFoundError, RuntimeError) as exc:
                        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                        await _send_finish_once("error", str(detail))
                        break
                    session_cfg = raw_req
                    pinned_gen = (
                        ensured_gen
                        if ensured_gen is not None
                        else (state.backend_generation if hasattr(state, "backend_generation") else None)
                    )
                    ws_state = "OPEN"
                    initial_text = str(raw_req.get("text") or "")
                    if initial_text.strip():
                        text_buf += initial_text
                elif etype == "text":
                    if ws_state != "OPEN":
                        continue
                    chunk_txt = str(ev.get("text") or "")
                    if len(text_buf) + len(chunk_txt) > MAX_TEXT_CHARS:
                        await _send_finish_once("error", "Text buffer limit exceeded")
                        break
                    text_buf += chunk_txt
                    split = _split_ready_sentence(text_buf)
                    if split is not None:
                        ready, tail = split
                        # Consume BEFORE synthesis so failed partial flushes are never replayed (P1-03).
                        text_buf = tail
                        await _flush_text(ready)
                        if ws_state == "FAILED":
                            await websocket.close(code=1011)
                            break
                elif etype == "flush":
                    if ws_state == "OPEN" and text_buf.strip():
                        seg = text_buf
                        text_buf = ""
                        await _flush_text(seg)
                        if ws_state == "FAILED":
                            await websocket.close(code=1011)
                            break
                elif etype == "stop":
                    if ws_state == "FAILED":
                        await _send_finish_once("error")
                        await websocket.close(code=1011)
                        break
                    ws_state = "STOPPING"
                    ok_stop = not had_error
                    if text_buf.strip():
                        seg = text_buf
                        text_buf = ""
                        if not await _flush_text(seg):
                            ok_stop = False
                    if ws_state == "FAILED":
                        await websocket.close(code=1011)
                        break
                    if ok_stop and encoder is not None and not disconnected_ev.is_set():
                        tail_bytes = await encoder.finalize_async()
                        if tail_bytes:
                            await _send({"event": "audio", "audio": tail_bytes, "time": 0.0})
                    await _send_finish_once("stop" if ok_stop else "error")
                    try:
                        await websocket.close(code=1000)
                    except Exception:
                        pass
                    break
        except WebSocketDisconnect:
            _signal_disconnect("disconnect")
        except Exception as exc:
            log.exception("Fish Audio WS /v1/tts/live failed")
            await _send_finish_once("error", f"Internal error ({type(exc).__name__})")
            try:
                await websocket.close(code=1011)
            except Exception:
                pass
        finally:
            ws_state = "CLOSED"
            _signal_disconnect("ws_closed")
            recv_task.cancel()
            try:
                await recv_task
            except BaseException:
                pass
            if active_job is not None:
                await active_job.aclose()
            if encoder is not None:
                await encoder.close_async()
            cleanup_files(temp_files)
            voice_store.release_voice_leases(voice_leases)
