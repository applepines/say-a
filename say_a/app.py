"""Say-A Hardened Universal TTS Inference Server (CC BY-NC-SA 4.0):
  - Gradio Web UI at `/` (Fish Drama 3 · Irodori-TTS · GPT-SoVITS · CosyVoice 3 · Chatterbox · Qwen3-TTS · Kokoro)
  - Official Fish Audio API-Compatible Endpoints (JSON + MessagePack + WebSocket):
      * POST /v1/tts           (Fish Audio `ServeTTSRequest`: mp3/wav/pcm/opus, `model` header, references/reference_id, prosody, streaming)
      * WS   /v1/tts/live      (Fish Audio bidirectional MessagePack/JSON streaming: start -> text -> flush -> stop)
      * GET/POST/PATCH/DELETE /model  (Fish Audio voice model registry)
      * GET  /v1/health, /health, /v1/models, /v1/diagnostics
      * POST /v1/audio/speech  (OpenAI TTS convenience alias)
  - Security controls:
      * Loopback-only default (`127.0.0.1`); refuses non-loopback bind without `--api-key`
      * Optional Bearer token auth (`SAY_A_API_KEY` / `--api-key`, constant-time compare)
      * Strict Pydantic bounds on text length, tokens, refs, and audio payload (<= 15 MiB)
      * Arbitrary server filesystem `audio_path` disabled unless inside `--allowed-ref-dir`
      * Admin-only binary/model/upstream URLs (zero RCE/SSRF inputs from web clients)
      * Concurrency semaphore (HTTP 429) + security response headers + sanitized errors
"""
from __future__ import annotations

import argparse
import atexit
import logging
import math
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request

from . import __app_name__, __version__
from .audio import ensure_ffmpeg_on_path, float32_to_int16_array
from .backends import (
    AUDIOCPP_TTS_FAMILIES,
    DEFAULT_AUDIOCPP_BIN,
    DRAMA3_SPEAKER_MODES,
    SpeakerRef,
    SynthesisRequest,
)
from .backends.base import CancelToken, Outcome, PCM
from .fish_api import (
    MAX_REF_TEXT_CHARS,
    MAX_TEXT_CHARS,
    VoiceModelStore,
    register_fish_audio_routes,
)
from .hardware import (
    MEMORY_MODES,
    device_choices,
    infer_format_from_filename,
)
from .server.security import SECURITY_HEADERS, check_auth_header, validate_bind_policy
from .server.state import ServerConfig, ServerState

log = logging.getLogger("say_a")


def _parse_ui_seed(seed: Any) -> int:
    """Safely parse Gradio seed widget value (handles None, '', NaN, Inf, negative -> random)."""
    if seed is None:
        return secrets.randbelow(2_147_483_647)
    if isinstance(seed, str):
        s = seed.strip()
        if not s:
            return secrets.randbelow(2_147_483_647)
        try:
            fval = float(s)
        except ValueError:
            return secrets.randbelow(2_147_483_647)
    else:
        try:
            fval = float(seed)
        except (TypeError, ValueError):
            return secrets.randbelow(2_147_483_647)
    if not math.isfinite(fval):
        return secrets.randbelow(2_147_483_647)
    ival = int(fval)
    return secrets.randbelow(2_147_483_647) if ival < 0 else (ival & 0x7FFFFFFF)


def _format_safe_ui_error(err: Any) -> str:
    """Return an actionable, path/traceback-free error description for Gradio status displays."""
    raw = str(err or "").strip()
    low = raw.lower()
    if "zero_frames_eos" in low:
        return "음성이 생성되지 않았습니다 (0프레임 EOS). 대본이나 시드를 바꿔 다시 시도해 주세요."
    if "alignment_error" in low:
        return "화자 구간 정렬 오류 (alignment_error). 대본의 화자 태그를 확인해 주세요."
    if "group_vram_exceeded" in low or "vram insufficient" in low or "out of memory" in low:
        return "GPU VRAM이 부족합니다. 대본을 짧게 나누거나 배치/연기 모드를 낮춰 주세요."
    if "host ram" in low:
        return "시스템 RAM이 부족합니다. 다른 프로그램을 닫고 다시 시도해 주세요."
    if "ffmpeg" in low:
        return "ffmpeg를 찾을 수 없습니다 (pip install imageio-ffmpeg 또는 시스템 ffmpeg 설치 필요)."
    if "not loaded" in low:
        return "먼저 상단에서 모델을 로드해 주세요."
    if any(
        k in raw
        for k in (
            "모델 배치가 불가능합니다",
            "허용된",
            "참조 음성",
            "대본",
            "입력",
            "지원하지",
            "진행 중",
        )
    ):
        return raw.splitlines()[0][:240]
    return "생성 오류가 발생했습니다 (서버 로그 확인)."


def _estimate_script_audio_s(text: str) -> float:
    raw_txt = text or ""
    n_cjk = sum(1 for ch in raw_txt if ord(ch) >= 0x1100)
    n_ascii = sum(1 for ch in raw_txt if ch.isascii() and ch.isalnum())
    return round(max(4.0, min(60.0, n_cjk * 0.21 + n_ascii * 0.07 + 1.0)), 2)


def compute_stream_prebuffer_target(gen_rt_x: Optional[float], est_total_audio_s: float) -> float:
    """Zero-hardcoding measured-speed HLS lead-in buffer (seconds of audio held before live playback starts).

    When `gen_rt_x` is `None` (very first cold chunk before inter-chunk steady speed is measured),
    holds just 1 chunk (~2.5s) instead of poisoning the buffer with cold prefill time!
    """
    if gen_rt_x is None:
        return 2.5
    r = max(0.15, float(gen_rt_x if gen_rt_x > 0.0 else 1.0))
    est_d = max(4.0, float(est_total_audio_s if (est_total_audio_s and est_total_audio_s > 0.0) else 10.0))
    if r >= 2.0:
        return 0.0
    if r >= 1.05:
        return 4.0
    deficit = max(0.0, 1.0 - min(r, 0.999)) * est_d * 1.15 + 2.0
    return min(6.0, max(4.0, deficit))


def _format_dac_badge(cdev: str, dac_fp16: bool) -> str:
    if not cdev or cdev == "unadmitted":
        return ""
    if cdev.startswith("cuda"):
        return " · GPU FP16" if dac_fp16 else " · GPU FP32"
    if cdev == "cpu":
        return " · ⚠️ CPU DAC 폴백"
    return f" · {cdev}"


def _format_outcome_suffix(status: str, reason: str, warnings: Any = None) -> str:
    parts: List[str] = []
    if reason == "silence_abort":
        parts.append("무음 폭주 자동 종료 (미완성)")
    elif reason == "frame_limit":
        parts.append("최대 프레임 도달 (미완성)")
    elif reason.startswith("zero_frames_eos:"):
        parts.append("일부 테이크 빈 생성 (미완성)")
    elif status == "cancelled":
        parts.append("사용자 중지")
    elif status == "incomplete" and reason:
        parts.append(f"미완성: {reason}")
    if warnings:
        w_list = [str(w) for w in warnings if str(w).strip()]
        if w_list:
            parts.append(f"경고 {len(w_list)}건")
    return (" · " + " · ".join(parts)) if parts else ""


def _run_ui_synth_impl(
    state: ServerState,
    text: str,
    refs: List[SpeakerRef],
    spk_mode: str,
    voice_cfg: float,
    temp: float,
    seed: int,
    stream_mode: bool,
    *,
    with_live_slot: bool = False,
    prefix_save_ram: bool = True,
    cancel_token: Optional[CancelToken] = None,
):
    def _pack(final_audio, live_audio, info_text):
        return (final_audio, live_audio, info_text) if with_live_slot else (final_audio, info_text)

    if not text or not text.strip():
        yield _pack(None, gr.update(), "대본을 입력해 주세요.")
        return
    if len(text) > MAX_TEXT_CHARS:
        yield _pack(None, gr.update(), f"대본은 최대 {MAX_TEXT_CHARS}자까지 허용됩니다.")
        return

    tok = cancel_token or CancelToken()
    lease = state.acquire_backend_lease(timeout=30.0)
    if lease is None:
        yield _pack(None, gr.update(), "서버가 다른 요청이나 모델 로드를 처리 중입니다. 잠시 후 다시 시도하세요.")
        return
    backend, _gen = lease
    live_started = False
    try:
        if not backend.loaded or backend.name == "dry_run":
            yield _pack(None, gr.update(), "먼저 상단에서 모델을 로드해 주세요.")
            return

        supports_stream = bool(getattr(backend, "supports_streaming", False) or backend.name == "fitq_drama3")
        use_stream = bool(stream_mode) and supports_stream
        ffmpeg_fallback_note = ""
        hide_live_for_fallback = False
        if use_stream and ensure_ffmpeg_on_path() is None:
            use_stream = False
            hide_live_for_fallback = True
            ffmpeg_fallback_note = "[ffmpeg 미설치 → 완성본 모드 자동 전환 · pip install imageio-ffmpeg 권장] "

        used_seed = _parse_ui_seed(seed)
        req_extra: Dict[str, Any] = {"prefix_cache_save_ram": bool(prefix_save_ram)}
        sreq = SynthesisRequest(
            script=text,
            references=refs,
            temperature=float(temp),
            max_new_tokens=0,  # auto-frame budget per script length (eliminates 23.2s truncation)
            seed=used_seed,
            stream=use_stream,
            speaker_mode=str(spk_mode or "one take per line"),
            voice_guidance=float(voice_cfg or 0.0),
            batch_size=1,
            extra=req_extra,
        )

        t_ui_start = time.perf_counter()
        has_native_events = callable(getattr(backend, "events", None))

        if use_stream:
            yield _pack(
                None,
                gr.update(),
                f"[대기 중] 첫 음성 응답 생성 중... ({backend.name} · seed={used_seed})",
            )
            import numpy as np

            chunks_f32: List[Any] = []
            pending_live_f32: List[Any] = []
            buffered_live_s = 0.0
            live_emits = 0
            last_sr = 44100
            ttfa_s: Optional[float] = None
            last_meta: Dict[str, Any] = {}
            est_total_s = _estimate_script_audio_s(text)
            t_prev_chunk: Optional[float] = None
            ema_chunk_rt: Optional[float] = None
            outcome_obj: Optional[Outcome] = None

            if has_native_events:
                ev_iter = backend.events(sreq, cancel=tok)
                try:
                    for ev in ev_iter:
                        if isinstance(ev, PCM):
                            now = time.perf_counter()
                            last_sr = int(ev.sr)
                            chunk = np.asarray(ev.audio, dtype=np.float32)
                            chunks_f32.append(chunk)
                            c_dur_s = float(len(chunk)) / float(max(last_sr, 1))
                            wall_now = max(1e-6, now - t_ui_start)
                            dur_s = sum(len(c) for c in chunks_f32) / float(max(last_sr, 1))
                            rt_x = dur_s / wall_now
                            if t_prev_chunk is not None:
                                inst_rt = c_dur_s / max(now - t_prev_chunk, 1e-6)
                                ema_chunk_rt = inst_rt if ema_chunk_rt is None else (0.6 * inst_rt + 0.4 * ema_chunk_rt)
                            t_prev_chunk = now
                            steady_rt: Optional[float] = (
                                ema_chunk_rt if ema_chunk_rt is not None else getattr(backend, "last_llm_rt_x", None)
                            )
                            cdev = str(getattr(backend, "last_decode_device", "") or "")
                            cdtype = str(getattr(backend, "last_decode_dtype", "fp32") or "fp32")
                            dac_tag = _format_dac_badge(cdev, cdtype == "fp16_snake32" and cdev.startswith("cuda"))

                            emit_live_np = None
                            if not live_started:
                                pending_live_f32.append(chunk)
                                buffered_live_s += c_dur_s
                                target_buf_s = compute_stream_prebuffer_target(steady_rt, est_total_s)
                                if buffered_live_s >= target_buf_s:
                                    emit_live_np = (
                                        np.concatenate(pending_live_f32, axis=0)
                                        if len(pending_live_f32) > 1
                                        else pending_live_f32[0]
                                    )
                                    pending_live_f32.clear()
                                    live_started = True
                                    live_emits += 1
                                    if ttfa_s is None:
                                        ttfa_s = wall_now
                                else:
                                    spd_disp = f"{steady_rt:.2f}×" if steady_rt is not None else "측정 중"
                                    yield _pack(
                                        gr.update(),
                                        gr.update(),
                                        f"[끊김 방지 버퍼링 중 · 실측 {spd_disp}{dac_tag} · {buffered_live_s:.1f}/{target_buf_s:.1f}초] "
                                        f"경과 {wall_now:.1f}초 · seed={used_seed}",
                                    )
                                    continue
                            else:
                                emit_live_np = chunk
                                live_emits += 1
                                if ttfa_s is None:
                                    ttfa_s = wall_now

                            if emit_live_np is not None:
                                spd_disp = f"{steady_rt:.2f}×" if steady_rt is not None else f"{rt_x:.2f}×"
                                ttfa_str = f"첫 응답 도착 {ttfa_s:.2f}초 · " if ttfa_s is not None else ""
                                info = (
                                    f"[실시간 스트리밍 중 · 청크 {live_emits} · 생성 {spd_disp}{dac_tag}] "
                                    f"{ttfa_str}{dur_s:.2f}초 / {wall_now:.2f}초 ({rt_x:.2f}×) · seed={used_seed}"
                                )
                                yield _pack(gr.update(), (last_sr, float32_to_int16_array(emit_live_np)), info)
                        elif isinstance(ev, Outcome):
                            outcome_obj = ev
                            break
                finally:
                    close_fn = getattr(ev_iter, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

                wall_end = max(1e-6, time.perf_counter() - t_ui_start)
                if outcome_obj is None:
                    yield _pack(None, None if live_started else gr.update(), f"[생성 오류] 스트림이 예기치 않게 종료되었습니다 (seed={used_seed}).")
                    return
                if outcome_obj.status == "failed" and not chunks_f32:
                    yield _pack(None, None if live_started else gr.update(), f"[생성 오류] {_format_safe_ui_error(outcome_obj.reason)} (seed={used_seed})")
                    return

                m = outcome_obj.metrics or {}
                el_s = max(float(m.get("elapsed_s") or 0.0), wall_end)
                dur_s = sum(len(c) for c in chunks_f32) / float(max(last_sr, 1)) if chunks_f32 else 0.0
                rt_x = dur_s / el_s if el_s > 1e-6 else 0.0
                llm_rt = m.get("llm_rt_x")
                spd_val = float(llm_rt) if isinstance(llm_rt, (int, float)) and llm_rt > 0 else (ema_chunk_rt or rt_x)
                cdev = str(m.get("dac_device") or getattr(backend, "last_decode_device", "") or "")
                dac_fp16 = (str(m.get("dac_compute_dtype") or "") == "fp16_snake32") and cdev.startswith("cuda")
                dac_tag = _format_dac_badge(cdev, dac_fp16)

                if not chunks_f32:
                    if outcome_obj.status == "cancelled":
                        yield _pack(None, None if live_started else gr.update(), f"[중지됨] 생성이 취소되었습니다 (경과 {el_s:.2f}초 · seed={used_seed}).")
                    else:
                        yield _pack(None, None if live_started else gr.update(), f"[완료 오류] {_format_safe_ui_error(outcome_obj.reason)} (경과 {el_s:.2f}초 · seed={used_seed})")
                    return

                # Gradio 6.x StreamingOutput protocol: open stream on non-final yield, then close with None sentinel!
                if not live_started and pending_live_f32:
                    burst = np.concatenate(pending_live_f32, axis=0) if len(pending_live_f32) > 1 else pending_live_f32[0]
                    pending_live_f32.clear()
                    live_started = True
                    live_emits += 1
                    if ttfa_s is None:
                        ttfa_s = wall_end
                    yield _pack(
                        gr.update(),
                        (last_sr, float32_to_int16_array(burst)),
                        f"[실시간 스트리밍 중 · 청크 {live_emits} · 생성 {spd_val:.2f}×{dac_tag}] "
                        f"첫 응답 도착 {ttfa_s:.2f}초 · {dur_s:.2f}초 / {el_s:.2f}초 ({rt_x:.2f}×) · seed={used_seed}",
                    )

                tag = {"succeeded": "완료", "incomplete": "미완성", "cancelled": "중지됨", "failed": "오류"}.get(outcome_obj.status, "완료")
                sfx = _format_outcome_suffix(outcome_obj.status, outcome_obj.reason, outcome_obj.warnings)
                ttfa_str = f"첫 응답 도착 {ttfa_s:.2f}초 · " if ttfa_s is not None else ""
                info = (
                    f"[{tag} · 청크 {live_emits} · 생성 {spd_val:.2f}×{dac_tag}{sfx}] "
                    f"{ttfa_str}{dur_s:.2f}초 / {el_s:.2f}초 ({rt_x:.2f}×) · seed={used_seed}"
                )
                full_f32 = np.concatenate(chunks_f32, axis=0) if len(chunks_f32) > 1 else chunks_f32[0]
                yield _pack((last_sr, float32_to_int16_array(full_f32)), None if live_started else gr.update(), info)
                return

            # Legacy tuple-stream adapter fallback (for unit-test mocks without `events()`)
            stream_gen = backend.synthesize_stream(sreq)
            try:
                for sr, chunk, meta in stream_gen:
                    last_sr = int(sr)
                    last_meta = meta or {}
                    has_audio = chunk is not None and len(chunk) > 0
                    if has_audio:
                        chunks_f32.append(chunk)
                        c_dur_s = float(len(chunk)) / float(max(last_sr, 1))
                    else:
                        c_dur_s = 0.0
                    wall_now = time.perf_counter() - t_ui_start
                    el_s = max(float(last_meta.get("elapsed_s", 0.0) or 0.0), wall_now)
                    dur_s = float(last_meta.get("duration_s", 0.0) or 0.0)
                    if dur_s <= 0.0 and chunks_f32:
                        dur_s = sum(len(c) for c in chunks_f32) / float(max(last_sr, 1))
                    rt_x = (dur_s / el_s) if el_s > 1e-6 else 0.0
                    raw_grt = last_meta.get("gen_rt_x") if last_meta.get("gen_rt_x") is not None else last_meta.get("ema_gen_rt_x")
                    gen_rt_x: Optional[float] = float(raw_grt) if raw_grt is not None else (rt_x if rt_x > 0.0 else None)
                    est_m = float(last_meta.get("est_total_audio_s") or est_total_s)
                    is_fin = bool(last_meta.get("is_final", False))
                    dac_tag = _format_dac_badge(str(last_meta.get("codec_device") or ""), bool(last_meta.get("dac_fp16")))

                    emit_live_np = None
                    if not live_started:
                        if has_audio:
                            pending_live_f32.append(chunk)
                            buffered_live_s += c_dur_s
                        target_buf_s = compute_stream_prebuffer_target(gen_rt_x, est_m)
                        if is_fin or (pending_live_f32 and buffered_live_s >= target_buf_s):
                            if pending_live_f32:
                                emit_live_np = (
                                    np.concatenate(pending_live_f32, axis=0)
                                    if len(pending_live_f32) > 1
                                    else pending_live_f32[0]
                                )
                                pending_live_f32.clear()
                                live_started = True
                                live_emits += 1
                                if ttfa_s is None:
                                    ttfa_s = wall_now
                        elif has_audio:
                            spd_s = f"{gen_rt_x:.2f}×" if gen_rt_x is not None else "측정 중"
                            yield _pack(
                                gr.update(),
                                gr.update(),
                                f"[끊김 방지 버퍼링 중 · 실측 {spd_s}{dac_tag} · {buffered_live_s:.1f}/{target_buf_s:.1f}초] "
                                f"경과 {el_s:.1f}초 · seed={used_seed}",
                            )
                            continue
                    elif has_audio:
                        emit_live_np = chunk
                        live_emits += 1
                        if ttfa_s is None:
                            ttfa_s = wall_now

                    if is_fin and not chunks_f32:
                        yield _pack(
                            None,
                            None if live_started else gr.update(),
                            f"[완료 오류] 음성이 생성되지 않았습니다 (0프레임 EOS · 경과 {el_s:.2f}초 · seed={used_seed}). 대본이나 시드를 바꿔 다시 시도해 주세요.",
                        )
                        return

                    tag = "완료" if is_fin else "실시간 스트리밍 중"
                    ttfa_str = f"첫 응답 도착 {ttfa_s:.2f}초 · " if ttfa_s is not None else ""
                    sil_str = " · 무음 폭주 자동 종료 (미완성)" if bool(last_meta.get("silence_auto_stopped", False)) else ""
                    spd_val = float(gen_rt_x) if gen_rt_x is not None else rt_x
                    info = (
                        f"[{tag} · 청크 {live_emits} · 생성 {spd_val:.2f}×{dac_tag}{sil_str}] "
                        f"{ttfa_str}{dur_s:.2f}초 / {el_s:.2f}초 ({rt_x:.2f}×) · seed={used_seed}"
                    )
                    live_val = (last_sr, float32_to_int16_array(emit_live_np)) if emit_live_np is not None else gr.update()
                    if is_fin and chunks_f32:
                        if emit_live_np is not None:
                            yield _pack(gr.update(), live_val, info)
                        full_f32 = np.concatenate(chunks_f32, axis=0) if len(chunks_f32) > 1 else chunks_f32[0]
                        yield _pack((last_sr, float32_to_int16_array(full_f32)), None if live_started else gr.update(), info)
                        return
                    elif emit_live_np is not None:
                        yield _pack(gr.update(), live_val, info)
            finally:
                if hasattr(stream_gen, "close"):
                    try:
                        stream_gen.close()
                    except Exception:
                        pass

            if chunks_f32 and not bool(last_meta.get("is_final", False)):
                full_f32 = np.concatenate(chunks_f32, axis=0) if len(chunks_f32) > 1 else chunks_f32[0]
                dur_s = len(full_f32) / float(max(last_sr, 1))
                wall_end = time.perf_counter() - t_ui_start
                if not live_started and pending_live_f32:
                    burst = np.concatenate(pending_live_f32, axis=0) if len(pending_live_f32) > 1 else pending_live_f32[0]
                    live_started = True
                    live_emits += 1
                    ttfa_s = wall_end
                    yield _pack(
                        gr.update(),
                        (last_sr, float32_to_int16_array(burst)),
                        f"[실시간 스트리밍 중 · 청크 {live_emits}] 첫 응답 도착 {ttfa_s:.2f}초 · {dur_s:.2f}초 / {wall_end:.2f}초 ({dur_s / max(wall_end, 1e-6):.2f}×) · seed={used_seed}",
                    )
                ttfa_str = f"첫 응답 도착 {ttfa_s:.2f}초 · " if ttfa_s is not None else ""
                yield _pack(
                    (last_sr, float32_to_int16_array(full_f32)),
                    None if live_started else gr.update(),
                    f"[완료 · 청크 {live_emits}] {ttfa_str}{dur_s:.2f}초 / {wall_end:.2f}초 ({dur_s / max(wall_end, 1e-6):.2f}×) · seed={used_seed}",
                )
            elif not chunks_f32:
                yield _pack(None, None if live_started else gr.update(), f"[완료 오류] 생성된 오디오가 없습니다 (seed={used_seed}).")
        else:
            live_init = gr.update(visible=False) if hide_live_for_fallback else gr.update()
            yield _pack(
                None,
                live_init,
                f"{ffmpeg_fallback_note}생성 중... ({backend.name} · seed={used_seed})",
            )
            if has_native_events:
                import numpy as np

                ev_chunks: List[Any] = []
                sr_out = 44100
                outcome_off: Optional[Outcome] = None
                ev_iter = backend.events(sreq, cancel=tok)
                try:
                    for ev in ev_iter:
                        if isinstance(ev, PCM):
                            sr_out = int(ev.sr)
                            ev_chunks.append(np.asarray(ev.audio, dtype=np.float32))
                        elif isinstance(ev, Outcome):
                            outcome_off = ev
                            break
                finally:
                    close_fn = getattr(ev_iter, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

                el_s = max(1e-6, time.perf_counter() - t_ui_start)
                if outcome_off is None:
                    yield _pack(None, gr.update(), f"{ffmpeg_fallback_note}[생성 오류] 스트림이 예기치 않게 종료되었습니다 (seed={used_seed}).")
                    return
                if outcome_off.status == "failed" and not ev_chunks:
                    yield _pack(None, gr.update(), f"{ffmpeg_fallback_note}[생성 오류] {_format_safe_ui_error(outcome_off.reason)} (seed={used_seed})")
                    return
                if not ev_chunks:
                    if outcome_off.status == "cancelled":
                        yield _pack(None, gr.update(), f"{ffmpeg_fallback_note}[중지됨] 생성이 취소되었습니다 (경과 {el_s:.2f}초 · seed={used_seed}).")
                    else:
                        yield _pack(None, gr.update(), f"{ffmpeg_fallback_note}[완료 오류] {_format_safe_ui_error(outcome_off.reason)} (seed={used_seed})")
                    return

                full_f32 = np.concatenate(ev_chunks, axis=0) if len(ev_chunks) > 1 else ev_chunks[0]
                dur_s = len(full_f32) / float(max(sr_out, 1))
                m = outcome_off.metrics or {}
                el_disp = max(float(m.get("elapsed_s") or 0.0), el_s)
                rt_x = dur_s / el_disp if el_disp > 1e-6 else 0.0
                takes = m.get("takes") or []
                pc_hit = any(bool(t.get("prefix_cache_hit")) for t in takes) if isinstance(takes, list) else False
                pc_str = " · 프리픽스 캐시 HIT" if pc_hit else ""
                cdev = str(m.get("dac_device") or "")
                dac_fp16 = (str(m.get("dac_compute_dtype") or "") == "fp16_snake32") and cdev.startswith("cuda")
                dac_tag = _format_dac_badge(cdev, dac_fp16)
                tag = {"succeeded": "완료", "incomplete": "미완성", "cancelled": "중지됨", "failed": "오류"}.get(outcome_off.status, "완료")
                sfx = _format_outcome_suffix(outcome_off.status, outcome_off.reason, outcome_off.warnings)
                yield _pack(
                    (sr_out, float32_to_int16_array(full_f32)),
                    gr.update(),
                    f"{ffmpeg_fallback_note}[{tag}{dac_tag}{sfx}] 응답 도착 {el_disp:.2f}초 · {dur_s:.2f}초 / {el_disp:.2f}초 ({rt_x:.2f}×){pc_str} · seed={used_seed}",
                )
            else:
                res = backend.synthesize(sreq)
                if res.audio is None or len(res.audio) == 0:
                    yield _pack(None, gr.update(), f"[완료 오류] 음성이 생성되지 않았습니다 (0프레임 · seed={used_seed}).")
                    return
                tel = res.telemetry or {}
                takes = tel.get("takes") or []
                pc_hit = any(bool(t.get("prefix_cache_hit")) for t in takes) if isinstance(takes, list) else False
                pc_str = " · 프리픽스 캐시 HIT" if pc_hit else ""
                st_str = str(tel.get("status") or "succeeded")
                sfx = _format_outcome_suffix(st_str, str(tel.get("termination_reason") or ""), tel.get("warnings"))
                tag = {"succeeded": "완료", "incomplete": "미완성", "cancelled": "중지됨"}.get(st_str, "완료")
                yield _pack(
                    (res.sample_rate, float32_to_int16_array(res.audio)),
                    gr.update(),
                    f"{ffmpeg_fallback_note}[{tag}{sfx}] 응답 도착 {res.elapsed_sec:.2f}초 · {res.duration_sec}초 / {res.elapsed_sec}초 ({res.rt_mult}×){pc_str} · seed={used_seed}",
                )
    except ValueError as e:
        yield _pack(None, None if live_started else gr.update(), f"입력 오류: {e}")
    except RuntimeError as e:
        log.warning("UI synthesis runtime error: %s", e)
        yield _pack(None, None if live_started else gr.update(), f"[생성 오류] {_format_safe_ui_error(e)}")
    except Exception:
        log.exception("UI synthesis failed")
        yield _pack(None, None if live_started else gr.update(), "생성 오류가 발생했습니다 (서버 로그 확인).")
    finally:
        state.release_backend_lease()


def create_server(cfg: Optional[ServerConfig] = None) -> Tuple[FastAPI, ServerState]:
    cfg = cfg or ServerConfig()
    state = ServerState(cfg)
    voice_store = VoiceModelStore(allowed_ref_dir=cfg.allowed_ref_dir, voice_dir=cfg.voice_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            state.shutdown(timeout=10.0)
            voice_store.cleanup()

    api = FastAPI(
        title=f"{__app_name__} Universal TTS API (Fish Audio Compatible)",
        version=__version__,
        docs_url="/docs",
        lifespan=lifespan,
    )

    def _check_auth_header(authorization: Optional[str]) -> bool:
        return check_auth_header(cfg.api_key, authorization)

    @api.middleware("http")
    async def security_headers(request: Request, call_next):
        if cfg.api_key and request.url.path not in ("/health", "/v1/health"):
            if not _check_auth_header(request.headers.get("authorization")):
                from fastapi.responses import JSONResponse
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: invalid or missing credentials."},
                    headers={"WWW-Authenticate": 'Basic realm="Say-A"', **SECURITY_HEADERS},
                )
        resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers[k] = v
        return resp

    def require_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not _check_auth_header(authorization):
            raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing Bearer token.")

    register_fish_audio_routes(api, state, voice_store, require_auth)

    choices = device_choices(state.devices)
    native_models = state.list_models_for_backend("say_a_native")
    fitq_models = state.list_models_for_backend("fitq_drama3")
    irodori_models = state.list_models_for_backend("irodori_native")
    gguf_models = [m for m in state.list_allowed_models() if m.endswith(".gguf")]
    if native_models:
        default_backend = "say_a_native"
        init_models = native_models
    elif fitq_models:
        default_backend = "fitq_drama3"
        init_models = fitq_models
    elif gguf_models:
        default_backend = "audiocpp"
        init_models = gguf_models
    else:
        default_backend = "irodori_native"
        init_models = irodori_models
    default_model = init_models[0] if init_models else None
    ref_presets = state.list_ref_presets()
    ref_preset_names = list(ref_presets.keys())
    ui_backends = ["say_a_native", "fitq_drama3", "irodori_native", "audiocpp"]

    def ui_switch_backend(backend_sel):
        is_drama = backend_sel in ("say_a_native", "fitq_drama3", "audiocpp")
        opts = state.list_models_for_backend(backend_sel)
        if backend_sel == "audiocpp":
            opts = [m for m in opts if m.endswith(".gguf")]
        val = opts[0] if opts else None
        return (
            gr.update(choices=opts, value=val),
            gr.update(visible=is_drama),   # s_ref_txt
            gr.update(visible=is_drama),   # s_temp
            gr.update(visible=is_drama, value=False),  # s_stream (default OFF for clean waveform UX)
            gr.update(visible=False),      # s_live_audio
            gr.update(visible=is_drama),   # m_ref0_txt
            gr.update(visible=is_drama),   # m_ref1_txt
            gr.update(visible=is_drama),   # m_spk_mode
            gr.update(visible=is_drama),   # m_voice_cfg
            gr.update(visible=is_drama),   # m_temp
        )

    def ui_toggle_stream(stream_on):
        return gr.update(visible=bool(stream_on))

    ui_cancel_lock = threading.Lock()
    active_ui_cancels: List[CancelToken] = []

    def ui_stop_active():
        with ui_cancel_lock:
            tokens = list(active_ui_cancels)
        if not tokens:
            return "현재 실행 중인 생성 작업이 없습니다."
        for tok in tokens:
            tok.cancel("user_stop")
        return "중지 요청을 보냈습니다 (현재 스텝 완료 후 즉시 종료)..."

    def ui_load(dev_str, backend_sel, model_name, vram_save_on):
        eff_mode = "vram_save" if bool(vram_save_on) else (
            "auto" if cfg.default_memory_mode == "vram_save" else cfg.default_memory_mode
        )
        eff_budget = None if bool(vram_save_on) else cfg.default_vram_budget_gib
        yield f"모델 로드 중... ({backend_sel} · {model_name or '기본'} · mode={eff_mode} · 최초 로드 약 15~30초 소요)"
        try:
            fmt = infer_format_from_filename(model_name or "") if model_name else "fitq_3p63bpw"
            res_msg = state.load(
                dev_str,
                fmt,
                backend_sel,
                model_name or "",
                eff_mode,
                cfg.default_family,
                vram_budget_gib=eff_budget,
            )
            yield res_msg
        except ValueError as e:
            yield f"설정 오류: {e}"
        except RuntimeError as e:
            log.warning("UI load runtime error: %s", e)
            yield f"로드 오류: {_format_safe_ui_error(e)}"
        except Exception:
            log.exception("UI load failed")
            yield "로드 오류 (서버 로그를 확인하세요)"

    def ui_clear_cache():
        try:
            res = state.clear_caches()
            after = res.get("after_vram")
            v_str = (
                f" · VRAM {after.get('allocated_gib')}G alloc / {after.get('free_gib')}G free"
                if isinstance(after, dict)
                else ""
            )
            return f"캐시 정리 완료 ({', '.join(res.get('items') or ['없음'])}{v_str})"
        except RuntimeError as e:
            return f"캐시 정리 불가: {_format_safe_ui_error(e)}"
        except Exception:
            log.exception("UI clear_cache failed")
            return "캐시 정리 오류 (서버 로그를 확인하세요)"

    def ui_unload():
        try:
            return state.unload()
        except RuntimeError as e:
            return f"언로드 불가: {_format_safe_ui_error(e)}"
        except Exception:
            log.exception("UI unload failed")
            return "언로드 오류 (서버 로그를 확인하세요)"

    def ui_pick_ref_preset(preset_label):
        item = ref_presets.get(preset_label or "")
        if not item or not item.get("path"):
            return None, gr.update(value=None, visible=False), ""
        return item["path"], gr.update(value=item["path"], visible=True), item["transcript"]

    def ui_preview_ref(path):
        if not path:
            return gr.update(value=None, visible=False)
        return gr.update(value=path, visible=True)

    def _run_ui_synth(
        text: str,
        refs: List[SpeakerRef],
        spk_mode: str,
        voice_cfg: float,
        temp: float,
        seed: int,
        stream_mode: bool,
        *,
        with_live_slot: bool = False,
        prefix_save_ram: bool = True,
    ):
        tok = CancelToken()
        with ui_cancel_lock:
            active_ui_cancels.append(tok)
        try:
            yield from _run_ui_synth_impl(
                state,
                text,
                refs,
                spk_mode,
                voice_cfg,
                temp,
                seed,
                stream_mode,
                with_live_slot=with_live_slot,
                prefix_save_ram=prefix_save_ram,
                cancel_token=tok,
            )
        finally:
            with ui_cancel_lock:
                try:
                    active_ui_cancels.remove(tok)
                except ValueError:
                    pass

    def ui_generate_single(text, ref_wav, ref_text, temp, seed, stream_mode, prefix_save_ram):
        refs: List[SpeakerRef] = []
        if ref_wav:
            refs.append(SpeakerRef(0, ref_wav, (ref_text or "")[:MAX_REF_TEXT_CHARS]))
        yield from _run_ui_synth(
            text, refs, "one take per line", 0.0, temp, seed, stream_mode,
            with_live_slot=True, prefix_save_ram=prefix_save_ram,
        )

    def ui_generate_multi(text, ref0_wav, ref0_txt, ref1_wav, ref1_txt, spk_mode, voice_cfg, temp, seed, prefix_save_ram):
        refs: List[SpeakerRef] = []
        if ref0_wav:
            refs.append(SpeakerRef(0, ref0_wav, (ref0_txt or "")[:MAX_REF_TEXT_CHARS]))
        if ref1_wav:
            refs.append(SpeakerRef(1, ref1_wav, (ref1_txt or "")[:MAX_REF_TEXT_CHARS]))
        yield from _run_ui_synth(
            text, refs, spk_mode, voice_cfg, temp, seed, False,
            with_live_slot=False, prefix_save_ram=prefix_save_ram,
        )

    is_init_drama = default_backend in ("say_a_native", "fitq_drama3", "audiocpp")
    with gr.Blocks(title="Say-A · Drama 3 FITQ & Irodori Studio") as demo:
        gr.Markdown("### Say-A — Drama 3 FITQ & Irodori-TTS Studio")
        with gr.Row():
            dev_dd = gr.Dropdown(label="장치 (GPU)", choices=choices, value=choices[0], scale=3)
            backend_dd = gr.Dropdown(label="엔진", choices=ui_backends, value=default_backend, scale=2)
            model_dd = gr.Dropdown(label="모델", choices=init_models, value=default_model, scale=4)
            load_btn = gr.Button("로드", variant="primary", scale=1)
            clear_cache_btn = gr.Button("캐시 정리", variant="secondary", scale=1)
            unload_btn = gr.Button("언로드", variant="secondary", scale=1)
        with gr.Row():
            status_tb = gr.Textbox(label="상태", value=state.init_status, interactive=False, scale=4)
            vram_save_cb = gr.Checkbox(
                label="VRAM 절약 (공존 모드 · 24G→12G / 12G→8G 상한)",
                value=(cfg.default_memory_mode == "vram_save"),
                scale=2,
            )
            prefix_save_ram_cb = gr.Checkbox(
                label="프리픽스 RAM 절약 (기본 1GB · 해제 시 여유RAM 90%)",
                value=True,
                scale=2,
            )

        with gr.Tabs():
            with gr.Tab("단일 화자"):
                with gr.Row():
                    with gr.Column(scale=3):
                        s_text = gr.Textbox(
                            label="대본",
                            lines=4,
                            value="[sighs] 선생님, 오늘도 정말 수고 많으셨어요! [laughs] 잠깐 쉬었다 가요.",
                        )
                        if len(ref_preset_names) > 1:
                            s_preset = gr.Dropdown(
                                label="내장 참조 음성 샘플",
                                choices=ref_preset_names,
                                value=ref_preset_names[0],
                            )
                        ref_audio_exts = [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac", ".webm"]
                        with gr.Row():
                            with gr.Column(scale=1):
                                s_ref_wav = gr.File(
                                    label="참조 음성 (.wav / .mp3 / .ogg / .flac / .m4a / .opus)",
                                    file_types=ref_audio_exts,
                                    type="filepath",
                                    height=110,
                                )
                                s_ref_preview = gr.Audio(label="참조 음성 미리듣기", type="filepath", interactive=False, visible=False)
                            s_ref_txt = gr.Textbox(
                                label="참조 대본 (권장 · 비워도 생성 가능)",
                                placeholder="참조 음성의 실제 대사를 입력하면 발음·종료(EOS) 안정성이 크게 향상됩니다.",
                                lines=3,
                                visible=is_init_drama,
                            )
                        with gr.Row():
                            s_temp = gr.Slider(0.1, 1.5, value=0.9, step=0.05, label="Temperature", visible=is_init_drama)
                            s_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = 랜덤)")
                            s_stream = gr.Checkbox(label="실시간 스트리밍 (자동재생)", value=False, visible=is_init_drama)
                            s_gen_btn = gr.Button("생성", variant="primary")
                            s_stop_btn = gr.Button("중지", variant="stop")
                    with gr.Column(scale=2):
                        s_live_audio = gr.Audio(label="실시간 스트리밍 재생", type="numpy", streaming=True, autoplay=True, interactive=False, visible=False)
                        s_out_audio = gr.Audio(label="출력 오디오 (완성본 · 재재생/다운로드)", type="numpy", streaming=False, autoplay=False, interactive=False)
                        s_out_info = gr.Textbox(label="결과", interactive=False)

            with gr.Tab("멀티 화자 (연기)"):
                with gr.Row():
                    with gr.Column(scale=3):
                        m_text = gr.Textbox(
                            label="멀티 화자 대본 (<|speaker:0|> / <|speaker:1|>)",
                            lines=5,
                            value="<|speaker:0|> [sighs] 오늘 테스트는 드디어 끝났어?\n<|speaker:1|> [laughs] 응! 이제 바로 들어보자!",
                        )
                        with gr.Row():
                            with gr.Column(scale=1):
                                m_ref0_wav = gr.File(
                                    label="화자 0 참조 음성 (speaker:0 · wav/mp3/ogg/flac)",
                                    file_types=ref_audio_exts,
                                    type="filepath",
                                    height=100,
                                )
                                m_ref0_preview = gr.Audio(label="화자 0 미리듣기", type="filepath", interactive=False, visible=False)
                            m_ref0_txt = gr.Textbox(label="화자 0 참조 대본", lines=2, visible=is_init_drama)
                        with gr.Row():
                            with gr.Column(scale=1):
                                m_ref1_wav = gr.File(
                                    label="화자 1 참조 음성 (speaker:1 · wav/mp3/ogg/flac)",
                                    file_types=ref_audio_exts,
                                    type="filepath",
                                    height=100,
                                )
                                m_ref1_preview = gr.Audio(label="화자 1 미리듣기", type="filepath", interactive=False, visible=False)
                            m_ref1_txt = gr.Textbox(label="화자 1 참조 대본", lines=2, visible=is_init_drama)
                        with gr.Row():
                            m_spk_mode = gr.Dropdown(
                                label="연기 모드",
                                choices=list(DRAMA3_SPEAKER_MODES),
                                value="one take per line",
                                visible=is_init_drama,
                                scale=2,
                            )
                            m_voice_cfg = gr.Slider(0.0, 3.0, value=0.0, step=0.25, label="Voice Guidance (CFG)", visible=is_init_drama, scale=1)
                        with gr.Row():
                            m_temp = gr.Slider(0.1, 1.5, value=0.9, step=0.05, label="Temperature", visible=is_init_drama)
                            m_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = 랜덤)")
                            m_gen_btn = gr.Button("멀티 생성", variant="primary")
                            m_stop_btn = gr.Button("중지", variant="stop")
                    with gr.Column(scale=2):
                        m_out_audio = gr.Audio(label="멀티 출력 오디오", type="numpy", autoplay=False, interactive=False)
                        m_out_info = gr.Textbox(label="결과", interactive=False)

        backend_dd.change(
            ui_switch_backend,
            inputs=[backend_dd],
            outputs=[model_dd, s_ref_txt, s_temp, s_stream, s_live_audio, m_ref0_txt, m_ref1_txt, m_spk_mode, m_voice_cfg, m_temp],
        )
        s_stream.change(ui_toggle_stream, inputs=[s_stream], outputs=[s_live_audio])
        s_ref_wav.change(ui_preview_ref, inputs=[s_ref_wav], outputs=[s_ref_preview])
        m_ref0_wav.change(ui_preview_ref, inputs=[m_ref0_wav], outputs=[m_ref0_preview])
        m_ref1_wav.change(ui_preview_ref, inputs=[m_ref1_wav], outputs=[m_ref1_preview])
        if len(ref_preset_names) > 1:
            s_preset.change(ui_pick_ref_preset, inputs=[s_preset], outputs=[s_ref_wav, s_ref_preview, s_ref_txt])
        load_btn.click(ui_load, inputs=[dev_dd, backend_dd, model_dd, vram_save_cb], outputs=[status_tb])
        clear_cache_btn.click(ui_clear_cache, inputs=[], outputs=[status_tb])
        unload_btn.click(ui_unload, inputs=[], outputs=[status_tb])
        s_gen_btn.click(
            ui_generate_single,
            inputs=[s_text, s_ref_wav, s_ref_txt, s_temp, s_seed, s_stream, prefix_save_ram_cb],
            outputs=[s_out_audio, s_live_audio, s_out_info],
        )
        s_stop_btn.click(ui_stop_active, inputs=[], outputs=[s_out_info], queue=False)
        m_gen_btn.click(
            ui_generate_multi,
            inputs=[m_text, m_ref0_wav, m_ref0_txt, m_ref1_wav, m_ref1_txt, m_spk_mode, m_voice_cfg, m_temp, m_seed, prefix_save_ram_cb],
            outputs=[m_out_audio, m_out_info],
        )
        m_stop_btn.click(ui_stop_active, inputs=[], outputs=[m_out_info], queue=False)

    return gr.mount_gradio_app(api, demo, path="/"), state


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


from .tunnels import (  # noqa: E402
    start_cloudflare_quick_tunnel as _start_cloudflare_quick_tunnel,
    start_gradio_share_tunnel as _start_gradio_share_tunnel,
    stop_tunnel_proc as _stop_tunnel_proc,
)


def build_arg_parser() -> argparse.ArgumentParser:
    default_port_raw = os.environ.get("SAY_A_PORT", "8877").strip()
    try:
        default_port = int(default_port_raw) if default_port_raw else 8877
    except ValueError:
        default_port = 8877

    parser = argparse.ArgumentParser(description="Say-A Hardened Universal TTS Inference Studio + REST API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port, help="HTTP server port (default: 8877, or SAY_A_PORT)")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--allow-unauthenticated-lan", action="store_true")
    parser.add_argument("--share", action="store_true", help="Open a temporary public *.gradio.live HTTPS tunnel (useful on Colab)")
    parser.add_argument(
        "--cloudflare-tunnel",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SAY_A_CLOUDFLARE_TUNNEL", False),
        help="Open an optional Cloudflare Quick Tunnel (*.trycloudflare.com); default: disabled (--no-cloudflare-tunnel)",
    )
    parser.add_argument(
        "--cloudflared-bin",
        default=os.environ.get("SAY_A_CLOUDFLARED_BIN", "cloudflared"),
        help="Path or command name for cloudflared binary when --cloudflare-tunnel is enabled",
    )
    parser.add_argument("--model-dir", default=None, help="Allowlisted directory containing .gguf models")
    parser.add_argument("--allowed-ref-dir", default=None, help="Optional allowlisted directory for server-side ref audio")
    parser.add_argument("--voice-dir", default=None, help="Optional persistent directory for Fish Audio /model voices")
    parser.add_argument("--audiocpp-bin", default=DEFAULT_AUDIOCPP_BIN, help="Path to audiocpp_cli or audiocpp_server binary")
    parser.add_argument("--upstream-url", default="http://127.0.0.1:8000", help="OpenAI/vLLM-Omni/SGLang-Omni HTTP endpoint")
    parser.add_argument("--gptsovits-url", default="http://127.0.0.1:9880", help="GPT-SoVITS api_v2 HTTP endpoint")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--memory-mode", default="auto", choices=list(MEMORY_MODES), help="Memory preset (auto, vram_save, full_vram, t4_safe, ssd_cache_*)")
    parser.add_argument("--vram-budget", type=float, default=0.0, help="Explicit VRAM cap in GiB (0 = auto; overrides device VRAM ceiling)")
    parser.add_argument("--family", default="auto", choices=list(AUDIOCPP_TTS_FAMILIES))
    parser.add_argument("--autoload", action="store_true", help="Automatically load first allowed model on startup")
    parser.add_argument("--allow-dry-run-api", action="store_true", help="Allow API endpoints to serve synthetic dry-run audio before a real model is loaded (testing only)")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("SAY_A_API_KEY") or os.environ.get("DRAMA3_API_KEY", "")
    validate_bind_policy(
        args.host,
        api_key,
        args.allow_unauthenticated_lan,
        share=bool(args.share),
        cloudflare_tunnel=bool(args.cloudflare_tunnel),
    )

    cfg = ServerConfig(
        api_key=api_key,
        allowed_ref_dir=args.allowed_ref_dir,
        allowed_model_dir=args.model_dir,
        voice_dir=args.voice_dir,
        audiocpp_bin=args.audiocpp_bin,
        upstream_url=args.upstream_url,
        gptsovits_url=args.gptsovits_url,
        max_concurrency=args.max_concurrency,
        default_memory_mode=args.memory_mode,
        default_vram_budget_gib=(args.vram_budget if args.vram_budget > 0.0 else None),
        default_family=args.family,
        autoload=args.autoload,
        allow_dry_run_api=args.allow_dry_run_api,
    )
    app, _ = create_server(cfg)
    if args.share:
        threading.Thread(target=_start_gradio_share_tunnel, args=(args.port,), daemon=True).start()
    cf_proc: Optional[subprocess.Popen] = None
    if args.cloudflare_tunnel:
        cf_proc = _start_cloudflare_quick_tunnel(args.port, args.cloudflared_bin)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        _stop_tunnel_proc(cf_proc)


if __name__ == "__main__":
    main()
