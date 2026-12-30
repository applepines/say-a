"""Single unified Drama 3 execution pipeline: streaming-first, offline = collect(events)."""
from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np

from ...audio import SAMPLE_RATE
from ..base import CancelToken, Outcome, PCM, SynthesisRequest
from .budget import estimate_group_runtime_vram_bytes
from .dac import CanonicalDacCursor, DAC_FRAME_SAMPLES, DacDecodeStage, DacWindow
from .prefix import PrefixCacheStore
from .prompt import AlignmentError, EncodedRef, PromptPair, render_take, split_take_spans
from .refs import ReferenceEncoderCache
from .resources import ResourceManager
from .script import GUIDED_MODES, PlannedScript, TakeSpec, plan_script
from .tail import TailPolicy, TailProcessor

if TYPE_CHECKING:
    from .decode import GroupResult, GroupSpec, RowOutcome

log = logging.getLogger("say_a.backends.drama3.pipeline")


class _InternalRunCancel(CancelToken):
    """Scoped cancel token mirroring external consumer cancel without mutating it on internal stops (P1-01)."""

    def __init__(self, external: CancelToken) -> None:
        super().__init__()
        self._external = external

    def is_set(self) -> bool:
        return self._external.is_set() or super().is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self._external.is_set():
            return True
        return super().wait(timeout=timeout)

    @property
    def reason(self) -> str:
        if self._external.is_set():
            return self._external.reason
        return super().reason


def ready_groups(
    plan: PlannedScript,
    voiced: frozenset[int],
    *,
    batch_limit: int = 1,
    guidance: float = 0.0,
) -> Iterator[Tuple[int, ...]]:
    """Yield consecutive ready take-ID groups respecting speaker dependency, line_head & frame-cap parity."""
    n = len(plan.takes)
    if n == 0:
        return
    eff_batch = (
        min(8, max(1, int(batch_limit)))
        if (plan.mode == "one take per line" and float(guidance or 0.0) <= 0.0)
        else 1
    )
    completed_speakers: set[int] = set(voiced)
    first = 0
    while first < n:
        if eff_batch <= 1:
            tk = plan.takes[first]
            yield (tk.id,)
            completed_speakers.update(tk.speakers)
            first += 1
            continue

        group: List[int] = []
        group_speakers: set[int] = set()
        for tid in range(first, min(first + eff_batch, n)):
            tk = plan.takes[tid]
            spk = tk.speakers[0]
            # Unvoiced speaker must complete its first take before a second take can batch alongside it
            if spk not in completed_speakers and spk in group_speakers:
                break
            # Never mix line_head=True/False or mismatched frame caps in a single batch
            if group:
                g0 = plan.takes[group[0]]
                if tk.lines != g0.lines or tk.max_frames != g0.max_frames:
                    break
            group.append(tk.id)
            group_speakers.add(spk)

        yield tuple(group)
        for tid in group:
            completed_speakers.update(plan.takes[tid].speakers)
        first += len(group)


def _extract_semantic_codes_np(frames: Any, sem_start: int, sem_end: int, num_cb: int) -> np.ndarray:
    if hasattr(frames, "detach"):
        arr = frames.detach().cpu().numpy()
    else:
        arr = np.asarray(frames)
    if arr.size == 0:
        return np.zeros((num_cb, 0), dtype=np.int64)
    col0 = arr[:, 0]
    mask = (col0 >= sem_start) & (col0 <= sem_end)
    if not np.any(mask):
        return np.zeros((num_cb, 0), dtype=np.int64)
    return np.ascontiguousarray(arr[mask, 1 : 1 + num_cb].T, dtype=np.int64)


def _parse_tail_policy(extra: Optional[Dict[str, Any]]) -> TailPolicy:
    ext = extra or {}
    trim_eos = bool(ext.get("trim_eos", False))
    raw_abort = ext.get("abort_silence_s", None)
    abort_s = float(raw_abort) if (raw_abort is not None and float(raw_abort) > 0.0) else None
    return TailPolicy(trim_eos=trim_eos, abort_silence_s=abort_s)


def _select_capacity_bucket(needed_cap: int, persist_enabled: bool) -> int:
    if not persist_enabled:
        return needed_cap
    if needed_cap <= 1024:
        return 1024
    if needed_cap <= 2048:
        return 2048
    if needed_cap <= 4096:
        return 4096
    return needed_cap


def _model_cache_geometry(drama3: Any) -> Tuple[int, int, int, int, int]:
    """Extract `(n_full_attn, n_linear_attn, n_tower_attn, n_kv_heads, head_dim)` safely for mocks & real models."""
    cfg = getattr(drama3, "config", None)
    n_full = 10
    n_lin = 30
    n_tower = 13
    n_kv = 2
    hdim = 256
    if cfg is not None:
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types:
            n_lin = sum(1 for lt in layer_types if lt == "linear_attention")
            n_full = max(1, len(layer_types) - n_lin)
        n_kv = int(getattr(cfg, "num_key_value_heads", n_kv) or n_kv)
        hdim = int(getattr(cfg, "head_dim", hdim) or hdim)
        tcfg = getattr(cfg, "tower", None)
        if tcfg is not None:
            sl = int(getattr(tcfg, "num_shared_layers", 4) or 4)
            rl = int(getattr(tcfg, "num_residual_layers", 9) or 9)
            n_tower = sl + rl
    return n_full, n_lin, n_tower, n_kv, hdim


def run_pipeline(
    req: SynthesisRequest,
    *,
    drama3: Any,
    codec: Any,
    decode_codec: Any,
    resources: ResourceManager,
    ref_encoder: ReferenceEncoderCache,
    prefix_store: Optional[PrefixCacheStore],
    cancel: CancelToken,
    emit_pcm: Callable[[PCM], None],
    generation: int = 0,
    w8a8_tower: bool = True,
    tidy_ref: bool = True,
    bucket_pad: bool = False,
    run_group_fn: Optional[Callable[..., GroupResult]] = None,
    decode_fn: Optional[Callable[[DacWindow, Any, bool], np.ndarray]] = None,
    render_fn: Optional[Callable[..., PromptPair]] = None,
    refs_override: Optional[Sequence[Any]] = None,
) -> Outcome:
    """THE single unified Drama 3 execution pipeline (never branches on `req.stream`!).

    Steps:
      begin_request -> resolve refs -> plan_script -> ready_groups -> render_take ->
      admit_group_runner -> run_group -> chronological semantic commit ->
      CanonicalDacCursor -> DacDecodeStage -> TailProcessor -> emit_pcm -> drain -> Outcome.
    """
    t_job_start = time.perf_counter()
    ext = dict(req.extra or {})
    tail_policy = _parse_tail_policy(ext)
    # Always reapply prefix RAM policy per request so prior requests never leak expanded policy (P2-01).
    if prefix_store is not None:
        prefix_store.set_policy(save_ram=bool(ext.get("prefix_cache_save_ram", True)))

    # Reset per-request sticky CPU fallback strictly ONCE at the request boundary (P1-08).
    resources.begin_request()

    if cancel.is_set():
        return Outcome(
            status="cancelled",
            reason=cancel.reason or "cancelled",
            metrics={"elapsed_s": 0.0, "emitted_samples": 0, "delivery": "cancelled"},
        )

    run_cancel = _InternalRunCancel(cancel)

    # 1. Encode references (with duration-aware admission & optional local ASR opt-in)
    t_ref0 = time.perf_counter()
    if refs_override is not None:
        refs = list(refs_override)
    else:
        refs = ref_encoder.encode_refs(
            req.references,
            codec=codec,
            resources=resources,
            tidy=tidy_ref,
            generation=generation,
            auto_transcribe=bool(ext.get("auto_transcribe", False)),
            cancel=run_cancel,
        )
    reference_encode_s = time.perf_counter() - t_ref0

    if cancel.is_set():
        return Outcome(
            status="cancelled",
            reason=cancel.reason or "cancelled",
            metrics={"elapsed_s": time.perf_counter() - t_job_start, "reference_encode_s": reference_encode_s, "emitted_samples": 0},
        )

    voiced_set: set[int] = set()
    for r in refs:
        if isinstance(r, EncodedRef):
            voiced_set.add(r.speaker_id)
        else:
            from ..drama3_prompt import speaker_of

            voiced_set.add(speaker_of(r[0]))
    voiced = frozenset(voiced_set)

    # 2. Canonical single script plan
    plan = plan_script(req, voiced=voiced)
    guidance = float(req.voice_guidance or 0.0) if plan.mode in GUIDED_MODES else 0.0
    groups = list(ready_groups(plan, voiced, batch_limit=int(req.batch_size or 1), guidance=guidance))

    if plan.mode == "one take per speaker":
        delivery_mode = "reorder_buffered"
    elif any(len(g) > 1 for g in groups) or guidance > 0.0:
        delivery_mode = "group_buffered"
    else:
        delivery_mode = "incremental"

    config = drama3.config
    num_cb = int(config.tower.num_codebooks)
    sem_start = int(config.semantic_start_token_id)
    sem_end = int(config.semantic_end_token_id)
    sep_id = int(drama3.tokenizer.token_to_id("<|audio_separator|>"))
    n_full_attn, n_linear_attn, n_tower_attn, n_kv_heads, head_dim = _model_cache_geometry(drama3)

    # 3. Canonical single semantic cursor + DAC stage + Tail processor
    tail = TailProcessor(tail_policy, sr=SAMPLE_RATE)

    pcm_seq = 0
    sample_offset = 0
    first_pcm_s: Optional[float] = None
    silence_aborted = False

    def _emit_array(arr: np.ndarray) -> None:
        nonlocal pcm_seq, sample_offset, first_pcm_s
        # Check ONLY external consumer cancel here so committed PCM emitted at silence_abort survives (P1-01).
        if arr is None or arr.size == 0 or cancel.is_set():
            return
        if first_pcm_s is None:
            first_pcm_s = time.perf_counter() - t_job_start
        chunk = PCM(seq=pcm_seq, offset=sample_offset, sr=SAMPLE_RATE, audio=arr)
        pcm_seq += 1
        sample_offset += int(chunk.audio.size)
        emit_pcm(chunk)

    def _on_decoded_pcm(wav: np.ndarray, _win: DacWindow) -> None:
        nonlocal silence_aborted
        res = tail.push(wav)
        if res.emit.size > 0:
            _emit_array(res.emit)
        if res.abort:
            silence_aborted = True
            run_cancel.cancel("silence_abort")

    dec_mod = decode_codec if decode_codec is not None else (codec.model if codec is not None else None)
    use_dec_only = decode_codec is not None
    evict_fn = getattr(drama3, "clear_persistent_runner", None)
    dac_stage = DacDecodeStage(
        dec_mod=dec_mod,
        use_decode_only=use_dec_only,
        resources=resources,
        bucket_pad=bucket_pad,
        on_pcm=_on_decoded_pcm,
        cancel=run_cancel,
        allow_evict_runner=False,
        evict_runner_fn=evict_fn,
        decode_fn=decode_fn,
    )
    cursor_ctx = (
        0
        if dac_stage.dac_mode == "stateful"
        else (resources.placement.dac_context if resources.placement.dac_context > 0 else 48)
    )
    cursor = CanonicalDacCursor(
        window_frames=resources.placement.dac_window,
        context_frames=cursor_ctx,
        num_codebooks=num_cb,
    )

    # Reorder buffer for `one take per speaker` (holds ONLY positions behind the first gap!)
    pending_positions: Dict[int, np.ndarray] = {}
    next_commit_pos = 0

    def _flush_ready_positions(*, allow_evict_runner: bool = False) -> None:
        nonlocal next_commit_pos
        while next_commit_pos in pending_positions:
            codes_np = pending_positions.pop(next_commit_pos)
            next_commit_pos += 1
            for win in cursor.push(codes_np, end=False):
                dac_stage.submit(win, allow_evict_runner=allow_evict_runner)

    # Track last-use of each take for history pruning (release rows at last use!)
    last_needed_by: Dict[int, int] = {}
    for tk in plan.takes:
        for hid in tk.history_ids:
            last_needed_by[hid] = max(last_needed_by.get(hid, -1), tk.id)
        if tk.heard_id is not None:
            last_needed_by[tk.heard_id] = max(last_needed_by.get(tk.heard_id, -1), tk.id)

    history: Dict[int, Any] = {}
    group_telemetry: List[Dict[str, Any]] = []
    row_terminations: List[str] = []
    missing_take_ids: List[int] = []
    total_semantic_frames = 0
    total_active_semantic_frames = 0
    total_structural_rows = 0
    total_llm_active_s = 0.0
    total_prefill_s = 0.0
    total_warmup_s = 0.0
    total_capture_s = 0.0

    if run_group_fn is None:
        from .decode import GroupSpec as _GroupSpec, run_group as _default_run_group
        group_exec = _default_run_group
        group_spec_cls = _GroupSpec
    else:
        from .decode import GroupSpec as _GroupSpec
        group_exec = run_group_fn
        group_spec_cls = _GroupSpec
    prompt_render = render_fn or render_take
    warnings: List[str] = list(plan.warnings)
    alignment_error_msg: Optional[str] = None
    persist_flag = os.environ.get("SAY_A_PERSIST_GRAPH", "1").strip() != "0"

    try:
        for g_idx, group in enumerate(groups):
            if run_cancel.is_set():
                break
            is_final_group = g_idx == (len(groups) - 1)
            pairs = [
                prompt_render(
                    plan.takes[tid],
                    plan,
                    refs,
                    history,
                    guidance,
                    drama3.tokenizer,
                    config,
                )
                for tid in group
            ]
            g0 = plan.takes[group[0]]
            has_contrast = any(p.contrast is not None for p in pairs)
            contrasts = [p.contrast for p in pairs] if has_contrast else None
            spec = group_spec_cls(
                take_ids=group,
                max_frames=max(plan.takes[tid].max_frames for tid in group),
                temperature=float(req.temperature),
                top_k=int(req.top_k),
                top_p=float(req.top_p),
                seed=g0.seed,
                lines=g0.lines,
                guidance=guidance if has_contrast else 0.0,
                w8a8_tower=w8a8_tower,
                emit_cadence=max(4, min(8 if dac_stage.dac_mode == "stateful" else 16, cursor.window_frames // 2)),
            )

            # Group-boundary batch-aware VRAM admission BEFORE runner cache allocation (P1-05, P1-08)
            phys_batch = len(pairs) * (2 if has_contrast else 1)
            prompt_lens = [len(p.positive) for p in pairs]
            if has_contrast and contrasts is not None:
                prompt_lens.extend(len(c) for c in contrasts if c is not None)
            max_prompt = max(prompt_lens) if prompt_lens else 1
            ragged = len(set(prompt_lens)) > 1
            needed_cap = max_prompt + spec.max_frames + spec.check_every + 8
            est_cap = _select_capacity_bucket(needed_cap, persist_flag and (phys_batch == 1 or resources.placement.mode == "full_vram"))
            existing_runner = getattr(drama3, "_persistent_runner", None)
            reusing_runner = False
            reclaimable_runner_b = 0
            if isinstance(existing_runner, dict) and not existing_runner.get("in_use", False):
                rk = existing_runner.get("key")
                if isinstance(rk, tuple) and len(rk) >= 12:
                    old_b = int(rk[2])
                    old_lines = bool(rk[3])
                    old_cap = int(rk[11])
                    if old_b == phys_batch and old_lines == spec.lines and old_cap == est_cap:
                        reusing_runner = True
                    else:
                        old_cache_b, _, _ = estimate_group_runtime_vram_bytes(
                            physical_batch=old_b,
                            capacity=old_cap,
                            n_full_attn=n_full_attn,
                            n_linear_attn=n_linear_attn,
                            n_tower_attn=n_tower_attn,
                            n_kv_heads=n_kv_heads,
                            head_dim=head_dim,
                        )
                        reclaimable_runner_b = old_cache_b
            # If staged GPU DAC is resident from an earlier group and runner will reallocate/grow,
            # proactively park staged DAC & reset admission so runner allocation never fights stale DAC (P1-08).
            if g_idx > 0 and resources.dac_state == "GPU_STAGED" and not reusing_runner:
                resources.release_staged_dac()
                dac_stage.reset_admission()

            resources.admit_group_runner(
                physical_batch=phys_batch,
                capacity=est_cap,
                max_prompt=max_prompt,
                ragged=ragged,
                reusing_existing_runner=reusing_runner,
                reclaimable_idle_runner_bytes=reclaimable_runner_b,
                evict_runner_fn=evict_fn,
                on_dac_parked=dac_stage.reset_admission,
                n_full_attn=n_full_attn,
                n_linear_attn=n_linear_attn,
                n_tower_attn=n_tower_attn,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
            )

            incremental_this_group = (
                plan.mode != "one take per speaker"
                and len(group) == 1
                and not has_contrast
            )
            streamed_row_count = 0

            def _on_rows(_tid: int, row_offset: int, rows_chunk: Any) -> None:
                nonlocal streamed_row_count
                if not incremental_this_group or run_cancel.is_set():
                    return
                if row_offset < streamed_row_count:
                    rows_chunk = rows_chunk[streamed_row_count - row_offset :]
                if len(rows_chunk) == 0:
                    return
                streamed_row_count = row_offset + len(rows_chunk)
                sem_codes = _extract_semantic_codes_np(rows_chunk, sem_start, sem_end, num_cb)
                if sem_codes.shape[1] > 0:
                    for win in cursor.push(sem_codes, end=False):
                        # Runner is active during incremental callbacks: NEVER evict it!
                        dac_stage.submit(win, allow_evict_runner=False)

            gres = group_exec(
                drama3,
                [p.positive for p in pairs],
                spec,
                contrasts=contrasts,
                prefix_store=prefix_store,
                cancel=run_cancel,
                on_rows=_on_rows if incremental_this_group else None,
            )

            g_warmup_s = float(getattr(gres, "warmup_s", 0.0) or 0.0)
            g_sem_total = sum(r.semantic_frames for r in gres.rows)
            g_act_sem = (
                int(gres.active_semantic_frames)
                if getattr(gres, "active_semantic_frames", None) is not None
                else g_sem_total
            )
            total_prefill_s += gres.prefill_s
            total_warmup_s += g_warmup_s
            total_capture_s += gres.graph_capture_s
            total_llm_active_s += gres.llm_active_s
            total_active_semantic_frames += g_act_sem

            off_st = dict(getattr(gres, "offload_stats", None) or {})
            group_telemetry.append(
                {
                    "group_seed": gres.group_seed,
                    "take_ids": list(gres.take_ids),
                    "physical_batch": gres.physical_batch,
                    "capacity": gres.capacity,
                    "lines": gres.lines,
                    "graph_captured": bool(gres.graph_captured),
                    "graph_reused": bool(gres.graph_reused),
                    "transport_mode": str(gres.transport_mode),
                    "prefix_cache_hit": bool(gres.prefix_cache_hit),
                    "prefix_cache_len": int(gres.prefix_cache_len),
                    "prefill_s": round(gres.prefill_s, 4),
                    "warmup_s": round(g_warmup_s, 4),
                    "graph_capture_s": round(gres.graph_capture_s, 4),
                    "llm_active_s": round(gres.llm_active_s, 4),
                    "steps": gres.steps,
                    "semantic_frames": g_sem_total,
                    "active_semantic_frames": g_act_sem,
                    "structural_rows": sum(r.structural_rows for r in gres.rows),
                    "terminations": [r.termination for r in gres.rows],
                    "offloaded_moe_layers": int(off_st.get("offloaded_moe_layers", 0)),
                    "decode_cache_hit_pct": float(off_st.get("decode_cache_hit_pct", 100.0)),
                    "decode_h2d_gib": float(off_st.get("decode_h2d_gib", 0.0)),
                    "prefill_h2d_gib": float(off_st.get("prefill_h2d_gib", 0.0)),
                }
            )

            # Runner session has now exited for this group; after the FINAL group, runner is genuinely idle (P2-03).
            post_group_allow_evict = is_final_group
            for row_out in gres.rows:
                tk = plan.takes[row_out.take_id]
                row_terminations.append(row_out.termination)
                total_semantic_frames += row_out.semantic_frames
                total_structural_rows += row_out.structural_rows

                if (
                    row_out.semantic_frames == 0
                    and row_out.termination != "cancelled"
                    and not run_cancel.is_set()
                    and not silence_aborted
                ):
                    missing_take_ids.append(row_out.take_id)

                if len(row_out.frames) > 0 and last_needed_by.get(tk.id, -1) >= tk.id:
                    history[tk.id] = row_out.frames

                if incremental_this_group:
                    # Feed ONLY unseen suffix rows not already delivered by `_on_rows`!
                    if len(row_out.frames) > streamed_row_count and not run_cancel.is_set():
                        tail_rows = row_out.frames[streamed_row_count:]
                        sem_codes = _extract_semantic_codes_np(tail_rows, sem_start, sem_end, num_cb)
                        if sem_codes.shape[1] > 0:
                            for win in cursor.push(sem_codes, end=False):
                                dac_stage.submit(win, allow_evict_runner=post_group_allow_evict)
                elif plan.mode == "one take per speaker":
                    # Strict separator alignment prevents merging a tail onto the wrong speaker or silently omitting!
                    spans = split_take_spans(tk, row_out.frames, config, sep_id, strict=True)
                    for pos, _meta, codes_t in spans:
                        c_np = (
                            codes_t.detach().cpu().numpy()
                            if hasattr(codes_t, "detach")
                            else np.asarray(codes_t, dtype=np.int64)
                        )
                        pending_positions[pos] = np.ascontiguousarray(c_np, dtype=np.int64)
                    _flush_ready_positions(allow_evict_runner=post_group_allow_evict)
                else:
                    # Group-buffered (B>1 or CFG): commit completed take codes in chronological order
                    sem_codes = _extract_semantic_codes_np(row_out.frames, sem_start, sem_end, num_cb)
                    if sem_codes.shape[1] > 0:
                        for win in cursor.push(sem_codes, end=False):
                            dac_stage.submit(win, allow_evict_runner=post_group_allow_evict)

            # Release history rows whose last consumer has completed
            max_done_id = max(group)
            for hid in list(history.keys()):
                if last_needed_by.get(hid, -1) <= max_done_id:
                    del history[hid]

        # Finalize chronological DAC cursor & drain CPU lane (all groups done -> runner idle, P2-03)
        if not run_cancel.is_set():
            if plan.mode == "one take per speaker" and next_commit_pos != plan.position_count:
                raise AlignmentError(
                    f"alignment_error: committed {next_commit_pos}/{plan.position_count} speaker positions"
                )
            for win in cursor.push(np.zeros((num_cb, 0), dtype=np.int64), end=True):
                dac_stage.submit(win, allow_evict_runner=True)

        dac_stage.drain()

        # Finalize tail processor ONLY after all decoded windows have drained!
        all_eos = (
            bool(row_terminations)
            and all(t == "eos" for t in row_terminations)
            and not missing_take_ids
        )
        tail_fin = tail.finish(verified_eos=(all_eos and not run_cancel.is_set() and not silence_aborted))
        if tail_fin.emit.size > 0 and not cancel.is_set():
            _emit_array(tail_fin.emit)

    except AlignmentError as aerr:
        alignment_error_msg = str(aerr)
        run_cancel.cancel("alignment_error")
        try:
            dac_stage.drain()
        except Exception:
            pass
    except BaseException:
        run_cancel.cancel("pipeline_error")
        try:
            dac_stage.drain()
        except Exception:
            pass
        raise

    elapsed_s = max(1e-6, time.perf_counter() - t_job_start)
    audio_dur_s = sample_offset / float(SAMPLE_RATE)
    # Match numerator semantic frames strictly to the steady-state execution interval `total_llm_active_s` (P2-04).
    llm_audio_s = total_active_semantic_frames * (DAC_FRAME_SAMPLES / float(SAMPLE_RATE))
    llm_rt_x = (llm_audio_s / total_llm_active_s) if (total_llm_active_s > 1e-6 and total_active_semantic_frames > 0) else None
    e2e_rt_x = (audio_dur_s / elapsed_s) if elapsed_s > 1e-6 else 0.0

    status: Literal["succeeded", "incomplete", "cancelled", "failed"]
    reason: str
    if alignment_error_msg is not None:
        status = "failed"
        reason = alignment_error_msg
    elif silence_aborted:
        status = "incomplete"
        reason = "silence_abort"
    elif cancel.is_set():
        status = "cancelled"
        reason = cancel.reason or "cancelled"
    elif any(t == "frame_limit" for t in row_terminations):
        status = "incomplete" if sample_offset > 0 else "failed"
        reason = "frame_limit"
    elif sample_offset == 0:
        status = "failed"
        reason = "zero_frames_eos"
    elif missing_take_ids:
        status = "incomplete"
        reason = f"zero_frames_eos:takes={missing_take_ids}"
    else:
        status = "succeeded"
        reason = "eos"

    metrics: Dict[str, Any] = {
        "generation": generation,
        "seed": int(req.seed) & 0x7FFFFFFF,
        "speaker_mode": plan.mode,
        "delivery": delivery_mode,
        "reference_encode_s": round(reference_encode_s, 4),
        "prefill_s": round(total_prefill_s, 4),
        "warmup_s": round(total_warmup_s, 4),
        "graph_capture_s": round(total_capture_s, 4),
        "llm_active_s": round(total_llm_active_s, 4),
        "llm_rt_x": round(llm_rt_x, 3) if llm_rt_x is not None else None,
        "dac_device": dac_stage.dac_device,
        "dac_mode": dac_stage.dac_mode,
        "dac_compute_dtype": dac_stage.compute_dtype,
        "compute_dtype": dac_stage.compute_dtype,
        "dac_reason": dac_stage.admit_reason,
        "dac_s": round(dac_stage.dac_s, 4),
        "dac_downgrades": list(dac_stage.downgrades),
        "first_pcm_s": round(first_pcm_s, 4) if first_pcm_s is not None else None,
        "elapsed_s": round(elapsed_s, 4),
        "duration_s": round(audio_dur_s, 4),
        "rt_mult": round(e2e_rt_x, 3),
        "rtf": round(elapsed_s / max(audio_dur_s, 1e-6), 3) if audio_dur_s > 0.0 else None,
        "generated_semantic_frames": total_semantic_frames,
        "active_semantic_frames": total_active_semantic_frames,
        "structural_rows": total_structural_rows,
        "missing_take_ids": list(missing_take_ids),
        "decoded_samples": dac_stage.decoded_samples,
        "trimmed_samples": tail.trimmed_samples,
        "partial_trim": tail.partial_trim,
        "emitted_samples": sample_offset,
        "silence_auto_stopped": bool(silence_aborted),
        "termination_reason": reason,
        "takes": group_telemetry,
    }
    return Outcome(status=status, reason=reason, metrics=metrics, warnings=tuple(warnings))
