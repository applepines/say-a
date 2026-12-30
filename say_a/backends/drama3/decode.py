"""Per-group decode execution: disjoint timing, per-row completion outcomes & contiguous row emission."""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..base import CancelToken
from ..drama3_fast_decode import (
    _collect_offload_stats,
    _reset_offload_stats,
    _sync_step_in_graph,
)
from ..drama3_standalone import RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P
from .prefill import run_prefill
from .prefix import PrefixCacheStore
from .runner import (
    RunnerBundle,
    checkout_or_allocate_runner,
    dev_sync,
    prepare_and_capture,
    publish_if_eligible,
    runner_guard,
)

RowTermination = Literal["eos", "frame_limit", "cancelled"]


@dataclass(frozen=True)
class GroupSpec:
    take_ids: Tuple[int, ...]
    max_frames: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    lines: bool
    guidance: float = 0.0
    check_every: int = 4
    w8a8_tower: bool = True
    emit_cadence: int = 16
    capture_fail_stage: Optional[str] = None
    return_step0_logits: bool = False


@dataclass(frozen=True)
class RowOutcome:
    take_id: int
    termination: RowTermination
    frames: torch.Tensor              # CPU contiguous int64 [N, 1+C] (trimmed before EOS)
    semantic_frames: int
    structural_rows: int


@dataclass
class GroupResult:
    rows: List[RowOutcome]
    group_seed: int
    take_ids: Tuple[int, ...]
    physical_batch: int
    capacity: int
    lines: bool
    graph_captured: bool
    graph_reused: bool
    transport_mode: str
    prefix_cache_hit: bool
    prefix_cache_len: int
    prefill_s: float
    graph_capture_s: float
    llm_active_s: float
    steps: int
    cancelled: bool
    warmup_s: float = 0.0
    active_semantic_frames: Optional[int] = None
    offload_stats: Dict[str, Any] = field(default_factory=dict)
    step0_logits: Optional[torch.Tensor] = None


def run_group(
    drama3: Any,
    prompts: Sequence[torch.Tensor],
    spec: GroupSpec,
    *,
    contrasts: Optional[Sequence[torch.Tensor]] = None,
    prefix_store: Optional[PrefixCacheStore] = None,
    cancel: Optional[CancelToken] = None,
    on_runner_ready: Optional[Callable[[], None]] = None,
    on_rows: Optional[Callable[[int, int, torch.Tensor], None]] = None,
) -> GroupResult:
    """Execute one ready group (`B = len(prompts)` or `2B` with CFG) with exact per-row outcomes.

    Invariants:
      - `on_runner_ready()` fires AT MOST ONCE, strictly AFTER warmup + capture completes (or warm checkout).
      - `on_rows(take_id, row_offset, rows_cpu)` delivers contiguous newly observed pre-EOS rows when B=1 & no CFG.
      - `llm_active_s` excludes `on_rows` callback wall time so GPU/CPU DAC work never contaminates LLM RTx.
      - Per-row `termination` (`eos | frame_limit | cancelled`) is computed individually for EVERY batch row!
    """
    tok = cancel or CancelToken()
    max_frames = max(1, int(spec.max_frames))
    check_every = max(1, int(spec.check_every))

    active_guidance = float(spec.guidance) if (spec.guidance and spec.guidance > 0.0 and contrasts is not None) else 0.0
    if active_guidance > 0.0:
        assert contrasts is not None and len(contrasts) == len(prompts)
        run_prompts: List[torch.Tensor] = []
        for p, c in zip(prompts, contrasts):
            run_prompts.append(p)
            run_prompts.append(c)
    else:
        run_prompts = list(prompts)

    B = len(run_prompts)
    assert B >= 1
    config = drama3.config
    backbone, dtype = drama3.model.model, drama3.model.dtype
    layers, devices, norm, audio_head, tower = drama3.parts()
    device = devices[0]
    codebooks = 1 + int(config.tower.num_codebooks)
    eos_id = int(config.eos_token_id)
    sem_start = int(config.semantic_start_token_id)
    sem_end = int(config.semantic_end_token_id)

    def embed_fn(frames: torch.Tensor) -> torch.Tensor:
        return tower.embed_backbone(frames, backbone.embed_tokens(frames[:, 0]).to(dtype))

    t_start = time.perf_counter()
    bundle_ref: List[Optional[RunnerBundle]] = [None]

    dev_ctx = (
        torch.cuda.device(device)
        if (device.type == "cuda" and torch.cuda.is_available())
        else contextlib.nullcontext()
    )
    max_prompt = max(len(p) for p in run_prompts)
    needed_cap = max_prompt + max_frames + check_every + 8

    with dev_ctx, torch.inference_mode(), drama3.session(needed_cap * B), runner_guard(drama3, layers, device, bundle_ref):
        _reset_offload_stats(layers)

        bundle = checkout_or_allocate_runner(
            drama3=drama3,
            backbone=backbone,
            layers=layers,
            tower=tower,
            device=device,
            dtype=dtype,
            B=B,
            codebooks=codebooks,
            eos_id=eos_id,
            sem_start=sem_start,
            sem_end=sem_end,
            lines=spec.lines,
            active_guidance=active_guidance,
            temperature=spec.temperature,
            top_k=spec.top_k,
            top_p=spec.top_p,
            seed=spec.seed,
            max_frames=max_frames,
            check_every=check_every,
            max_prompt=max_prompt,
            w8a8_tower=spec.w8a8_tower,
            capture_fail_stage=spec.capture_fail_stage,
        )
        bundle_ref[0] = bundle

        prefill_res = run_prefill(
            drama3=drama3,
            run_prompts=run_prompts,
            backbone=backbone,
            layers=layers,
            devices=devices,
            norm=norm,
            tower=tower,
            embed_fn=embed_fn,
            caches=bundle.caches,
            side=bundle.side,
            tower_caches=bundle.tower_caches,
            kv_cache_first=bundle.kv_cache_first,
            lin_cache_first=bundle.lin_cache_first,
            tower_kv_first=bundle.tower_kv_first,
            lin_ctl=bundle.lin_ctl,
            state=bundle.state,
            device=device,
            dtype=dtype,
            capacity=bundle.capacity,
            codebooks=codebooks,
            active_guidance=active_guidance,
            prefix_store=prefix_store,
        )

        dev_sync(device)
        t_prefill_end = time.perf_counter()
        prefill_s = t_prefill_end - t_start

        step0_logits_cpu: Optional[torch.Tensor] = None
        if spec.return_step0_logits:
            l0 = audio_head(bundle.state["hidden"][:, 0])
            if bundle.line_head is not None:
                l0 = torch.cat((l0, F.linear(bundle.state["hidden"][:, 0], bundle.line_head)), dim=-1)
            step0_logits_cpu = l0.detach().float().cpu()

        off_layers, _pre_hits, _pre_misses, pre_h2d = _collect_offload_stats(layers)
        if off_layers > 0:
            _reset_offload_stats(layers)

        def _one_eager_step() -> None:
            _sync_step_in_graph(
                audio_head=audio_head,
                line_head=bundle.line_head,
                backbone=backbone,
                layers=layers,
                norm=norm,
                tower=tower,
                embed_fn=embed_fn,
                caches=bundle.caches,
                tower_caches=bundle.tower_caches,
                kv_cache_first=bundle.kv_cache_first,
                lin_ctl=bundle.lin_ctl,
                tower_kv_first=bundle.tower_kv_first,
                all_freqs=bundle.all_freqs,
                attn_fn=bundle.attn_fn,
                candidates=bundle.candidates,
                eos_id=eos_id,
                sem_start=sem_start,
                sem_end=sem_end,
                state=bundle.state,
                temperature=spec.temperature,
                top_k=spec.top_k,
                top_p=spec.top_p,
                ras_temp=RAS_TEMPERATURE,
                ras_top_k=RAS_TOP_K,
                ras_top_p=RAS_TOP_P,
                seed=spec.seed,
                max_cap_idx=bundle.max_cap_idx,
                guidance=active_guidance,
            )

        cancelled = tok.is_set()
        steps_done = 0
        graph_captured = False
        transport_mode = "eager_offload" if off_layers > 0 else "resident"
        warmup_s = 0.0
        graph_capture_s = 0.0
        llm_active_s = 0.0
        active_steps_start = 0

        emitted_rows = 0
        eos_observed_in_callback = False
        can_stream_rows = (on_rows is not None) and (B == 1) and (active_guidance == 0.0)
        cadence = max(1, int(spec.emit_cadence))

        def _emit_ready_rows(*, force: bool = False) -> None:
            nonlocal emitted_rows, eos_observed_in_callback
            if not can_stream_rows or eos_observed_in_callback:
                return
            ready = steps_done - emitted_rows
            if ready <= 0 or (not force and ready < cadence):
                return
            seq_new = bundle.state["taken"][emitted_rows:steps_done, 0, :].cpu()
            eos_hits = (seq_new[:, 0] == eos_id).nonzero(as_tuple=False)
            if len(eos_hits) > 0:
                seq_new = seq_new[: int(eos_hits[0].item())]
                eos_observed_in_callback = True
            row_off = emitted_rows
            emitted_rows = steps_done
            if len(seq_new) > 0:
                assert on_rows is not None
                on_rows(spec.take_ids[0], row_off, seq_new.contiguous())

        if not cancelled:
            prep = prepare_and_capture(
                bundle,
                audio_head=audio_head,
                backbone=backbone,
                layers=layers,
                norm=norm,
                tower=tower,
                embed_fn=embed_fn,
                eos_id=eos_id,
                sem_start=sem_start,
                sem_end=sem_end,
                temperature=spec.temperature,
                top_k=spec.top_k,
                top_p=spec.top_p,
                seed=spec.seed,
                active_guidance=active_guidance,
                max_frames=max_frames,
                capture_fail_stage=spec.capture_fail_stage,
            )
            steps_done = prep.steps_done
            graph_captured = prep.graph_captured
            transport_mode = prep.transport_mode
            warmup_s = prep.warmup_s
            graph_capture_s = prep.graph_capture_s
            llm_active_s += prep.active_s
            active_steps_start = prep.active_steps_start

            # Signal runner readiness EXACTLY ONCE strictly AFTER capture/warm checkout!
            if on_runner_ready is not None:
                on_runner_ready()

            _emit_ready_rows(force=False)
            is_done = bool(bundle.state["done_mask"].all().item())
            while steps_done < max_frames and not is_done:
                if tok.is_set():
                    cancelled = True
                    break
                burst = min(check_every, max_frames - steps_done)
                t_b0 = time.perf_counter()
                if bundle.split_stepper is not None and bundle.split_stepper.captured:
                    for _ in range(burst):
                        bundle.split_stepper.replay_step()
                elif bundle.super_graph is not None:
                    for _ in range(burst):
                        bundle.super_graph.replay()
                else:
                    for _ in range(burst):
                        _one_eager_step()
                steps_done += burst
                is_done = bool(bundle.state["done_mask"].all().item())
                dev_sync(device)
                llm_active_s += time.perf_counter() - t_b0
                if is_done:
                    break
                _emit_ready_rows(force=False)

        dev_sync(device)
        if not cancelled:
            _emit_ready_rows(force=True)

        taken_cpu = bundle.state["taken"][:steps_done].cpu()
        out_indices = range(0, B, 2) if active_guidance > 0.0 else range(B)
        row_outcomes: List[RowOutcome] = []
        active_sem_total = 0
        for idx_pos, b in enumerate(out_indices):
            seq = taken_cpu[:, b, :]
            eos_hits = (seq[:, 0] == eos_id).nonzero(as_tuple=False)
            if len(eos_hits) > 0:
                end_idx = int(eos_hits[0].item())
                term: RowTermination = "eos"
            elif cancelled:
                end_idx = steps_done
                term = "cancelled"
            else:
                end_idx = steps_done
                term = "frame_limit"
            trimmed = seq[:end_idx].contiguous()
            if len(trimmed) > 0:
                sem_cnt = int(((trimmed[:, 0] >= sem_start) & (trimmed[:, 0] <= sem_end)).sum().item())
                if end_idx > active_steps_start:
                    act_slice = trimmed[active_steps_start:]
                    active_sem_total += int(((act_slice[:, 0] >= sem_start) & (act_slice[:, 0] <= sem_end)).sum().item())
            else:
                sem_cnt = 0
            row_outcomes.append(
                RowOutcome(
                    take_id=spec.take_ids[idx_pos],
                    termination=term,
                    frames=trimmed,
                    semantic_frames=sem_cnt,
                    structural_rows=max(0, len(trimmed) - sem_cnt),
                )
            )

        publish_if_eligible(drama3, bundle, graph_captured=graph_captured, cancelled=cancelled)

    _, dec_hits, dec_misses, dec_h2d = _collect_offload_stats(layers)
    dec_tot = dec_hits + dec_misses
    return GroupResult(
        rows=row_outcomes,
        group_seed=spec.seed,
        take_ids=spec.take_ids,
        physical_batch=B,
        capacity=bundle.capacity,
        lines=spec.lines,
        graph_captured=graph_captured,
        graph_reused=bundle.graph_reused,
        transport_mode=transport_mode,
        prefix_cache_hit=prefill_res.prefix_cache_hit,
        prefix_cache_len=prefill_res.prefix_cache_len,
        prefill_s=prefill_s,
        warmup_s=warmup_s,
        graph_capture_s=graph_capture_s,
        llm_active_s=llm_active_s,
        active_semantic_frames=active_sem_total,
        steps=steps_done,
        cancelled=cancelled,
        offload_stats={
            "offloaded_moe_layers": off_layers,
            "decode_cache_hit_pct": round(100.0 * dec_hits / dec_tot, 1) if dec_tot > 0 else 100.0,
            "decode_h2d_gib": round(dec_h2d / (1024 ** 3), 3) if off_layers > 0 else 0.0,
            "prefill_h2d_gib": round(pre_h2d / (1024 ** 3), 3) if off_layers > 0 else 0.0,
        },
        step0_logits=step0_logits_cpu,
    )
