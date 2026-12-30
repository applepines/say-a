"""Persistent CUDA Graph / Split-Offload-Graph runner checkout, reset, capture, and transactional cleanup."""
from __future__ import annotations

import contextlib
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..drama3_fast_decode import (
    _OffloadSplitGraphStepper,
    _RollbackError,
    _invalidate_routed_offload_slots,
    _is_cpu_embedding,
    _sync_step_in_graph,
    quantize_drama3_tower_w8a8,
)
from ..drama3_standalone import (
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW,
    StandaloneLinearKV as LinearKV,
)

log = logging.getLogger("say_a.backends.drama3.runner")


@dataclass(frozen=True)
class PrepareOutcome:
    """Separated warmup, capture, and steady replay metrics from `prepare_and_capture()` (P2-04)."""

    steps_done: int
    graph_captured: bool
    transport_mode: str
    warmup_s: float
    graph_capture_s: float
    active_s: float
    active_steps_start: int   # step index where `llm_active_s` measurement begins


@dataclass
class RunnerBundle:
    key: Tuple[Any, ...]
    device: Any
    dtype: Any
    capacity: int
    max_cap_idx: int
    persist_enabled: bool
    use_split_offload_graph: bool
    use_full_graph: bool
    off_indices: List[int]
    graph_reused: bool
    held_runner: Optional[Dict[str, Any]]
    caches: Any
    side: Any
    tower_caches: Any
    kv_cache_first: Any
    lin_cache_first: Any
    tower_kv_first: Any
    lin_ctl: torch.Tensor
    state: Dict[str, torch.Tensor]
    candidates: torch.Tensor
    line_head: Optional[torch.Tensor]
    all_freqs: Any
    attn_fn: Any
    split_stepper: Optional[_OffloadSplitGraphStepper]
    super_graph: Optional[Any]
    cap_stream: Optional[Any]
    persist_published: bool = False


def dev_sync(device: Any) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize(device)


def select_capacity(needed_cap: int, persist_enabled: bool) -> int:
    if not persist_enabled:
        return needed_cap
    if needed_cap <= 1024:
        return 1024
    if needed_cap <= 2048:
        return 2048
    if needed_cap <= 4096:
        return 4096
    return needed_cap


def build_runner_key(
    *,
    drama3: Any,
    layers: Sequence[Any],
    tower: Any,
    device: Any,
    dtype: Any,
    B: int,
    lines: bool,
    active_guidance: float,
    temperature: float,
    top_k: int,
    top_p: float,
    capacity: int,
    has_cpu_emb: bool,
    off_indices: Sequence[int],
    use_split_offload_graph: bool,
    use_full_graph: bool,
) -> Tuple[Any, ...]:
    expected_transport = "resident"
    if use_split_offload_graph and off_indices:
        first_rt_up = getattr(layers[off_indices[0]].mlp, "_offload_rt", None)
        expected_transport = (
            getattr(first_rt_up, "transport_mode", "direct_coalesced")
            if first_rt_up is not None
            else "direct_coalesced"
        )
    kernel_modes_up = tuple(getattr(getattr(l, "mlp", None), "kernel_mode", "") for l in layers)
    return (
        getattr(drama3, "_model_gen", id(drama3)),
        "split" if use_split_offload_graph else ("full" if use_full_graph else "eager"),
        int(B),
        bool(lines),
        float(active_guidance),
        float(temperature),
        int(top_k),
        float(top_p),
        float(RAS_TEMPERATURE),
        int(RAS_TOP_K),
        float(RAS_TOP_P),
        int(capacity),
        str(device),
        str(dtype),
        bool(getattr(tower, "_say_a_w8a8_quantized", False)),
        bool(has_cpu_emb),
        tuple(off_indices),
        expected_transport,
        kernel_modes_up,
    )


def checkout_or_allocate_runner(
    *,
    drama3: Any,
    backbone: Any,
    layers: Sequence[Any],
    tower: Any,
    device: Any,
    dtype: Any,
    B: int,
    codebooks: int,
    eos_id: int,
    sem_start: int,
    sem_end: int,
    lines: bool,
    active_guidance: float,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
    max_frames: int,
    check_every: int,
    max_prompt: int,
    w8a8_tower: bool,
    capture_fail_stage: Optional[str] = None,
) -> RunnerBundle:
    """Check out a compatible persistent runner (with complete in-place reset) or allocate fresh state."""
    if w8a8_tower:
        quantize_drama3_tower_w8a8(drama3)

    off_indices = [i for i, l in enumerate(layers) if getattr(getattr(l, "mlp", None), "is_offloaded", False)]
    has_cpu_emb = _is_cpu_embedding(backbone.embed_tokens)
    use_full_graph = device.type == "cuda" and torch.cuda.is_available() and (len(off_indices) == 0) and (not has_cpu_emb)
    use_split_offload_graph = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and len(off_indices) > 0
        and B == 1
        and active_guidance == 0.0
        and all(hasattr(getattr(layers[li], "mlp", None), "offload_decode_pre") for li in off_indices)
    )
    persist_enabled = (
        os.environ.get("SAY_A_PERSIST_GRAPH", "1").strip() != "0"
        and capture_fail_stage is None
        and (use_split_offload_graph or use_full_graph)
        and hasattr(drama3, "_persistent_runner")
    )

    needed_cap = max_prompt + max_frames + check_every + 8
    capacity = select_capacity(needed_cap, persist_enabled)
    assert needed_cap <= capacity
    max_cap_idx = capacity - 2

    key = build_runner_key(
        drama3=drama3,
        layers=layers,
        tower=tower,
        device=device,
        dtype=dtype,
        B=B,
        lines=lines,
        active_guidance=active_guidance,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        capacity=capacity,
        has_cpu_emb=has_cpu_emb,
        off_indices=off_indices,
        use_split_offload_graph=use_split_offload_graph,
        use_full_graph=use_full_graph,
    )

    existing = getattr(drama3, "_persistent_runner", None) if hasattr(drama3, "_persistent_runner") else None
    if persist_enabled and existing is not None and not existing.get("in_use", False) and existing.get("key") == key:
        sp_cand = existing.get("split_stepper")
        sg_cand = existing.get("super_graph")
        sp_ok = (sp_cand is None) or (sp_cand.captured and sp_cand.packet_pointer_valid())
        if sp_ok and (sp_cand is not None or sg_cand is not None):
            existing["in_use"] = True
            try:
                caches = existing["caches"]
                tower_caches = existing["tower_caches"]
                kv_cache_first = existing["kv_cache_first"]
                lin_cache_first = existing["lin_cache_first"]
                tower_kv_first = existing["tower_kv_first"]
                lin_ctl = existing["lin_ctl"]
                state = existing["state"]

                # Complete in-place reset preserving ALL captured graph virtual addresses
                for c in caches:
                    if isinstance(c, LinearKV):
                        c.conv_state.zero_()
                        c.ssm_state.zero_()
                        c.index = 0
                        c.uncommitted = 0
                        c.ctl_tracker["parity"] = 0
                    else:
                        c.k.zero_()
                        c.v.zero_()
                        c.index = 0
                        c.tracker["step"] = -1
                kv_cache_first.position.zero_()
                kv_cache_first.seqlen.zero_()
                for tc in tower_caches:
                    tc.k.zero_()
                    tc.v.zero_()
                    tc.index = 0
                    tc.tracker["step"] = -1
                tower_kv_first.position.zero_()
                tower_kv_first.seqlen.zero_()
                lin_ctl.zero_()
                lin_ctl[2:].copy_(lin_cache_first.ctl_tracker["single"].to(device))
                lin_ctl[0] = 1
                lin_ctl[1] = 0

                state["step_gpu"].zero_()
                state["one_i32"].fill_(1)
                state["seed_gpu"].fill_(int(seed) & 0x7FFFFFFF)
                state["hidden"].zero_()
                state["frame"].zero_()
                state["history"].fill_(-1)
                state["hist_tmp"].zero_()
                state["taken"].zero_()
                state["done_mask"].zero_()
                if sp_cand is not None:
                    sp_cand.x_buf.zero_()
                    sp_cand.text_emb_buf.zero_()
            except BaseException:
                existing["in_use"] = False
                if hasattr(drama3, "clear_persistent_runner"):
                    try:
                        drama3.clear_persistent_runner()
                    except Exception:
                        pass
                if off_indices:
                    _invalidate_routed_offload_slots(layers, off_indices)
                raise

            return RunnerBundle(
                key=key,
                device=device,
                dtype=dtype,
                capacity=capacity,
                max_cap_idx=max_cap_idx,
                persist_enabled=persist_enabled,
                use_split_offload_graph=use_split_offload_graph,
                use_full_graph=use_full_graph,
                off_indices=off_indices,
                graph_reused=True,
                held_runner=existing,
                caches=caches,
                side=existing["side"],
                tower_caches=tower_caches,
                kv_cache_first=kv_cache_first,
                lin_cache_first=lin_cache_first,
                tower_kv_first=tower_kv_first,
                lin_ctl=lin_ctl,
                state=state,
                candidates=existing["candidates"],
                line_head=existing["line_head"],
                all_freqs=existing["all_freqs"],
                attn_fn=existing["attn_fn"],
                split_stepper=sp_cand,
                super_graph=sg_cand,
                cap_stream=existing.get("cap_stream"),
            )

    # Evict incompatible idle runner BEFORE allocating replacement caches/packets, and release cached blocks
    if existing is not None and not existing.get("in_use", False) and hasattr(drama3, "clear_persistent_runner"):
        drama3.clear_persistent_runner()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    candidates = torch.cat(
        (
            torch.tensor([eos_id], device=device, dtype=torch.long),
            torch.arange(sem_start, sem_end + 1, device=device, dtype=torch.long),
        )
    )
    line_head = None
    if lines:
        line_ids, raw_line_head = drama3.line_head
        candidates = torch.cat((candidates, line_ids.to(device)))
        line_head = raw_line_head.to(device=device, dtype=dtype)

    caches, side = backbone.init_batch_caches(B, capacity, layers, device, dtype)
    tower_caches = tower.init_batch_caches(B, capacity, device, dtype)
    kv_cache_first = next(c for c in caches if not isinstance(c, LinearKV))
    lin_cache_first = next(c for c in caches if isinstance(c, LinearKV))
    tower_kv_first = tower_caches[0]

    lin_ctl = lin_cache_first.ctl
    lin_ctl.zero_()
    lin_ctl[2:].copy_(lin_cache_first.ctl_tracker["single"].to(device))
    lin_ctl[0] = 1
    lin_ctl[1] = 0

    taken_rows = capacity if persist_enabled else (max_frames + check_every + 2)
    state = {
        "step_gpu": torch.zeros((1,), dtype=torch.int32, device=device),
        "one_i32": torch.ones((1,), dtype=torch.int32, device=device),
        "seed_gpu": torch.tensor([int(seed) & 0x7FFFFFFF], dtype=torch.int32, device=device),
        "hidden": torch.zeros((B, 1, backbone.config.hidden_size), dtype=dtype, device=device),
        "frame": torch.zeros((B, codebooks), dtype=torch.long, device=device),
        "history": torch.full((B, RAS_WINDOW), -1, dtype=torch.long, device=device),
        "hist_tmp": torch.empty((B, RAS_WINDOW - 1), dtype=torch.long, device=device),
        "taken": torch.zeros((taken_rows, B, codebooks), dtype=torch.long, device=device),
        "done_mask": torch.zeros((B,), dtype=torch.bool, device=device),
    }

    pos_all = torch.arange(capacity, device=device, dtype=torch.long)[None]
    all_freqs = tuple(t.to(dtype) for t in backbone.compute_freqs_cis(pos_all, device))

    return RunnerBundle(
        key=key,
        device=device,
        dtype=dtype,
        capacity=capacity,
        max_cap_idx=max_cap_idx,
        persist_enabled=persist_enabled,
        use_split_offload_graph=use_split_offload_graph,
        use_full_graph=use_full_graph,
        off_indices=off_indices,
        graph_reused=False,
        held_runner=None,
        caches=caches,
        side=side,
        tower_caches=tower_caches,
        kv_cache_first=kv_cache_first,
        lin_cache_first=lin_cache_first,
        tower_kv_first=tower_kv_first,
        lin_ctl=lin_ctl,
        state=state,
        candidates=candidates,
        line_head=line_head,
        all_freqs=all_freqs,
        attn_fn=None,
        split_stepper=None,
        super_graph=None,
        cap_stream=None,
    )


def prepare_and_capture(
    bundle: RunnerBundle,
    *,
    audio_head: Any,
    backbone: Any,
    layers: Sequence[Any],
    norm: Any,
    tower: Any,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    eos_id: int,
    sem_start: int,
    sem_end: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
    active_guidance: float,
    max_frames: int,
    capture_fail_stage: Optional[str] = None,
) -> PrepareOutcome:
    """Run cold warmup + capture (or warm step-0 replay) with cleanly separated timing (P2-04)."""
    def _one_step() -> None:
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
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            ras_temp=RAS_TEMPERATURE,
            ras_top_k=RAS_TOP_K,
            ras_top_p=RAS_TOP_P,
            seed=seed,
            max_cap_idx=bundle.max_cap_idx,
            guidance=active_guidance,
        )

    if bundle.graph_reused:
        t0 = time.perf_counter()
        if bundle.split_stepper is not None:
            bundle.split_stepper.replay_step()
            transport = bundle.split_stepper.transport_mode
        elif bundle.super_graph is not None:
            bundle.super_graph.replay()
            transport = "eager_offload" if bundle.off_indices else "resident"
        else:
            raise RuntimeError("Reused persistent runner has neither split_stepper nor super_graph")
        dev_sync(bundle.device)
        return PrepareOutcome(
            steps_done=1,
            graph_captured=True,
            transport_mode=transport,
            warmup_s=0.0,
            graph_capture_s=0.0,
            active_s=time.perf_counter() - t0,
            active_steps_start=0,
        )

    # Pure eager path (no graph mode requested): zero capture time, step 0 belongs to active execution!
    if not bundle.use_split_offload_graph and not bundle.use_full_graph:
        t0 = time.perf_counter()
        _one_step()
        dev_sync(bundle.device)
        transport = "eager_offload" if bundle.off_indices else "resident"
        return PrepareOutcome(
            steps_done=1,
            graph_captured=False,
            transport_mode=transport,
            warmup_s=0.0,
            graph_capture_s=0.0,
            active_s=time.perf_counter() - t0,
            active_steps_start=0,
        )

    # Cold graph path: separate warmup execution time from CUDA Graph capture time
    t_warm0 = time.perf_counter()
    if bundle.use_split_offload_graph:
        bundle.split_stepper = _OffloadSplitGraphStepper(
            device=bundle.device,
            dtype=bundle.dtype,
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
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            ras_temp=RAS_TEMPERATURE,
            ras_top_k=RAS_TOP_K,
            ras_top_p=RAS_TOP_P,
            seed=seed,
            max_cap_idx=bundle.max_cap_idx,
        )
        bundle.split_stepper.run_eager_warmup_step()
    else:
        bundle.cap_stream = torch.cuda.Stream(device=bundle.device)
        bundle.cap_stream.wait_stream(torch.cuda.current_stream(bundle.device))
        with torch.cuda.stream(bundle.cap_stream):
            _one_step()
        torch.cuda.current_stream(bundle.device).wait_stream(bundle.cap_stream)
    dev_sync(bundle.device)
    warmup_s = time.perf_counter() - t_warm0

    steps_done = 1
    graph_captured = False
    graph_capture_s = 0.0
    transport = (
        bundle.split_stepper.transport_mode
        if bundle.split_stepper is not None
        else ("eager_offload" if bundle.off_indices else "resident")
    )

    if max_frames > 1 and not bool(bundle.state["done_mask"].all().item()):
        t_cap0 = time.perf_counter()
        if bundle.split_stepper is not None:
            try:
                bundle.split_stepper.capture_and_run_step(_fail_stage_for_test=capture_fail_stage)
                dev_sync(bundle.device)
                graph_capture_s = time.perf_counter() - t_cap0
                steps_done += 1
                graph_captured = True
            except _RollbackError:
                raise
            except Exception as exc:
                log.warning("Say-A Split-Offload-Graph capture failed (rolled back, falling back to eager): %s", exc)
                bundle.split_stepper.cleanup(release_packet=True)
                bundle.split_stepper = None
                transport = "eager_offload"
                graph_capture_s = time.perf_counter() - t_cap0
        elif bundle.use_full_graph:
            try:
                sg = torch.cuda.CUDAGraph()
                assert bundle.cap_stream is not None
                bundle.cap_stream.wait_stream(torch.cuda.current_stream(bundle.device))
                with torch.cuda.graph(sg, stream=bundle.cap_stream):
                    _one_step()
                torch.cuda.current_stream(bundle.device).wait_stream(bundle.cap_stream)
                dev_sync(bundle.device)
                graph_capture_s = time.perf_counter() - t_cap0
                bundle.super_graph = sg
                graph_captured = True
            except Exception as exc:
                log.warning("Say-A Super-Graph capture failed (falling back to eager): %s", exc)
                bundle.super_graph = None
                graph_capture_s = time.perf_counter() - t_cap0

    return PrepareOutcome(
        steps_done=steps_done,
        graph_captured=graph_captured,
        transport_mode=transport,
        warmup_s=warmup_s,
        graph_capture_s=graph_capture_s,
        active_s=0.0,
        active_steps_start=steps_done,
    )


def publish_if_eligible(drama3: Any, bundle: RunnerBundle, *, graph_captured: bool, cancelled: bool) -> None:
    if (
        (not bundle.graph_reused)
        and (not cancelled)
        and bundle.persist_enabled
        and graph_captured
        and (bundle.split_stepper is not None or bundle.super_graph is not None)
    ):
        drama3._persistent_runner = {
            "key": bundle.key,
            "device": bundle.device,
            "in_use": False,
            "caches": bundle.caches,
            "side": bundle.side,
            "tower_caches": bundle.tower_caches,
            "kv_cache_first": bundle.kv_cache_first,
            "lin_cache_first": bundle.lin_cache_first,
            "tower_kv_first": bundle.tower_kv_first,
            "lin_ctl": bundle.lin_ctl,
            "state": bundle.state,
            "candidates": bundle.candidates,
            "line_head": bundle.line_head,
            "all_freqs": bundle.all_freqs,
            "attn_fn": bundle.attn_fn,
            "split_stepper": bundle.split_stepper,
            "super_graph": bundle.super_graph,
            "cap_stream": bundle.cap_stream,
        }
        bundle.persist_published = True


@contextlib.contextmanager
def runner_guard(drama3: Any, layers: Sequence[Any], device: Any, bundle_ref: List[Optional[RunnerBundle]]):
    """Transactional runner guard: sync & release on normal exit; fail-closed eviction on error."""
    try:
        yield
    except BaseException:
        b = bundle_ref[0]
        if b is not None and b.held_runner is not None:
            try:
                dev_sync(device)
            except Exception:
                pass
            finally:
                b.held_runner["in_use"] = False
                b.held_runner = None
        if hasattr(drama3, "clear_persistent_runner"):
            try:
                drama3.clear_persistent_runner()
            except Exception:
                pass
        if b is not None and b.off_indices:
            _invalidate_routed_offload_slots(layers, b.off_indices)
        raise
    finally:
        b = bundle_ref[0]
        if b is not None:
            if b.held_runner is not None:
                try:
                    dev_sync(device)
                finally:
                    b.held_runner["in_use"] = False
                    b.held_runner = None
            elif not b.persist_published:
                if b.split_stepper is not None:
                    b.split_stepper.cleanup(release_packet=True)
                    b.split_stepper = None
                b.super_graph = None
