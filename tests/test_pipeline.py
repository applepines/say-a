"""Phase 4 single-pipeline parity tests: partition invariance, speaker alignment, CFG & OOM downgrade."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

from say_a.backends.base import CancelToken, Outcome, PCM, SynthesisRequest
from say_a.backends.drama3.budget import GIB, MemorySnapshot, ModelLayout, choose_placement
from say_a.backends.drama3.dac import CanonicalDacCursor, DAC_FRAME_SAMPLES, DacWindow
from say_a.backends.drama3.decode import GroupResult, GroupSpec, RowOutcome
from say_a.backends.drama3.pipeline import ready_groups, run_pipeline
from say_a.backends.drama3.prefix import PrefixCacheStore
from say_a.backends.drama3.prompt import PromptPair
from say_a.backends.drama3.refs import ReferenceEncoderCache
from say_a.backends.drama3.resources import ResourceManager
from say_a.backends.drama3.script import plan_script
from say_a.backends.fitq_drama3 import FitqDrama3Backend


@dataclass
class _FakeTowerCfg:
    num_codebooks: int = 10


@dataclass
class _FakeCfg:
    tower: _FakeTowerCfg = field(default_factory=_FakeTowerCfg)
    semantic_start_token_id: int = 1000
    semantic_end_token_id: int = 5095


class _FakeTokenizer:
    def token_to_id(self, tok: str) -> int:
        return 252196 if tok == "<|audio_separator|>" else 198


class _FakeDrama:
    def __init__(self) -> None:
        self.config = _FakeCfg()
        self.tokenizer = _FakeTokenizer()


def _make_semantic_rows(start_code: int, n_frames: int, *, insert_sep_at: Optional[List[int]] = None):
    """Build deterministic `[N, 11]` int64 rows encoding unique semantic codes."""
    rows = []
    sep_set = set(insert_sep_at or [])
    for i in range(n_frames):
        if i in sep_set:
            r = np.zeros((11,), dtype=np.int64)
            r[0] = 252196
            rows.append(r)
        r = np.zeros((11,), dtype=np.int64)
        c0 = (start_code + i) % 4096
        r[0] = 1000 + c0
        r[1] = c0
        for cb in range(1, 10):
            r[1 + cb] = (c0 + cb * 7) % 4096
        rows.append(r)
    return np.stack(rows, axis=0) if rows else np.zeros((0, 11), dtype=np.int64)


def _deterministic_causal_decode(win: DacWindow, _dev: Any, _fp16: bool) -> np.ndarray:
    """Deterministic causal mock DAC sensitive to BOTH context frames and new frames!"""
    # Each output frame i depends on codes[:, i] AND previous frame codes[:, i-1] (proves causal context parity!)
    codes = win.codes  # [10, T]
    T = codes.shape[1]
    out = np.empty((T * DAC_FRAME_SAMPLES,), dtype=np.float32)
    for t in range(T):
        prev_val = float(codes[0, t - 1]) if t > 0 else 0.0
        cur_val = float(codes[0, t])
        amp = np.float32(((cur_val * 0.0002 + prev_val * 0.00005) % 0.7) + 0.05)
        out[t * DAC_FRAME_SAMPLES : (t + 1) * DAC_FRAME_SAMPLES] = amp
    return out


def test_canonical_dac_cursor_partition_invariance() -> None:
    rng = random.Random(2026)
    full_codes = np.arange(10 * 173, dtype=np.int64).reshape(10, 173) % 4096

    def _run_with_splits(step_sizes: List[int]):
        cur = CanonicalDacCursor(window_frames=48, context_frames=48, num_codebooks=10)
        wins: List[DacWindow] = []
        pos = 0
        idx = 0
        while pos < 173:
            sz = step_sizes[idx % len(step_sizes)]
            idx += 1
            sub = full_codes[:, pos : pos + sz]
            pos += sz
            wins.extend(cur.push(sub, end=False))
        wins.extend(cur.push(np.zeros((10, 0), dtype=np.int64), end=True))
        return wins

    ref_wins = _run_with_splits([173])  # monolithic offline push
    assert [w.new_frames for w in ref_wins] == [48, 48, 48, 29]
    assert [w.context_frames for w in ref_wins] == [0, 48, 48, 48]
    assert [w.semantic_offset for w in ref_wins] == [0, 48, 96, 144]

    for splits in ([1], [4], [44], [48], [49], [50], [50, 44], [rng.randint(1, 60) for _ in range(40)]):
        got = _run_with_splits(splits)
        assert len(got) == len(ref_wins), f"Window count drifted for splits={splits[:5]}"
        for a, b in zip(ref_wins, got):
            assert a.semantic_offset == b.semantic_offset
            assert a.context_frames == b.context_frames
            assert a.new_frames == b.new_frames
            assert np.array_equal(a.codes, b.codes)
    print("[OK] Phase 4 CanonicalDacCursor 100% invariant across 1/4/44/48/49/50/random partitions")


def test_offline_vs_streaming_bit_identical_pcm_across_callbacks() -> None:
    try:
        import torch
    except ImportError:
        print("[SKIP] torch unavailable for pipeline test")
        return

    layout = ModelLayout(40, 256, 8, "t3p5", True, False, non_moe_linear_bytes=int(1.10 * GIB), shared_fused=True)
    p8 = choose_placement(layout, MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB)), vram_budget_bytes=8 * GIB)
    script_rows = {
        0: _make_semantic_rows(10, 65),
        1: _make_semantic_rows(200, 52),
    }

    def _run_case(req_stream: bool, callback_splits: List[int]) -> tuple[bytes, Outcome]:
        rm = ResourceManager(torch.device("cpu"), p8)
        drama = _FakeDrama()
        pcm_chunks: List[PCM] = []

        def _fake_render(take, plan, refs, history, guidance, tok, cfg, **kw):
            return PromptPair(positive=np.zeros((10, 11), dtype=np.int64), contrast=None, sys_prefix_len=0, contrast_sys_prefix_len=0, local_map={0: 0})

        def _fake_run_group(d, prompts, spec: GroupSpec, *, on_rows=None, **kw) -> GroupResult:
            out_rows: List[RowOutcome] = []
            for tid in spec.take_ids:
                full = script_rows[tid]
                if on_rows is not None:
                    pos = 0
                    s_i = 0
                    while pos < len(full):
                        sz = callback_splits[s_i % len(callback_splits)]
                        s_i += 1
                        on_rows(tid, pos, full[pos : pos + sz])
                        pos += sz
                out_rows.append(
                    RowOutcome(take_id=tid, termination="eos", frames=full, semantic_frames=len(full), structural_rows=0)
                )
            return GroupResult(
                rows=out_rows, group_seed=spec.seed, take_ids=spec.take_ids, physical_batch=len(spec.take_ids),
                capacity=1024, lines=spec.lines, graph_captured=True, graph_reused=True, transport_mode="resident",
                prefix_cache_hit=False, prefix_cache_len=0, prefill_s=0.01, graph_capture_s=0.0, llm_active_s=0.1,
                steps=max(len(r.frames) for r in out_rows), cancelled=False,
            )

        req = SynthesisRequest(
            script="<|speaker:0|> 첫 번째 대사\n<|speaker:1|> 두 번째 대사",
            stream=req_stream,
            speaker_mode="one take per line",
            seed=42,
        )
        outcome = run_pipeline(
            req,
            drama3=drama,
            codec=None,
            decode_codec=None,
            resources=rm,
            ref_encoder=ReferenceEncoderCache(),
            prefix_store=None,
            cancel=CancelToken(),
            emit_pcm=pcm_chunks.append,
            run_group_fn=_fake_run_group,
            decode_fn=_deterministic_causal_decode,
            render_fn=_fake_render,
            refs_override=[],
        )
        # Verify strictly contiguous sample offsets
        off = 0
        for i, ch in enumerate(pcm_chunks):
            assert ch.seq == i and ch.offset == off
            off += len(ch.audio)
        merged = np.concatenate([c.audio for c in pcm_chunks], axis=0)
        return hashlib.sha256(merged.tobytes()).digest(), outcome

    h_off, out_off = _run_case(req_stream=False, callback_splits=[999])
    h_50_44, out_50 = _run_case(req_stream=True, callback_splits=[50, 44])
    h_49_44, out_49 = _run_case(req_stream=True, callback_splits=[49, 44])
    h_4, out_4 = _run_case(req_stream=True, callback_splits=[4])
    h_1, out_1 = _run_case(req_stream=True, callback_splits=[1])

    assert h_off == h_50_44 == h_49_44 == h_4 == h_1
    assert out_off.status == "succeeded" and out_50.status == "succeeded"
    assert out_off.metrics["emitted_samples"] == (65 + 52) * DAC_FRAME_SAMPLES
    assert out_50.metrics["emitted_samples"] == out_off.metrics["emitted_samples"]
    print("[OK] Phase 4 bit-identical PCM hash verified across offline & cold(50)/warm(49)/burst(4)/step(1) streaming")


def test_speaker_reordering_alignment_error_and_gpu_oom_cpu_sticky_retry() -> None:
    try:
        import torch
    except ImportError:
        return

    layout = ModelLayout(40, 256, 8, "t3p5", True, False, non_moe_linear_bytes=int(1.10 * GIB), shared_fused=True)
    p8 = choose_placement(layout, MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB)), vram_budget_bytes=8 * GIB)
    drama = _FakeDrama()

    def _fake_render(take, plan, refs, history, guidance, tok, cfg, **kw):
        return PromptPair(positive=np.zeros((8, 11), dtype=np.int64), contrast=None, sys_prefix_len=0, contrast_sys_prefix_len=0, local_map={0: 0})

    # 1. `one take per speaker` strict AlignmentError on missing separator
    req_spk = SynthesisRequest(
        script="<|speaker:0|>A1\n<|speaker:1|>B1\n<|speaker:0|>A2",
        speaker_mode="one take per speaker",
    )

    def _bad_sep_group(d, prompts, spec: GroupSpec, **kw) -> GroupResult:
        # Take 0 expects 2 spans (1 separator), emit 0 separators -> MUST fail with alignment_error!
        rows = _make_semantic_rows(10, 20, insert_sep_at=[])
        return GroupResult(
            rows=[RowOutcome(spec.take_ids[0], "eos", rows, 20, 0)],
            group_seed=spec.seed, take_ids=spec.take_ids, physical_batch=1, capacity=1024, lines=spec.lines,
            graph_captured=True, graph_reused=True, transport_mode="resident", prefix_cache_hit=False,
            prefix_cache_len=0, prefill_s=0.0, graph_capture_s=0.0, llm_active_s=0.05, steps=20, cancelled=False,
        )

    out_bad = run_pipeline(
        req_spk,
        drama3=drama,
        codec=None,
        decode_codec=None,
        resources=ResourceManager(torch.device("cpu"), p8),
        ref_encoder=ReferenceEncoderCache(),
        prefix_store=None,
        cancel=CancelToken(),
        emit_pcm=lambda _p: None,
        run_group_fn=_bad_sep_group,
        decode_fn=_deterministic_causal_decode,
        render_fn=_fake_render,
        refs_override=[],
    )
    assert out_bad.status == "failed" and "alignment_error" in out_bad.reason

    # 2. GPU -> CPU sticky OOM downgrade after committed Window 0:
    #    Window 0 succeeds on CUDA, Window 1 hits CUDA OOM -> retried ONCE on CPU, Window 2 runs on CPU -> ZERO lost/dup samples!
    class _FakeDecMod:
        def set_compute_dtype(self, _dt):
            pass

        def to_device_preserving_dtype(self, _d, force_fp32=False):
            pass

    rm_gpu = ResourceManager(
        torch.device("cuda:0"),
        p8,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(1.80 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    rm_gpu.attach_decode_codec(_FakeDecMod(), use_decode_only=True)

    oom_triggered = {"count": 0}
    decode_trace: List[tuple[int, str]] = []

    def _oom_on_win1(win: DacWindow, dev: Any, fp16: bool) -> np.ndarray:
        decode_trace.append((win.seq, getattr(dev, "type", str(dev))))
        if win.seq == 1 and getattr(dev, "type", "") == "cuda" and oom_triggered["count"] == 0:
            oom_triggered["count"] += 1
            raise RuntimeError("CUDA out of memory")
        return _deterministic_causal_decode(win, dev, fp16)

    full_120 = _make_semantic_rows(50, 120)

    def _run_120(d, prompts, spec: GroupSpec, *, on_rows=None, **kw) -> GroupResult:
        if on_rows is not None:
            for pos in range(0, 120, 48):
                on_rows(0, pos, full_120[pos : pos + 48])
        return GroupResult(
            rows=[RowOutcome(0, "eos", full_120, 120, 0)],
            group_seed=spec.seed, take_ids=(0,), physical_batch=1, capacity=1024, lines=False,
            graph_captured=True, graph_reused=True, transport_mode="resident", prefix_cache_hit=False,
            prefix_cache_len=0, prefill_s=0.0, graph_capture_s=0.0, llm_active_s=0.1, steps=120, cancelled=False,
        )

    emitted: List[PCM] = []
    out_oom = run_pipeline(
        SynthesisRequest(script="OOM downgrade test", seed=7),
        drama3=drama,
        codec=None,
        decode_codec=_FakeDecMod(),
        resources=rm_gpu,
        ref_encoder=ReferenceEncoderCache(),
        prefix_store=None,
        cancel=CancelToken(),
        emit_pcm=emitted.append,
        run_group_fn=_run_120,
        decode_fn=_oom_on_win1,
        render_fn=_fake_render,
        refs_override=[],
    )
    assert out_oom.status == "succeeded"
    assert out_oom.metrics["emitted_samples"] == 120 * DAC_FRAME_SAMPLES
    assert out_oom.metrics["dac_device"] == "cpu" and out_oom.metrics["compute_dtype"] == "fp32"
    assert len(out_oom.metrics["dac_downgrades"]) == 1
    n_win = (120 + p8.dac_window - 1) // p8.dac_window
    expected_trace = [(0, "cuda"), (1, "cuda")] + [(i, "cpu") for i in range(1, n_win)]
    assert decode_trace == expected_trace, f"Unexpected OOM decode trace: {decode_trace} != {expected_trace}"
    # Verify bit-identical PCM against clean CPU run!
    emitted_clean: List[PCM] = []
    run_pipeline(
        SynthesisRequest(script="OOM downgrade test", seed=7),
        drama3=drama,
        codec=None,
        decode_codec=None,
        resources=ResourceManager(torch.device("cpu"), p8),
        ref_encoder=ReferenceEncoderCache(),
        prefix_store=None,
        cancel=CancelToken(),
        emit_pcm=emitted_clean.append,
        run_group_fn=_run_120,
        decode_fn=_deterministic_causal_decode,
        render_fn=_fake_render,
        refs_override=[],
    )
    assert np.array_equal(
        np.concatenate([p.audio for p in emitted]),
        np.concatenate([p.audio for p in emitted_clean]),
    )

    # 3. `ready_groups` never mixes `lines=True/False` or mismatched `max_frames`
    p_mix = plan_script(
        SynthesisRequest(
            script="<|speaker:0|>A1\n<|speaker:0|>A2\n<|speaker:1|>B1",
            speaker_mode="one take per line",
            max_new_tokens=200,
        ),
        voiced=frozenset({0, 1}),
    )
    gs = list(ready_groups(p_mix, frozenset({0, 1}), batch_limit=4, guidance=0.0))
    assert gs == [(0,), (1,)], f"Mixed lines=True/False must never batch together: {gs}"
    print("[OK] Phase 4 strict AlignmentError, GPU->CPU sticky OOM retry (0 lost/dup samples) & ready_groups verified")


def test_astra_pipeline_gates_group_dac_zero_eos_policy_and_telemetry() -> None:
    """Explicit regression gates for Astra P1-01, P1-08, P1-09, P2-01, P2-04, P2-05."""
    try:
        import torch
    except ImportError:
        return

    layout = ModelLayout(40, 256, 8, "t3p5", True, False, non_moe_linear_bytes=int(1.10 * GIB), shared_fused=True)
    p8 = choose_placement(layout, MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB)), vram_budget_bytes=8 * GIB)
    drama = _FakeDrama()

    def _fake_render(take, plan, refs, history, guidance, tok, cfg, **kw):
        return PromptPair(positive=np.zeros((16, 11), dtype=np.int64), contrast=None, sys_prefix_len=0, contrast_sys_prefix_len=0, local_map={0: 0})

    # 1. P1-08: Multi-group capacity change with staged GPU DAC parks staged DAC BEFORE Group 1 runner allocation!
    class _TrackDecMod:
        def __init__(self) -> None:
            self.device = "cpu"
            self.moves: List[str] = []

        def set_compute_dtype(self, _dt):
            pass

        def to_device_preserving_dtype(self, dev, force_fp32=False):
            self.device = str(dev)
            self.moves.append(str(dev))

    dec_mod = _TrackDecMod()
    rm_g = ResourceManager(
        torch.device("cuda:0"),
        p8,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(1.80 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    rm_g.attach_decode_codec(dec_mod, use_decode_only=True)
    dac_state_at_group_entry: List[str] = []

    def _multi_group_exec(d, prompts, spec: GroupSpec, *, on_rows=None, **kw) -> GroupResult:
        dac_state_at_group_entry.append(rm_g.dac_state)
        rows = _make_semantic_rows(10 + spec.take_ids[0] * 100, 60)
        if on_rows is not None:
            on_rows(spec.take_ids[0], 0, rows)
        # Simulate Group 0 publishing a 1024-cap runner while Group 1 needs 2048-cap -> runner not reused!
        cap = 1024 if spec.take_ids[0] == 0 else 2048
        d._persistent_runner = {"in_use": False, "key": (1, "split", 1, False, 0.0, 0.9, 4097, 0.9, 0.9, 30, 0.9, cap)}
        return GroupResult(
            rows=[RowOutcome(spec.take_ids[0], "eos", rows, 60, 0)],
            group_seed=spec.seed, take_ids=spec.take_ids, physical_batch=1, capacity=cap, lines=False,
            graph_captured=True, graph_reused=(spec.take_ids[0] > 0), transport_mode="direct_coalesced",
            prefix_cache_hit=False, prefix_cache_len=128, prefill_s=0.02, warmup_s=0.03, graph_capture_s=0.05,
            llm_active_s=0.10, active_semantic_frames=58, steps=60, cancelled=False,
            offload_stats={"offloaded_moe_layers": 40, "decode_cache_hit_pct": 87.5, "decode_h2d_gib": 0.42, "prefill_h2d_gib": 0.11},
        )

    req_2g = SynthesisRequest(
        script="<|speaker:0|> 첫 번째 화자\n<|speaker:1|> 두 번째 화자",
        speaker_mode="one take per line",
        max_new_tokens=1500,
    )
    out_2g = run_pipeline(
        req_2g, drama3=drama, codec=None, decode_codec=dec_mod, resources=rm_g,
        ref_encoder=ReferenceEncoderCache(), prefix_store=None, cancel=CancelToken(),
        emit_pcm=lambda _p: None, run_group_fn=_multi_group_exec, decode_fn=_deterministic_causal_decode,
        render_fn=_fake_render, refs_override=[],
    )
    assert out_2g.status == "succeeded"
    assert dac_state_at_group_entry == ["CPU_READY", "CPU_READY"], (
        f"P1-08 staged GPU DAC must be parked before Group 1 runner allocation: {dac_state_at_group_entry}"
    )
    # P2-05: Full GPU qualification telemetry preserved in group_telemetry + dac_compute_dtype intact!
    t0 = out_2g.metrics["takes"][0]
    assert t0["graph_captured"] is True and t0["transport_mode"] == "direct_coalesced"
    assert t0["prefix_cache_len"] == 128 and t0["offloaded_moe_layers"] == 40
    assert t0["decode_cache_hit_pct"] == 87.5 and t0["decode_h2d_gib"] == 0.42 and t0["prefill_h2d_gib"] == 0.11
    assert t0["warmup_s"] == 0.03 and t0["active_semantic_frames"] == 58
    assert out_2g.metrics["dac_compute_dtype"] == "fp16_snake32"

    # 2. P1-09: Empty EOS on intermediate speaker take MUST NOT return succeeded!
    def _empty_first_take(d, prompts, spec: GroupSpec, **kw) -> GroupResult:
        tid = spec.take_ids[0]
        rows = _make_semantic_rows(10, 0) if tid == 0 else _make_semantic_rows(100, 30)
        return GroupResult(
            rows=[RowOutcome(tid, "eos", rows, len(rows), 0)],
            group_seed=spec.seed, take_ids=spec.take_ids, physical_batch=1, capacity=1024, lines=False,
            graph_captured=False, graph_reused=False, transport_mode="resident", prefix_cache_hit=False,
            prefix_cache_len=0, prefill_s=0.01, warmup_s=0.0, graph_capture_s=0.0, llm_active_s=0.0,
            active_semantic_frames=0, steps=len(rows), cancelled=False,
        )

    out_miss = run_pipeline(
        req_2g, drama3=_FakeDrama(), codec=None, decode_codec=None,
        resources=ResourceManager(torch.device("cpu"), p8),
        ref_encoder=ReferenceEncoderCache(), prefix_store=None, cancel=CancelToken(),
        emit_pcm=lambda _p: None, run_group_fn=_empty_first_take, decode_fn=_deterministic_causal_decode,
        render_fn=_fake_render, refs_override=[],
    )
    assert out_miss.status == "incomplete" and out_miss.metrics["missing_take_ids"] == [0], (
        f"P1-09 intermediate empty EOS must return incomplete with missing_take_ids=[0], got {out_miss}"
    )
    # P2-04: 0 active_semantic_frames / 0 llm_active_s yields llm_rt_x=None (not inflated!)
    assert out_miss.metrics["llm_rt_x"] is None

    # P1-09 facade check: zero_frames_eos raises RuntimeError in FitqDrama3Backend.synthesize()!
    class _ZeroBackend(FitqDrama3Backend):
        def events(self, req, *, cancel=None):
            yield Outcome(status="failed", reason="zero_frames_eos")

    try:
        _ZeroBackend().synthesize(SynthesisRequest(script="empty"))
        raise AssertionError("P1-09 FitqDrama3Backend.synthesize() must raise on failed zero_frames_eos!")
    except RuntimeError as exc:
        assert "zero_frames_eos" in str(exc)

    # 3. P2-01: Prefix cache save_ram=False does NOT leak to subsequent request omitting the option!
    pstore = PrefixCacheStore(host_avail_probe=lambda: 16 * GIB, save_ram=True)
    run_pipeline(
        SynthesisRequest(script="req1", extra={"prefix_cache_save_ram": False}),
        drama3=_FakeDrama(), codec=None, decode_codec=None,
        resources=ResourceManager(torch.device("cpu"), p8),
        ref_encoder=ReferenceEncoderCache(), prefix_store=pstore, cancel=CancelToken(),
        emit_pcm=lambda _p: None, run_group_fn=_multi_group_exec, decode_fn=_deterministic_causal_decode,
        render_fn=_fake_render, refs_override=[],
    )
    assert pstore.save_ram is False
    run_pipeline(
        SynthesisRequest(script="req2"),
        drama3=_FakeDrama(), codec=None, decode_codec=None,
        resources=ResourceManager(torch.device("cpu"), p8),
        ref_encoder=ReferenceEncoderCache(), prefix_store=pstore, cancel=CancelToken(),
        emit_pcm=lambda _p: None, run_group_fn=_multi_group_exec, decode_fn=_deterministic_causal_decode,
        render_fn=_fake_render, refs_override=[],
    )
    assert pstore.save_ram is True, "P2-01 prefix_cache_save_ram=False leaked into subsequent request!"

    # 4. P1-01 (pipeline layer): silence_abort keeps external CancelToken unset & preserves committed PCM!
    ext_tok = CancelToken()
    emitted_abort: List[PCM] = []

    def _silent_after_win0(win: DacWindow, _dev: Any, _fp16: bool) -> np.ndarray:
        n_samp = win.codes.shape[1] * DAC_FRAME_SAMPLES
        if win.seq == 0:
            t = np.linspace(0.0, n_samp / 44100.0, n_samp, endpoint=False, dtype=np.float32)
            return (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        return np.full((n_samp,), 0.00001, dtype=np.float32)

    def _long_group(d, prompts, spec: GroupSpec, *, on_rows=None, **kw) -> GroupResult:
        full = _make_semantic_rows(10, 144)
        if on_rows is not None:
            for pos in range(0, 144, 48):
                on_rows(0, pos, full[pos : pos + 48])
        return GroupResult(
            rows=[RowOutcome(0, "eos", full, 144, 0)],
            group_seed=spec.seed, take_ids=(0,), physical_batch=1, capacity=1024, lines=False,
            graph_captured=True, graph_reused=True, transport_mode="resident", prefix_cache_hit=False,
            prefix_cache_len=0, prefill_s=0.0, graph_capture_s=0.0, llm_active_s=0.1, steps=144, cancelled=False,
        )

    out_ab = run_pipeline(
        SynthesisRequest(script="silence abort test", extra={"abort_silence_s": 2.0}),
        drama3=_FakeDrama(), codec=None, decode_codec=None,
        resources=ResourceManager(torch.device("cpu"), p8),
        ref_encoder=ReferenceEncoderCache(), prefix_store=None, cancel=ext_tok,
        emit_pcm=emitted_abort.append, run_group_fn=_long_group, decode_fn=_silent_after_win0,
        render_fn=_fake_render, refs_override=[],
    )
    assert not ext_tok.is_set(), "P1-01 internal silence_abort must NOT mutate external CancelToken!"
    assert out_ab.status == "incomplete" and out_ab.reason == "silence_abort"
    assert len(emitted_abort) >= 1 and out_ab.metrics["emitted_samples"] > 0
    print("[OK] Astra P1-01/08/09 & P2-01/04/05 pipeline regression gates verified")


def test_stateful_dac_fail_closed_and_on_pcm_error_isolation() -> None:
    """Verify Option A fail-closed topology check and Astra's narrowed OOM catch (excludes on_pcm)."""
    try:
        import torch
    except ImportError:
        print("[SKIP] torch unavailable for stateful DAC isolation test")
        return

    from say_a.backends.drama3.dac import DacDecodeStage
    from say_a.backends.drama3.dac_streaming import StreamingCausalDac

    # 1. Fail-closed topology check on arbitrary/mismatched codec objects
    class _IncompatibleCodec:
        pass

    assert StreamingCausalDac.supports(None) is False
    assert StreamingCausalDac.supports(_IncompatibleCodec()) is False

    layout = ModelLayout(40, 256, 8, "t3p5", True, False, non_moe_linear_bytes=int(1.10 * GIB), shared_fused=True)
    p24 = choose_placement(layout, MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(22.5 * GIB)), vram_budget_bytes=24 * GIB)
    assert p24.dac_mode == "stateful"

    rm_fc = ResourceManager(
        torch.device("cuda:0"),
        p24,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(4.0 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    stage_fc = DacDecodeStage(
        dec_mod=_IncompatibleCodec(),
        use_decode_only=True,
        resources=rm_fc,
        on_pcm=lambda _w, _win: None,
        cancel=CancelToken(),
    )
    assert stage_fc.dac_mode == "windowed", "Unsupported codec topology must fail closed to windowed mode!"

    # 2. Astra bonus bug fix: an exception raised inside on_pcm (even if its message mentions OOM!)
    #    must propagate directly without retrying decode on CPU or recording a DAC GPU OOM downgrade.
    decode_calls = 0
    pcm_calls = 0

    def _ok_decode(win: DacWindow, _dev: Any, _fp16: bool) -> np.ndarray:
        nonlocal decode_calls
        decode_calls += 1
        return np.zeros((win.codes.shape[1] * DAC_FRAME_SAMPLES,), dtype=np.float32)

    def _boom_on_pcm(_wav: np.ndarray, _win: DacWindow) -> None:
        nonlocal pcm_calls
        pcm_calls += 1
        raise RuntimeError("downstream sink out of memory")

    rm_iso = ResourceManager(
        torch.device("cuda:0"),
        p24,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(4.0 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    stage_iso = DacDecodeStage(
        dec_mod=None,
        use_decode_only=False,
        resources=rm_iso,
        on_pcm=_boom_on_pcm,
        cancel=CancelToken(),
        decode_fn=_ok_decode,
    )
    win0 = DacWindow(seq=0, semantic_offset=0, context_frames=0, new_frames=16, codes=np.zeros((10, 16), dtype=np.int64))
    try:
        stage_iso.submit(win0)
        raise AssertionError("Exception inside on_pcm must propagate!")
    except RuntimeError as exc:
        assert "downstream sink out of memory" in str(exc)

    assert decode_calls == 1, f"on_pcm failure must NOT trigger decode retry (got decode_calls={decode_calls})"
    assert pcm_calls == 1, f"on_pcm failure must NOT emit duplicate PCM (got pcm_calls={pcm_calls})"
    assert stage_iso.downgrades == [], f"on_pcm failure must NOT record GPU DAC OOM downgrade: {stage_iso.downgrades}"
    assert rm_iso.dac_state != "CPU_STICKY", f"on_pcm failure must NOT poison DAC to CPU_STICKY: {rm_iso.dac_state}"
    print("[OK] Option A fail-closed topology & narrowed OOM catch (on_pcm isolation) verified")


def run_all() -> None:
    test_canonical_dac_cursor_partition_invariance()
    test_offline_vs_streaming_bit_identical_pcm_across_callbacks()
    test_speaker_reordering_alignment_error_and_gpu_oom_cpu_sticky_retry()
    test_astra_pipeline_gates_group_dac_zero_eos_policy_and_telemetry()
    test_stateful_dac_fail_closed_and_on_pcm_error_isolation()


if __name__ == "__main__":
    run_all()
    print("PIPELINE_TESTS_PASSED")
