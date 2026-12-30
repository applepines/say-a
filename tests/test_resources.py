"""Phase 3 unified memory budgeter, ResourceManager DAC state machine & PrefixCacheStore tests."""
from __future__ import annotations

import numpy as np

from say_a.audio import encode_wav_bytes
from say_a.backends.base import CancelToken, SpeakerRef
from say_a.backends.drama3.budget import (
    GIB,
    MIB,
    MemorySnapshot,
    ModelLayout,
    PlacementOverrides,
    admit_dac,
    admit_group_runtime,
    choose_placement,
    compute_fitq_offload_plan,
    estimate_group_runtime_vram_bytes,
)
from say_a.backends.drama3.prefix import PrefixCacheStore, compute_prefix_budget_bytes, make_prefix_key
from say_a.backends.drama3.refs import ReferenceEncoderCache, load_ref_mono_torch
from say_a.backends.drama3.resources import ResourceManager


def _t3p5_layout(*, attn_w8: bool = True, shared_fused: bool = True) -> ModelLayout:
    return ModelLayout(
        num_layers=40,
        num_experts=256,
        top_k=8,
        primary_code="t3p5",
        attn_is_w8=attn_w8,
        emb_is_int8=False,
        non_moe_linear_bytes=int(1.10 * GIB),
        shared_fused=shared_fused,
    )


def test_budget_sweep_all_vram_tiers_and_rejections() -> None:
    layout = _t3p5_layout()

    # 1. Exact RTX 5060 (6.8555 GiB free) & RTX 4060 (6.96 GiB free) 8GB tiers
    p5060 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", int(7.93 * GIB), free_bytes=int(6.8555 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=int(7.93 * GIB),
    )
    assert p5060.feasible is True and p5060.dac_policy == "staged_gpu" and p5060.dac_dtype == "fp16_snake32"
    assert p5060.moe_cache_slots >= 40 and p5060.est_model_vram_bytes <= int(4.90 * GIB)

    p4060 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=8 * GIB,
    )
    assert p4060.feasible is True and p4060.dac_policy == "staged_gpu" and p4060.moe_cache_slots >= 42

    # 2. 6GB Turing (GTX 1660S) -> CPU FP32 DAC + feasible offload
    p6 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 6 * GIB, free_bytes=int(5.4 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=6 * GIB,
    )
    assert p6.feasible is True and p6.dac_policy == "cpu" and p6.dac_dtype == "fp32"

    # 3. 10GB / 12GB / 16GB tiers -> resident FP16+FP32-Snake GPU DAC
    for gb in (10, 12, 16):
        pg = choose_placement(
            layout,
            MemorySnapshot("cuda:0", gb * GIB, free_bytes=int((gb - 0.6) * GIB), host_available_bytes=32 * GIB),
            vram_budget_bytes=gb * GIB,
        )
        assert pg.feasible is True and pg.dac_policy == "resident_gpu" and pg.dac_dtype == "fp16_snake32"

    # 4. 24GB full_vram defaults to Option A stateful causal DAC (`dac_mode="stateful"`, 16f, ctx=0, FP32)
    #    requiring < 0.5 GiB workspace (eliminating 24GB WDDM cliff!).
    p24 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(22.5 * GIB), host_available_bytes=32 * GIB),
        vram_budget_bytes=24 * GIB,
    )
    assert p24.feasible is True and p24.mode == "full_vram" and p24.dac_policy == "resident_gpu" and p24.dac_dtype == "fp32"
    assert p24.dac_mode == "stateful" and p24.dac_window == 16 and p24.dac_context == 0
    dec_st = admit_dac(p24, MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(0.80 * GIB)), current_state="GPU_RESIDENT", is_cuda=True)
    assert dec_st.action == "admit" and dec_st.incremental_bytes < int(0.50 * GIB)

    # 4b. Legacy windowed mode (`dac_mode="windowed"`): 48GB gets 128+128/256+320, while 24GB WSL2
    #     (even at optimistic free=23.25G!) caps to 64+64 FP32 so it never hits the 21.8 GiB WDDM cliff!
    p24_win_wsl = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(23.25 * GIB), host_available_bytes=32 * GIB),
        vram_budget_bytes=24 * GIB,
        overrides=PlacementOverrides(dac_mode="windowed"),
    )
    assert p24_win_wsl.feasible is True and p24_win_wsl.dac_mode == "windowed"
    assert p24_win_wsl.dac_window == 64 and p24_win_wsl.dac_context == 64 and p24_win_wsl.dac_dtype == "fp32"

    p48_win = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 48 * GIB, free_bytes=int(46.0 * GIB), host_available_bytes=64 * GIB),
        vram_budget_bytes=48 * GIB,
        overrides=PlacementOverrides(dac_mode="windowed", dac_window=128, dac_context=128),
    )
    dec_256 = admit_dac(p48_win, MemorySnapshot("cuda:0", 48 * GIB, free_bytes=int(1.80 * GIB)), current_state="GPU_RESIDENT", is_cuda=True)
    dec_128 = admit_dac(p24_win_wsl, MemorySnapshot("cuda:0", 24 * GIB, free_bytes=int(1.80 * GIB)), current_state="GPU_RESIDENT", is_cuda=True)
    assert dec_256.action == "park" and dec_256.incremental_bytes > int(2.2 * GIB)
    assert dec_128.action == "admit" and dec_128.incremental_bytes < int(1.6 * GIB)

    # 4c. No hardcoded 6.8 GiB CPU-DAC cliff: clean 6.8G budget with 6.6G free gets staged_gpu FP16 DAC!
    p68_clean = choose_placement(
        layout,
        MemorySnapshot("cuda:0", int(6.8 * GIB), free_bytes=int(6.6 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=int(6.8 * GIB),
    )
    assert p68_clean.feasible is True and p68_clean.dac_policy == "staged_gpu" and p68_clean.dac_dtype == "fp16_snake32"

    # 5. Zero free VRAM & 1 GiB free VRAM rejected
    p0 = choose_placement(layout, MemorySnapshot("cuda:0", 8 * GIB, free_bytes=0), vram_budget_bytes=8 * GIB)
    p1 = choose_placement(layout, MemorySnapshot("cuda:0", 8 * GIB, free_bytes=1 * GIB), vram_budget_bytes=8 * GIB)
    assert not p0.feasible and not p1.feasible

    # 6. Impossible forced 120 slots on 8GB rejected cleanly (NO silent clamp!)
    p_bad_120 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=8 * GIB,
        overrides=PlacementOverrides(moe_cache_slots=120),
    )
    assert not p_bad_120.feasible and "VRAM insufficient" in p_bad_120.rejection_reason

    # 7. Illegal below-min forced slot count & contradictory overrides rejected (NO silent clamp!)
    p_low_slots = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB)),
        vram_budget_bytes=8 * GIB,
        overrides=PlacementOverrides(moe_cache_slots=4),
    )
    assert not p_low_slots.feasible and "outside legal" in p_low_slots.rejection_reason

    p_contra = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB)),
        vram_budget_bytes=8 * GIB,
        overrides=PlacementOverrides(codec_on_cpu=True, offload_codec=False),
    )
    assert not p_contra.feasible and "Contradictory" in p_contra.rejection_reason

    # 8. Constrained host RAM accounts for codec + overhead (P1-07):
    #    15.7 GiB is NOT enough for 14.14 GiB offload + 1.46 GiB codec + load overhead + 1 GiB margin!
    p_host_157 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=int(15.7 * GIB)),
        vram_budget_bytes=8 * GIB,
    )
    assert not p_host_157.feasible and "Host RAM" in p_host_157.rejection_reason

    p_host_tight = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=int(17.5 * GIB)),
        vram_budget_bytes=8 * GIB,
    )
    assert p_host_tight.feasible is True and p_host_tight.repack_workers >= 1

    p_host_oom = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=int(8.0 * GIB)),
        vram_budget_bytes=8 * GIB,
    )
    assert not p_host_oom.feasible and "Host RAM" in p_host_oom.rejection_reason

    # 8b. P1-06: Forced slots=50 on RTX 4060 (6.96G free -> 6.46G usable):
    #     model=5.29G + staged_gpu runtime=1.55G = 6.84G > 6.46G -> MUST reject when GPU DAC forced,
    #     or explicitly step down to CPU DAC (runtime=0.95G, 5.29+0.95=6.24 <= 6.46) when auto!
    p_force50_gpu = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=8 * GIB,
        overrides=PlacementOverrides(moe_cache_slots=50, codec_on_cpu=False),
    )
    assert not p_force50_gpu.feasible and "VRAM insufficient" in p_force50_gpu.rejection_reason

    p_force50_auto = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=8 * GIB,
        overrides=PlacementOverrides(moe_cache_slots=50),
    )
    assert p_force50_auto.feasible is True and p_force50_auto.dac_policy == "cpu"
    assert p_force50_auto.est_model_vram_bytes + p_force50_auto.runtime_reserve_bytes <= int(6.46 * GIB)

    # 8c. P1-05: Exact batch-aware group runtime VRAM admission (B=1 vs B=8 vs CFG on 8GB)
    c_b1, r_b1, _ = estimate_group_runtime_vram_bytes(physical_batch=1, capacity=4096, max_prompt=512, ragged=False)
    c_b8, r_b8, _ = estimate_group_runtime_vram_bytes(physical_batch=8, capacity=4096, max_prompt=1024, ragged=True)
    assert 240 * MIB <= c_b1 <= 250 * MIB and r_b1 == 0
    assert int(1.90 * GIB) <= c_b8 <= int(1.95 * GIB) and r_b8 > 400 * MIB
    snap_8g_post_load = MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(1.60 * GIB))
    d_b1 = admit_group_runtime(
        physical_batch=1, capacity=4096, max_prompt=512, ragged=False,
        snap=snap_8g_post_load, is_cuda=True, dac_state="CPU_READY",
    )
    d_b8 = admit_group_runtime(
        physical_batch=8, capacity=4096, max_prompt=1024, ragged=True,
        snap=snap_8g_post_load, is_cuda=True, dac_state="CPU_READY",
    )
    assert d_b1.admitted is True
    assert d_b8.admitted is False and "group_vram_exceeded" in d_b8.reason

    # 9. Pinned host limit check when pin_experts=True
    p_pin_fail = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=24 * GIB, pinned_available_bytes=2 * GIB),
        vram_budget_bytes=8 * GIB,
        overrides=PlacementOverrides(pin_experts=True),
    )
    assert not p_pin_fail.feasible and "Pinned" in p_pin_fail.rejection_reason

    # 10. Legacy compute_fitq_offload_plan projection parity
    leg = compute_fitq_offload_plan(7.93, 40, 256, 8, "t3p5", True, False, non_moe_linear_gib=1.10, shared_fused=True, free_vram_gib=6.8555)
    assert leg["feasible"] is True and leg["dac_fp16"] is True and leg["moe_cache_slots"] == p5060.moe_cache_slots
    print("[OK] Phase 3 integer-byte budget sweep (6G..24G, host/pinned/contradictory/120-slot) verified")


def test_resource_manager_dac_state_machine_and_oom_sticky() -> None:
    try:
        import torch
    except ImportError:
        print("[SKIP] torch unavailable for ResourceManager test")
        return

    layout = _t3p5_layout()

    class _FakeDecodeCodec:
        def __init__(self, *, fail_gpu_oom: bool = False, fail_bad_err: bool = False) -> None:
            self.device = "cpu"
            self.dtype = "fp32"
            self.moves: list[tuple[str, bool]] = []
            self.fail_gpu_oom = fail_gpu_oom
            self.fail_bad_err = fail_bad_err

        def set_compute_dtype(self, dt) -> None:
            self.dtype = "fp16" if dt == torch.float16 else "fp32"

        def to_device_preserving_dtype(self, dev, *, force_fp32: bool = False) -> None:
            dev_s = str(dev)
            if dev_s.startswith("cuda"):
                if self.fail_bad_err:
                    raise RuntimeError("corrupt weight tensor")
                if self.fail_gpu_oom:
                    raise RuntimeError("CUDA out of memory")
            self.device = dev_s
            if force_fp32:
                self.dtype = "fp32"
            self.moves.append((dev_s, force_fp32))

    # A. Resident GPU DAC workspace shortage -> flushes once; if still short, parks to CPU cleanly (Astra B5 P0!)
    p12 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 12 * GIB, free_bytes=int(11.4 * GIB), host_available_bytes=32 * GIB),
        vram_budget_bytes=12 * GIB,
    )
    free_seq = [int(4.0 * GIB), int(0.10 * GIB), int(0.15 * GIB)]
    flushes = {"n": 0}

    def _probe(_d):
        fb = free_seq.pop(0) if free_seq else int(0.50 * GIB)
        return MemorySnapshot("cuda:0", 12 * GIB, free_bytes=fb, allocated_bytes=8 * GIB, reserved_bytes=8 * GIB + 128 * MIB)

    rm = ResourceManager(
        torch.device("cuda:0"),
        p12,
        probe_fn=_probe,
        empty_cache_fn=lambda: flushes.__setitem__("n", flushes["n"] + 1),
        sync_fn=lambda: None,
    )
    dec_mod = _FakeDecodeCodec()
    rm.attach_decode_codec(dec_mod, use_decode_only=True)
    assert rm.dac_state == "GPU_RESIDENT"

    evicted = {"n": 0}
    dev, decision = rm.admit_for_decode(allow_evict_runner=False, evict_runner_fn=lambda: evicted.__setitem__("n", 1))
    assert dev.type == "cpu" and decision.action == "park" and rm.dac_state == "CPU_READY"
    assert flushes["n"] >= 1
    assert evicted["n"] == 0, "Active runner must NEVER be evicted when allow_evict_runner=False!"

    # B. Staged GPU OOM -> transitions to CPU_STICKY and stays CPU for subsequent calls
    p8 = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(6.96 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=8 * GIB,
    )
    rm8 = ResourceManager(
        torch.device("cuda:0"),
        p8,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(1.60 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    oom_codec = _FakeDecodeCodec(fail_gpu_oom=True)
    rm8.attach_decode_codec(oom_codec, use_decode_only=True)
    dev1, dec1 = rm8.admit_for_decode(allow_evict_runner=False)
    assert dev1.type == "cpu" and dec1.reason == "cpu_oom_fallback" and rm8.dac_state == "CPU_STICKY"
    dev2, dec2 = rm8.admit_for_decode(allow_evict_runner=False)
    assert dev2.type == "cpu" and dec2.reason == "cpu_sticky_after_oom"

    # C. Non-OOM RuntimeError MUST propagate (never masked as CPU fallback!)
    bad_codec = _FakeDecodeCodec(fail_bad_err=True)
    rm_bad = ResourceManager(
        torch.device("cuda:0"),
        p8,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 8 * GIB, free_bytes=int(1.60 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    rm_bad.attach_decode_codec(bad_codec, use_decode_only=True)
    try:
        rm_bad.admit_for_decode(allow_evict_runner=False)
        raise AssertionError("Non-OOM RuntimeError must propagate!")
    except RuntimeError as exc:
        assert "corrupt weight tensor" in str(exc)

    # D. P2-03: CPU-configured DAC MUST NOT evict idle runner even when allow_evict_runner=True;
    #    staged GPU DAC under VRAM pressure DOES evict idle runner when allow_evict_runner=True!
    p6_cpu = choose_placement(
        layout,
        MemorySnapshot("cuda:0", 6 * GIB, free_bytes=int(5.4 * GIB), host_available_bytes=24 * GIB),
        vram_budget_bytes=6 * GIB,
    )
    evict_cpu = {"n": 0}
    rm6 = ResourceManager(
        torch.device("cuda:0"),
        p6_cpu,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 6 * GIB, free_bytes=int(0.5 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    rm6.attach_decode_codec(_FakeDecodeCodec(), use_decode_only=True)
    d6, dec6 = rm6.admit_for_decode(allow_evict_runner=True, evict_runner_fn=lambda: evict_cpu.__setitem__("n", 1))
    assert d6.type == "cpu" and dec6.reason == "cpu_configured" and evict_cpu["n"] == 0

    free_ev = [int(0.55 * GIB), int(1.50 * GIB)]
    evict_gpu = {"n": 0}
    rm_ev = ResourceManager(
        torch.device("cuda:0"),
        p8,
        probe_fn=lambda _d: MemorySnapshot("cuda:0", 8 * GIB, free_bytes=free_ev.pop(0) if free_ev else int(1.50 * GIB)),
        empty_cache_fn=lambda: None,
        sync_fn=lambda: None,
    )
    rm_ev.attach_decode_codec(_FakeDecodeCodec(), use_decode_only=True)
    dev_ev, dec_ev = rm_ev.admit_for_decode(allow_evict_runner=True, evict_runner_fn=lambda: evict_gpu.__setitem__("n", 1))
    assert evict_gpu["n"] == 1 and dev_ev.type == "cuda" and dec_ev.action == "admit"
    # Ground-truth last_decode_device persists across release_staged_dac() (prevents false CPU badge race!)
    assert rm_ev.last_decode_device == "cuda:0" and rm_ev.last_decode_dtype == "fp16_snake32"
    rm_ev.release_staged_dac()
    assert rm_ev.dac_state == "CPU_READY" and rm_ev.last_decode_device == "cuda:0"

    print("[OK] Phase 3 ResourceManager DAC state machine (resident park, OOM sticky, non-OOM propagate, P2-03 evict) verified")


def test_prefix_cache_store_and_in_memory_ref_encoder() -> None:
    # 1. Safe RAM formula check
    # H = 10 GiB -> reserve = max(2 GiB, 1 GiB) = 2 GiB -> safe = 8 GiB
    assert compute_prefix_budget_bytes(10 * GIB, 0, save_ram=True) == 1 * GIB
    assert compute_prefix_budget_bytes(10 * GIB, 0, save_ram=False) == 8 * GIB
    # Low RAM: H = 2.5 GiB -> safe = 0.5 GiB -> both modes bounded by 0.5 GiB!
    assert compute_prefix_budget_bytes(int(2.5 * GIB), 0, save_ram=True) == int(0.5 * GIB)
    assert compute_prefix_budget_bytes(int(2.5 * GIB), 0, save_ram=False) == int(0.5 * GIB)

    avail = {"bytes": 16 * GIB}
    store = PrefixCacheStore(host_avail_probe=lambda: avail["bytes"], save_ram=True)
    k1 = make_prefix_key(generation=1, aligned_rows_bytes=b"rowA" * 16, n_rows=64, dtype="bf16", device="cuda:0")
    k2 = make_prefix_key(generation=1, aligned_rows_bytes=b"rowB" * 16, n_rows=64, dtype="bf16", device="cuda:0")
    k3 = make_prefix_key(generation=1, aligned_rows_bytes=b"rowC" * 16, n_rows=64, dtype="bf16", device="cuda:0")

    # Store two 600 MiB snapshots under 1 GiB limit -> second evicts first BEFORE cloning!
    assert store.put(k1, b"rowA" * 16, lambda: ("snap1", 600 * MIB), 600 * MIB) is True
    assert store.get(k1, b"rowA" * 16) == "snap1" and store.hits == 1
    assert store.get(k1, b"WRONG_ROWS") is None  # exact row equality check!
    assert store.put(k2, b"rowB" * 16, lambda: ("snap2", 600 * MIB), 600 * MIB) is True
    assert len(store) == 1 and store.evictions == 1 and store.total_bytes == 600 * MIB

    # Expand to 90% mode -> holds multiple 600 MiB entries, then toggling save_ram=True shrinks immediately!
    store.set_policy(save_ram=False)
    assert store.put(k3, b"rowC" * 16, lambda: ("snap3", 600 * MIB), 600 * MIB) is True
    assert len(store) == 2 and store.total_bytes == 1200 * MIB
    evicted = store.set_policy(save_ram=True)
    assert evicted == 1 and len(store) == 1 and store.total_bytes <= 1 * GIB

    # Low host RAM bypasses storage cleanly (no OOM clone!)
    avail["bytes"] = 512 * MIB
    assert store.put(k1, b"rowA" * 16, lambda: ("should_not_run", 600 * MIB), 600 * MIB) is False
    assert store.skips_low_mem == 1

    # P2-02: Entry limit is strictly 16 (never 17!) and MemoryError in payload_factory skips gracefully
    avail["bytes"] = 16 * GIB
    store2 = PrefixCacheStore(host_avail_probe=lambda: avail["bytes"], save_ram=True)
    for idx in range(20):
        rb = f"row_{idx:04d}".encode("ascii") * 4
        ki = make_prefix_key(generation=1, aligned_rows_bytes=rb, n_rows=64, dtype="bf16", device="cuda:0")
        assert store2.put(ki, rb, lambda i=idx: (f"s{i}", 1024), 1024) is True
        assert len(store2) <= 16, f"PrefixCacheStore exceeded 16-entry cap: {len(store2)}"
    assert len(store2) == 16

    def _boom_oom():
        raise MemoryError("simulated host OOM during snapshot clone")

    rb_oom = b"row_oom_" * 4
    k_oom = make_prefix_key(generation=1, aligned_rows_bytes=rb_oom, n_rows=64, dtype="bf16", device="cuda:0")
    assert store2.put(k_oom, rb_oom, _boom_oom, 1024) is False
    assert store2.skips_low_mem == 1

    # P1-11: Bounded reference duration rejection BEFORE full expansion (WAV header + compressed MP3)
    try:
        import io as _io
        import struct as _struct
        import subprocess as _sp
        import tempfile as _tf
        from say_a.audio import ensure_ffmpeg_on_path

        # 1. Fake 120-second WAV header with tiny body (proves header check rejects BEFORE reading!)
        hdr = _struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + 120 * 44100 * 2, b"WAVE", b"fmt ", 16, 1, 1, 44100, 88200, 2, 16, b"data", 120 * 44100 * 2)
        try:
            load_ref_mono_torch(SpeakerRef(0, audio_bytes=hdr + b"\x00" * 64), 44100)
            raise AssertionError("Expected ValueError for >45s WAV header before sample expansion")
        except ValueError as exc:
            assert "너무 깁니다" in str(exc)

        # 2. Real compressed 48-second silent MP3 (~96 KB compressed) rejected via bounded ffmpeg `-t 45.25`
        ff = ensure_ffmpeg_on_path()
        if ff:
            proc = _sp.run(
                [ff, "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "48", "-c:a", "libmp3lame", "-b:a", "16k", "-f", "mp3", "pipe:1"],
                capture_output=True, timeout=15, check=True,
            )
            mp3_48s = proc.stdout
            assert len(mp3_48s) < 200_000
            try:
                load_ref_mono_torch(SpeakerRef(0, audio_bytes=mp3_48s), 44100)
                raise AssertionError("Expected ValueError for 48s compressed MP3 reference")
            except ValueError as exc:
                assert "너무 깁니다" in str(exc)
    except ImportError:
        pass

    # 2. In-memory zero-disk SpeakerRef.audio_bytes + optional local transcriber hook
    try:
        import torch

        class _FakeCodecModel:
            def to(self, _d):
                return self

            def encode(self, wav_b):
                return [torch.zeros((10, 12), dtype=torch.long)]

        class _FakeCodec:
            model = _FakeCodecModel()

        layout = _t3p5_layout()
        p_cpu = choose_placement(layout, MemorySnapshot("cpu", 0, free_bytes=None), vram_budget_bytes=0)
        rm_cpu = ResourceManager(torch.device("cpu"), p_cpu)
        wav_bytes = encode_wav_bytes(np.full(4410, 0.1, dtype=np.float32), 44100)
        calls = {"asr": 0}

        def _fake_asr(pcm, sr, lang, cancel):
            calls["asr"] += 1
            return "transcribed hello"

        ref_enc = ReferenceEncoderCache(max_entries=2, max_bytes=1024 * 1024, transcriber=_fake_asr)
        out = ref_enc.encode_refs(
            [SpeakerRef(0, audio_path=None, transcript="", audio_bytes=wav_bytes)],
            codec=_FakeCodec(),
            resources=rm_cpu,
            tidy=False,
            generation=1,
            auto_transcribe=True,
            cancel=CancelToken(),
        )
        assert len(out) == 1 and "transcribed hello" in out[0][0] and calls["asr"] == 1
        assert len(ref_enc) == 1
    except ImportError:
        pass

    print("[OK] Phase 3 PrefixCacheStore (evict-before-copy, toggle shrink, low-RAM bypass) & zero-disk RefEncoder verified")


def run_all() -> None:
    test_budget_sweep_all_vram_tiers_and_rejections()
    test_resource_manager_dac_state_machine_and_oom_sticky()
    test_prefix_cache_store_and_in_memory_ref_encoder()


if __name__ == "__main__":
    run_all()
    print("RESOURCE_TESTS_PASSED")
