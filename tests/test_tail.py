"""Phase 4 non-destructive TailProcessor tests (default preserve-all, EOS trim, opt-in abort)."""
from __future__ import annotations

import numpy as np

from say_a.backends.drama3.tail import TailPolicy, TailProcessor


def _sine(sec: float, sr: int = 44100, amp: float = 0.12) -> np.ndarray:
    t = np.linspace(0.0, sec, int(round(sec * sr)), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_default_policy_preserves_every_sample_exact() -> None:
    sr = 44100
    # 2s speech + 4s dramatic pause + 10s speech + 6s dead tail
    raw = np.concatenate(
        [
            _sine(2.0, sr),
            np.full(4 * sr, 0.00005, dtype=np.float32),
            _sine(10.0, sr, amp=0.02),  # quiet voice
            np.full(6 * sr, 0.00002, dtype=np.float32),
        ]
    )
    tp = TailProcessor(TailPolicy(), sr=sr)
    out_parts = []
    # Split on awkward non-50ms-aligned boundaries
    for s0 in range(0, len(raw), 13777):
        res = tp.push(raw[s0 : s0 + 13777])
        assert not res.abort
        if res.emit.size:
            out_parts.append(res.emit)
    fin = tp.finish(verified_eos=True)
    if fin.emit.size:
        out_parts.append(fin.emit)
    rebuilt = np.concatenate(out_parts)
    assert np.array_equal(raw, rebuilt), "Default TailPolicy MUST preserve 100% of samples bit-for-bit!"
    assert tp.trimmed_samples == 0
    print("[OK] Phase 4 default TailPolicy exact bit-for-bit sample preservation verified")


def test_trim_eos_preserves_pauses_and_only_trims_verified_eos() -> None:
    sr = 44100
    speech_a = _sine(1.5, sr)
    pause_4s = np.full(4 * sr, 0.00005, dtype=np.float32)
    speech_b = _sine(1.5, sr)
    tail_3s = np.full(3 * sr, 0.00005, dtype=np.float32)

    # 1. Pause followed by speech resumption INSIDE same chunk -> full pause preserved!
    tp = TailProcessor(TailPolicy(trim_eos=True, min_dead_s=2.0, keep_tail_s=0.25, holdback_s=5.0), sr=sr)
    c0 = tp.push(speech_a).emit
    # Feed pause + resumption together
    combined_resume = np.concatenate([pause_4s, speech_b])
    c1 = tp.push(combined_resume).emit
    c2 = tp.push(tail_3s).emit
    c3 = tp.finish(verified_eos=True).emit
    out = np.concatenate([x for x in (c0, c1, c2, c3) if x.size])
    # 1.5s + 4.0s + 1.5s + 0.25s = 7.25s (3s dead tail trimmed down to ~0.25s, 4s pause untouched!)
    assert 7.1 * sr <= len(out) <= 7.4 * sr
    assert tp.trimmed_samples >= int(2.6 * sr)

    # 2. Never trim when EOS is NOT verified (e.g. frame_limit or cancelled!)
    tp_nolim = TailProcessor(TailPolicy(trim_eos=True, min_dead_s=2.0, keep_tail_s=0.25, holdback_s=5.0), sr=sr)
    p0 = tp_nolim.push(speech_a).emit
    p1 = tp_nolim.push(tail_3s).emit
    p2 = tp_nolim.finish(verified_eos=False).emit
    out_nolim = np.concatenate([x for x in (p0, p1, p2) if x.size])
    assert len(out_nolim) == len(speech_a) + len(tail_3s) and tp_nolim.trimmed_samples == 0

    # 3. Bounded holdback capacity overflow flushes oldest and sets partial_trim=True
    tp_cap = TailProcessor(TailPolicy(trim_eos=True, min_dead_s=2.0, keep_tail_s=0.25, holdback_s=2.5), sr=sr)
    tp_cap.push(speech_a)
    r_ov = tp_cap.push(np.full(4 * sr, 0.00005, dtype=np.float32))
    assert tp_cap.partial_trim is True and r_ov.emit.size > 0

    # 4. All-silent audio never falsely trims as voiced speech
    tp_sil = TailProcessor(TailPolicy(trim_eos=True), sr=sr)
    sil = np.full(4 * sr, 0.00005, dtype=np.float32)
    q0 = tp_sil.push(sil).emit
    q1 = tp_sil.finish(verified_eos=True).emit
    assert len(q0) + len(q1) == len(sil) and tp_sil.trimmed_samples == 0
    print("[OK] Phase 4 trim_eos holdback, same-chunk resume, unverified-EOS guard & bounded cap verified")


def test_opt_in_abort_ignores_stray_clicks_and_preserves_4s_pause() -> None:
    sr = 44100
    tp = TailProcessor(TailPolicy(trim_eos=False, abort_silence_s=8.0), sr=sr)
    assert not tp.push(_sine(1.0, sr)).abort
    assert not tp.push(np.full(4 * sr, 0.00005, dtype=np.float32)).abort
    assert not tp.push(_sine(0.5, sr)).abort  # resumed speech resets timer
    # 8.5s flatline with stray 50 ms click every 2s MUST still abort
    dead_click = np.full(2 * sr, 0.00005, dtype=np.float32)
    dead_click[sr : sr + int(0.05 * sr)] = 0.0025
    aborted = False
    for _ in range(5):
        if tp.push(dead_click).abort:
            aborted = True
            break
    assert aborted is True
    print("[OK] Phase 4 opt-in abort_silence_s preserves 4s pause & catches clicked dead flatline")


def test_residual_short_voiced_ending_and_abort_partition_invariance() -> None:
    sr = 44100
    # P2-07: 100 ms voiced + 2,100 ms silence + 25 ms voiced ending (< 50 ms residual window!)
    # MUST NOT erase the final 25 ms voiced fragment under trim_eos=True!
    speech_start = _sine(0.10, sr, amp=0.15)
    silence_21 = np.full(int(2.10 * sr), 0.00002, dtype=np.float32)
    ending_25ms = _sine(0.025, sr, amp=0.12)
    raw = np.concatenate([speech_start, silence_21, ending_25ms])
    tp = TailProcessor(TailPolicy(trim_eos=True, min_dead_s=2.0, keep_tail_s=0.25, holdback_s=4.0), sr=sr)
    c0 = tp.push(raw).emit
    c1 = tp.finish(verified_eos=True).emit
    out = np.concatenate([x for x in (c0, c1) if x.size])
    assert len(out) == len(raw) and tp.trimmed_samples == 0, (
        f"Short 25 ms voiced ending must NOT be erased (got {len(out)} vs {len(raw)}, trimmed={tp.trimmed_samples})"
    )

    # P2-08: Abort decision & emitted sample count MUST be identical across chunk partitions!
    # 100 ms speech + 2.1 s silence + 100 ms resumed speech with abort_silence_s=2.0
    raw_abort = np.concatenate([_sine(0.10, sr, amp=0.15), silence_21, _sine(0.10, sr, amp=0.15)])

    def _run_partition(splits: list[int]) -> tuple[bool, int]:
        proc = TailProcessor(TailPolicy(trim_eos=False, abort_silence_s=2.0), sr=sr)
        emitted = 0
        aborted = False
        pos = 0
        idx = 0
        while pos < len(raw_abort):
            sz = splits[idx % len(splits)]
            idx += 1
            res = proc.push(raw_abort[pos : pos + sz])
            emitted += int(res.emit.size)
            pos += sz
            if res.abort:
                aborted = True
                break
        return aborted, emitted

    ab_mono, n_mono = _run_partition([len(raw_abort)])
    ab_before_resume, n_before_resume = _run_partition([len(speech_start) + len(silence_21), len(raw_abort)])
    ab_tiny, n_tiny = _run_partition([777])
    assert ab_mono is True and ab_before_resume is True and ab_tiny is True
    assert n_mono == n_before_resume == n_tiny, (
        f"Abort sample count drifted across partitions: mono={n_mono}, split={n_before_resume}, tiny={n_tiny}"
    )
    print("[OK] Phase 4 P2-07 residual voiced ending preservation & P2-08 chunk-invariant abort verified")


def run_all() -> None:
    test_default_policy_preserves_every_sample_exact()
    test_trim_eos_preserves_pauses_and_only_trims_verified_eos()
    test_opt_in_abort_ignores_stray_clicks_and_preserves_4s_pause()
    test_residual_short_voiced_ending_and_abort_partition_invariance()


if __name__ == "__main__":
    run_all()
    print("TAIL_TESTS_PASSED")
