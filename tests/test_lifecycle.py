"""Phase 4 concurrency & lifecycle stress tests (lossless full channel, cross-thread close, 1,000 random schedules)."""
from __future__ import annotations

import random
import threading
import time
from typing import List

import numpy as np

from say_a.backends.base import CancelToken, Outcome, PCM
from say_a.backends.drama3.stream import BoundedPcmChannel, run_events_stream


def test_full_channel_never_drops_pcm_on_normal_completion() -> None:
    # Reproduces Astra C3 P0 queue-loss scenario with capacity=1 AND capacity=4!
    for cap in (1, 4):
        ch = BoundedPcmChannel(max_windows=cap)
        tok = CancelToken()
        n_chunks = 16

        def _prod() -> None:
            for i in range(n_chunks):
                ok = ch.put(PCM(seq=i, offset=i * 100, sr=44100, audio=np.full(100, float(i), dtype=np.float32)), tok)
                assert ok is True
            ch.close(Outcome(status="succeeded", reason="eos"))

        t = threading.Thread(target=_prod, daemon=True)
        t.start()
        # Deliberately let producer fill the channel completely before reading
        time.sleep(0.02)
        got_seqs: List[int] = []
        outcome = None
        while True:
            ev = ch.get()
            if ev is None:
                break
            if isinstance(ev, PCM):
                got_seqs.append(ev.seq)
            elif isinstance(ev, Outcome):
                outcome = ev
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert got_seqs == list(range(n_chunks)), f"Dropped PCM with cap={cap}: got {got_seqs}"
        assert outcome is not None and outcome.status == "succeeded"
    print("[OK] Phase 4 BoundedPcmChannel lossless full-queue completion verified (cap=1 & cap=4)")


def test_cross_thread_close_early_abandon_and_late_exception() -> None:
    lock = threading.Lock()

    # 1. Close generator on a DIFFERENT thread while producer is blocked -> zero lock/thread leaks!
    blocked_ev = threading.Event()

    def _slow_worker(emit, tok: CancelToken) -> Outcome:
        for i in range(20):
            if tok.is_set():
                return Outcome(status="cancelled", reason=tok.reason)
            emit(PCM(seq=i, offset=i * 128, sr=44100, audio=np.full(128, 0.1, dtype=np.float32)))
            if i == 1:
                blocked_ev.set()
        return Outcome(status="succeeded", reason="eos")

    gen = run_events_stream(infer_lock=lock, worker_fn=_slow_worker, max_windows=1)
    first = next(gen)
    assert isinstance(first, PCM) and first.seq == 0
    assert blocked_ev.wait(timeout=2.0)

    close_err: List[BaseException] = []

    def _closer() -> None:
        try:
            gen.close()
        except BaseException as exc:
            close_err.append(exc)

    ct = threading.Thread(target=_closer, daemon=True)
    ct.start()
    ct.join(timeout=3.0)
    assert not ct.is_alive() and not close_err
    # Infer lock MUST be free immediately!
    assert lock.acquire(blocking=False)
    lock.release()

    # 2. Close BEFORE first next()
    gen2 = run_events_stream(infer_lock=lock, worker_fn=_slow_worker, max_windows=2)
    gen2.close()
    assert lock.acquire(blocking=False)
    lock.release()

    # 3. Late exception after emitting valid PCM yields exactly ONE failed Outcome & frees lock
    def _late_boom(emit, tok: CancelToken) -> Outcome:
        emit(PCM(seq=0, offset=0, sr=44100, audio=np.full(256, 0.2, dtype=np.float32)))
        raise RuntimeError("late worker failure")

    evs = list(run_events_stream(infer_lock=lock, worker_fn=_late_boom, max_windows=4))
    assert len(evs) == 2 and isinstance(evs[0], PCM) and isinstance(evs[1], Outcome)
    assert evs[1].status == "failed"
    assert lock.acquire(blocking=False)
    lock.release()
    print("[OK] Phase 4 cross-thread close, close-before-next & late-exception lock safety verified")


def test_1000_randomized_concurrency_schedules() -> None:
    rng = random.Random(4456473)
    lock = threading.Lock()
    for trial in range(1000):
        cap = 1 if (trial % 2 == 0) else 4
        n_chunks = rng.randint(0, 6)
        cancel_at = rng.choice([None, None, None, 0, 2])
        fail_at = rng.choice([None, None, None, None, 1])
        tok = CancelToken()

        def _worker(emit, ctok: CancelToken, _n=n_chunks, _f=fail_at) -> Outcome:
            for i in range(_n):
                if ctok.is_set():
                    return Outcome(status="cancelled", reason=ctok.reason)
                if _f is not None and i == _f:
                    raise ValueError("injected value failure")
                emit(PCM(seq=i, offset=i * 32, sr=44100, audio=np.full(32, 0.05, dtype=np.float32)))
            return Outcome(status="succeeded", reason="eos")

        gen = run_events_stream(infer_lock=lock, worker_fn=_worker, cancel=tok, max_windows=cap)
        pcms: List[PCM] = []
        outcomes: List[Outcome] = []
        try:
            for ev in gen:
                if isinstance(ev, PCM):
                    pcms.append(ev)
                    if cancel_at is not None and len(pcms) > cancel_at:
                        tok.cancel("rand_cancel")
                        gen.close()
                        break
                elif isinstance(ev, Outcome):
                    outcomes.append(ev)
        finally:
            gen.close()

        # Verify strictly contiguous gap-free offsets on delivered PCM
        for idx, p in enumerate(pcms):
            assert p.seq == idx and p.offset == idx * 32

        if cancel_at is None or n_chunks <= cancel_at:
            # Drained stream MUST observe EXACTLY ONE terminal Outcome
            assert len(outcomes) == 1, f"Trial {trial}: expected 1 Outcome, got {len(outcomes)}"
            if fail_at is not None and fail_at < n_chunks:
                assert outcomes[0].status == "failed"
            else:
                assert outcomes[0].status == "succeeded" and len(pcms) == n_chunks

        # Lock MUST NEVER leak on any schedule
        assert lock.acquire(blocking=False), f"Trial {trial}: infer_lock leaked!"
        lock.release()
    print("[OK] Phase 4 1,000 randomized concurrency schedules (cap=1 & cap=4) passed with 0 drops & 0 leaks")


def run_all() -> None:
    test_full_channel_never_drops_pcm_on_normal_completion()
    test_cross_thread_close_early_abandon_and_late_exception()
    test_1000_randomized_concurrency_schedules()


if __name__ == "__main__":
    run_all()
    print("LIFECYCLE_TESTS_PASSED")
