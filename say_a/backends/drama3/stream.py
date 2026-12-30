"""Single-owner worker lifecycle and lossless bounded PCM channel with out-of-band terminal Outcome."""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Callable, Deque, Iterator, Optional

from ..base import BackendEvent, CancelToken, Outcome, PCM

log = logging.getLogger("say_a.backends.drama3.stream")

DEFAULT_CHANNEL_MAX_WINDOWS = 4
DEFAULT_CHANNEL_MAX_BYTES = 8 * 1024 * 1024  # 8 MiB (~47 s mono float32)


class BoundedPcmChannel:
    """Lossless bounded ordered PCM channel with out-of-band terminal Outcome.

    Invariants:
      - Normal `put(pcm)` blocks cleanly when full and NEVER drops oldest PCM!
      - `close(outcome)` sets terminal state OUT OF BAND (never competes for a queue slot!).
      - A draining consumer receives ALL queued `PCM` items in order before seeing `Outcome`.
      - `abort()` immediately wakes any blocked producer or consumer and records abandoned samples.
    """

    def __init__(
        self,
        *,
        max_windows: int = DEFAULT_CHANNEL_MAX_WINDOWS,
        max_bytes: int = DEFAULT_CHANNEL_MAX_BYTES,
    ) -> None:
        self._max_windows = max(1, int(max_windows))
        self._max_bytes = max(4096, int(max_bytes))
        self._cond = threading.Condition()
        self._buf: Deque[PCM] = deque()
        self._bytes: int = 0
        self._closed: bool = False
        self._aborted: bool = False
        self._outcome: Optional[Outcome] = None
        self.abandoned_samples: int = 0

    def put(self, pcm: PCM, cancel: CancelToken) -> bool:
        """Enqueue one `PCM` chunk, waiting for capacity or cancellation. Returns False if aborted/closed."""
        nbytes = int(pcm.audio.nbytes)
        with self._cond:
            while (
                (len(self._buf) >= self._max_windows or (self._buf and self._bytes + nbytes > self._max_bytes))
                and not self._closed
                and not self._aborted
                and not cancel.is_set()
            ):
                self._cond.wait(timeout=0.05)
            if self._closed or self._aborted or cancel.is_set():
                return False
            self._buf.append(pcm)
            self._bytes += nbytes
            self._cond.notify_all()
            return True

    def close(self, outcome: Outcome) -> None:
        """Publish terminal `Outcome` out of band (succeeds even when PCM deque is full!)."""
        with self._cond:
            if not self._closed:
                self._closed = True
                self._outcome = outcome
                self._cond.notify_all()

    def abort(self) -> None:
        """Mark channel abandoned by consumer; drops undelivered PCM and wakes blocked producer."""
        with self._cond:
            self._aborted = True
            while self._buf:
                dropped = self._buf.popleft()
                self.abandoned_samples += int(dropped.audio.size)
            self._bytes = 0
            self._cond.notify_all()

    def get(self) -> Optional[BackendEvent]:
        """Drain queued PCM in order, then return the single terminal `Outcome`, then `None` (EOF)."""
        with self._cond:
            while not self._buf and not self._closed and not self._aborted:
                self._cond.wait(timeout=0.05)
            if self._buf:
                item = self._buf.popleft()
                self._bytes = max(0, self._bytes - int(item.audio.nbytes))
                self._cond.notify_all()
                return item
            if self._outcome is not None:
                out = self._outcome
                self._outcome = None
                return out
            return None


def run_events_stream(
    *,
    infer_lock: threading.Lock,
    worker_fn: Callable[[Callable[[PCM], None], CancelToken], Outcome],
    cancel: Optional[CancelToken] = None,
    max_windows: int = DEFAULT_CHANNEL_MAX_WINDOWS,
) -> Iterator[BackendEvent]:
    """Run `worker_fn` on ONE dedicated thread owning `infer_lock` and stream `PCM* Outcome EOF`.

    Invariants:
      - Only the dedicated worker thread acquires/releases `infer_lock` (safe even if consumer
        resumes or closes the generator on another thread!).
      - Terminal `Outcome` is published ONLY AFTER `worker_fn` exits and `infer_lock` is released.
      - On consumer abandonment (`GeneratorExit` / early close), signals `cancel`, aborts channel,
        joins the worker cleanly, and NEVER yields inside `finally`.
    """
    tok = cancel or CancelToken()
    ch = BoundedPcmChannel(max_windows=max_windows)
    worker_done = threading.Event()

    def _emit_pcm(pcm: PCM) -> None:
        ch.put(pcm, tok)

    def _worker() -> None:
        outcome: Optional[Outcome] = None
        try:
            with infer_lock:
                outcome = worker_fn(_emit_pcm, tok)
        except ValueError as ve:
            outcome = Outcome(status="failed", reason=str(ve), metrics={"error_kind": "value"})
        except BaseException as exc:
            log.exception("Drama 3 single-pipeline worker failed")
            outcome = Outcome(
                status="failed",
                reason=f"Synthesis failed ({type(exc).__name__})",
                metrics={"error_kind": "internal"},
            )
        finally:
            if outcome is None:
                outcome = Outcome(
                    status="cancelled" if tok.is_set() else "failed",
                    reason=tok.reason if tok.is_set() else "worker_terminated",
                )
            worker_done.set()
            ch.close(outcome)

    thread = threading.Thread(target=_worker, name="say-a-drama3-worker", daemon=True)
    thread.start()

    try:
        while True:
            ev = ch.get()
            if ev is None:
                break
            if isinstance(ev, Outcome):
                # Ensure worker has fully exited & released `infer_lock` before returning terminal Outcome!
                thread.join()
                if ch.abandoned_samples > 0:
                    m = dict(ev.metrics)
                    m["abandoned_samples"] = ch.abandoned_samples
                    ev = Outcome(status=ev.status, reason=ev.reason, metrics=m, warnings=ev.warnings)
                yield ev
                break
            yield ev
    finally:
        if not worker_done.is_set():
            tok.cancel("consumer_closed")
            ch.abort()
        thread.join()
