"""Single CPU RAM Prefix KV Snapshot LRU with safe-RAM accounting and zero disk writes."""
from __future__ import annotations

import hashlib
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from .budget import GIB

log = logging.getLogger("say_a.backends.drama3.prefix")

DEFAULT_SAVE_RAM_LIMIT_BYTES = 1 * GIB
MIN_HOST_SAFETY_RESERVE_BYTES = 2 * GIB
DEFAULT_MAX_ENTRIES_SAVE_RAM = 16


@dataclass(frozen=True)
class PrefixKey:
    generation: int
    row_digest: str
    n_rows: int
    dtype: str
    device: str
    layout_version: int = 1


@dataclass
class PrefixEntry:
    key: PrefixKey
    aligned_rows_bytes: bytes  # exact row equality verification on hit
    payload: Any               # CPU snapshot payload (KV + recurrent states)
    nbytes: int


def compute_prefix_budget_bytes(
    available_host_bytes: int,
    reclaimable_cache_bytes: int,
    *,
    save_ram: bool = True,
) -> int:
    """Compute safe prefix cache byte limit:
      H = A + C
      safe = max(0, H - max(2 GiB, ceil(0.10 * H)))
      save_ram=True  -> min(1 GiB, safe)
      save_ram=False -> min(floor(0.90 * H), safe)
    """
    H = max(0, int(available_host_bytes)) + max(0, int(reclaimable_cache_bytes))
    reserve = max(MIN_HOST_SAFETY_RESERVE_BYTES, int(math.ceil(0.10 * H)))
    safe = max(0, H - reserve)
    if save_ram:
        return min(DEFAULT_SAVE_RAM_LIMIT_BYTES, safe)
    return min(int(math.floor(0.90 * H)), safe)


def make_prefix_key(
    *,
    generation: int,
    aligned_rows_bytes: bytes,
    n_rows: int,
    dtype: str,
    device: str,
    layout_version: int = 1,
) -> PrefixKey:
    digest = hashlib.sha256(aligned_rows_bytes).hexdigest()
    return PrefixKey(
        generation=int(generation),
        row_digest=digest,
        n_rows=int(n_rows),
        dtype=str(dtype),
        device=str(device),
        layout_version=int(layout_version),
    )


class PrefixCacheStore:
    """Single owner of CPU-RAM cross-request prefix snapshots (strictly 0 B disk writes)."""

    def __init__(
        self,
        *,
        host_avail_probe: Callable[[], int],
        save_ram: bool = True,
    ) -> None:
        self._probe = host_avail_probe
        self._save_ram = bool(save_ram)
        self._entries: "OrderedDict[PrefixKey, PrefixEntry]" = OrderedDict()
        self._total_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.skips_low_mem: int = 0

    @property
    def save_ram(self) -> bool:
        return self._save_ram

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def current_limit_bytes(self) -> int:
        avail = max(0, int(self._probe()))
        return compute_prefix_budget_bytes(avail, self._total_bytes, save_ram=self._save_ram)

    def set_policy(self, *, save_ram: bool) -> int:
        """Toggle RAM-saving mode and immediately shrink cache to the new limit."""
        self._save_ram = bool(save_ram)
        return self.shrink_to_limit()

    def shrink_to_limit(self, *, extra_needed_bytes: int = 0, reserve_entries: int = 0) -> int:
        """Evict oldest entries BEFORE allocating/cloning a new snapshot so RAM & count stay strictly bounded."""
        limit = self.current_limit_bytes()
        max_entries = DEFAULT_MAX_ENTRIES_SAVE_RAM if self._save_ram else 256
        entry_cap = max(0, max_entries - max(0, int(reserve_entries)))
        evicted = 0
        while self._entries and (
            len(self._entries) > entry_cap
            or (self._total_bytes + max(0, int(extra_needed_bytes))) > limit
        ):
            _, entry = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - entry.nbytes)
            self.evictions += 1
            evicted += 1
        return evicted

    def get(self, key: PrefixKey, aligned_rows_bytes: bytes) -> Optional[Any]:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        # Exact row equality check guards against hash collision or stale alignment
        if entry.aligned_rows_bytes != aligned_rows_bytes:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry.payload

    def can_store(self, nbytes: int) -> bool:
        """Check whether `nbytes` (plus transient clone headroom) fits the safe host budget."""
        need = max(0, int(nbytes))
        if need == 0:
            return False
        limit = self.current_limit_bytes()
        # Require at least entry size within limit AND live host headroom for transient clone copy
        avail = max(0, int(self._probe()))
        return need <= limit and (avail + self._total_bytes) >= (need * 2 + MIN_HOST_SAFETY_RESERVE_BYTES)

    def put(
        self,
        key: PrefixKey,
        aligned_rows_bytes: bytes,
        payload_factory: Callable[[], Tuple[Any, int]],
        estimated_bytes: int,
    ) -> bool:
        """Evict-before-copy insertion: never clones a snapshot if safe host budget cannot hold it."""
        est = max(1, int(estimated_bytes))
        if key in self._entries:
            old = self._entries.pop(key)
            self._total_bytes = max(0, self._total_bytes - old.nbytes)

        self.shrink_to_limit(extra_needed_bytes=est, reserve_entries=1)
        if not self.can_store(est):
            self.skips_low_mem += 1
            return False

        try:
            payload, actual_bytes = payload_factory()
        except (MemoryError, OSError, RuntimeError) as exc:
            msg = str(exc).lower()
            is_alloc_err = isinstance(exc, MemoryError) or (
                "out of memory" in msg or "cannot allocate" in msg or "alloc" in msg or "enomem" in msg
            )
            if not is_alloc_err:
                raise
            log.warning("Optional prefix cache snapshot skipped on host allocation failure: %s", exc)
            self.skips_low_mem += 1
            return False

        actual = max(1, int(actual_bytes))
        # Recheck after materializing payload, still reserving 1 slot for this entry (P2-02).
        self.shrink_to_limit(extra_needed_bytes=actual, reserve_entries=1)
        if actual > self.current_limit_bytes():
            del payload
            self.skips_low_mem += 1
            return False

        self._entries[key] = PrefixEntry(
            key=key,
            aligned_rows_bytes=aligned_rows_bytes,
            payload=payload,
            nbytes=actual,
        )
        self._entries.move_to_end(key)
        self._total_bytes += actual
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0
