"""Live CUDA/Host memory probe and single owner of the Drama 3 DAC & encoder placement state machine."""
from __future__ import annotations

import gc
import time
from typing import Any, Callable, Optional, Tuple

from ...hardware import get_system_ram_gib
from .budget import (
    GIB,
    AdmitDecision,
    DacState,
    GroupAdmitDecision,
    MemorySnapshot,
    Placement,
    admit_dac,
    admit_group_runtime,
    admit_ref_encoder,
    estimate_dac_weights_bytes,
    estimate_dac_workspace_bytes,
)


def probe_memory_snapshot(
    torch_device: Any,
    *,
    include_host: bool = True,
) -> MemorySnapshot:
    """Measure live driver-free, allocated, reserved, inactive-split CUDA bytes and host available RAM."""
    host_avail_b: Optional[int] = None
    if include_host:
        try:
            _, avail_gib = get_system_ram_gib()
            if avail_gib > 0.0:
                host_avail_b = int(avail_gib * GIB)
        except Exception:
            host_avail_b = None

    dev_str = str(torch_device) if torch_device is not None else "cpu"
    if torch_device is None or getattr(torch_device, "type", "cpu") != "cuda":
        return MemorySnapshot(
            device=dev_str,
            total_bytes=0,
            free_bytes=None,
            host_available_bytes=host_avail_b,
            monotonic_ns=time.monotonic_ns(),
        )

    import torch

    if not (callable(getattr(torch.cuda, "is_available", None)) and torch.cuda.is_available()):
        return MemorySnapshot(
            device=dev_str,
            total_bytes=0,
            free_bytes=None,
            host_available_bytes=host_avail_b,
            monotonic_ns=time.monotonic_ns(),
        )

    free_b, total_b = torch.cuda.mem_get_info(torch_device)
    alloc_b = int(torch.cuda.memory_allocated(torch_device))
    res_b = int(torch.cuda.memory_reserved(torch_device))
    inactive_split: Optional[int] = None
    try:
        stats = torch.cuda.memory_stats(torch_device)
        if isinstance(stats, dict) and "inactive_split_bytes.all.current" in stats:
            inactive_split = int(stats["inactive_split_bytes.all.current"])
    except Exception:
        inactive_split = None

    return MemorySnapshot(
        device=dev_str,
        total_bytes=int(total_b),
        free_bytes=int(free_b),
        allocated_bytes=alloc_b,
        reserved_bytes=res_b,
        inactive_split_bytes=inactive_split,
        host_available_bytes=host_avail_b,
        monotonic_ns=time.monotonic_ns(),
    )


def _is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "hip out of memory" in msg


class ResourceManager:
    """Single owner of live DAC placement state (`CPU_READY | GPU_STAGED | GPU_RESIDENT | CPU_STICKY`).

    Invariants:
      - Only the inference owner calls transition methods.
      - Flushes PyTorch CUDA cache at most ONCE per admission under pressure, then remeasures.
      - Never evicts an active streaming runner (`allow_evict_runner=False`).
      - On genuine GPU OOM, transitions permanently for the request into `CPU_STICKY` (never bounces back
        to GPU in `finally`!).
    """

    def __init__(
        self,
        torch_device: Any,
        placement: Placement,
        *,
        probe_fn: Optional[Callable[[Any], MemorySnapshot]] = None,
        empty_cache_fn: Optional[Callable[[], None]] = None,
        sync_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.torch_device = torch_device
        self.placement = placement
        self._probe_fn = probe_fn or (lambda d: probe_memory_snapshot(d, include_host=False))
        self._empty_cache_fn = empty_cache_fn
        self._sync_fn = sync_fn
        self.dac_state: DacState = "CPU_READY"
        self.last_decode_device: str = "unadmitted"
        self.last_decode_dtype: str = "fp32"
        self.last_decision: Optional[AdmitDecision] = None
        self.last_snapshot: Optional[MemorySnapshot] = None
        self.snapshots: list[MemorySnapshot] = []
        self._decode_codec: Any = None
        self._use_decode_only: bool = True

    @property
    def is_cuda(self) -> bool:
        if self.torch_device is None or getattr(self.torch_device, "type", "cpu") != "cuda":
            return False
        if self._probe_fn is not None and self._empty_cache_fn is not None:
            return True
        import torch

        return bool(callable(getattr(torch.cuda, "is_available", None)) and torch.cuda.is_available())

    def _empty_cache(self) -> None:
        if self._empty_cache_fn is not None:
            self._empty_cache_fn()
            return
        if self.is_cuda:
            import torch

            torch.cuda.empty_cache()

    def _synchronize(self) -> None:
        if self._sync_fn is not None:
            self._sync_fn()
            return
        if self.is_cuda:
            import torch

            torch.cuda.synchronize(self.torch_device)

    def probe(self) -> MemorySnapshot:
        snap = self._probe_fn(self.torch_device)
        self.last_snapshot = snap
        if len(self.snapshots) < 32:
            self.snapshots.append(snap)
        return snap

    def attach_decode_codec(self, decode_codec: Any, *, use_decode_only: bool = True) -> None:
        """Stage decode codec after load; promote to `GPU_RESIDENT` only if actual post-load VRAM fits."""
        self._decode_codec = decode_codec
        self._use_decode_only = bool(use_decode_only)
        self.dac_state = "CPU_READY"

        if decode_codec is None:
            return
        if self.placement.dac_fp16 and self._use_decode_only and not self.placement.codec_on_cpu:
            import torch

            decode_codec.set_compute_dtype(torch.float16)

        if self.placement.resident_decode_codec and self._use_decode_only and self.is_cuda:
            snap = self.probe()
            min_res = estimate_dac_weights_bytes(fp16=self.placement.dac_fp16) + estimate_dac_workspace_bytes(
                self.placement.dac_window,
                self.placement.dac_context,
                fp16=self.placement.dac_fp16,
                stateful=(self.placement.dac_mode == "stateful"),
            )
            if snap.free_bytes is not None and snap.free_bytes >= min_res:
                try:
                    decode_codec.to_device_preserving_dtype(self.torch_device)
                    self.dac_state = "GPU_RESIDENT"
                    return
                except BaseException as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    decode_codec.to_device_preserving_dtype("cpu", force_fp32=(not self.placement.dac_fp16))
                    self._empty_cache()
                    self.dac_state = "CPU_READY"

    def _move_dac_to_gpu(self) -> None:
        if self._decode_codec is None:
            return
        if self._use_decode_only:
            if self.placement.dac_fp16:
                import torch

                self._decode_codec.set_compute_dtype(torch.float16)
            self._decode_codec.to_device_preserving_dtype(self.torch_device)
        else:
            self._decode_codec.to(self.torch_device)

    def _move_dac_to_cpu_fp32(self) -> None:
        if self._decode_codec is None:
            return
        if self._use_decode_only:
            self._decode_codec.to_device_preserving_dtype("cpu", force_fp32=True)
        else:
            self._decode_codec.to("cpu")

    def begin_request(self) -> None:
        """Reset per-request sticky CPU fallback and last-decode telemetry at request boundary."""
        if self.dac_state == "CPU_STICKY":
            self.dac_state = "CPU_READY"
        self.last_decode_device = "unadmitted"
        self.last_decode_dtype = "fp32"

    def admit_for_decode(
        self,
        *,
        allow_evict_runner: bool = False,
        evict_runner_fn: Optional[Callable[[], None]] = None,
        force_gpu: bool = False,
    ) -> Tuple[Any, AdmitDecision]:
        """Execute phase-aware DAC admission (load -> runner ready -> decode).

        Returns `(device_to_run_on, AdmitDecision)`.
        """
        import torch

        snap = self.probe()
        dec = admit_dac(
            self.placement,
            snap,
            current_state=self.dac_state,
            is_cuda=self.is_cuda,
            force_gpu=force_gpu,
        )

        # Single pressure-relief flush + remeasure if cache is reclaimable
        if dec.action in ("cpu", "park", "reject") and dec.flush_recommended and self.is_cuda:
            self._empty_cache()
            snap = self.probe()
            dec = admit_dac(
                self.placement,
                snap,
                current_state=self.dac_state,
                is_cuda=self.is_cuda,
                force_gpu=force_gpu,
            )

        # Optional idle-runner eviction ONLY under genuine GPU VRAM pressure (never when CPU DAC is configured, P2-03).
        _pressure_reasons = ("cpu_vram_fallback", "resident_workspace_shortage", "staged_workspace_shortage")
        if (
            dec.action in ("cpu", "park")
            and dec.reason in _pressure_reasons
            and allow_evict_runner
            and evict_runner_fn is not None
            and self.is_cuda
            and self.placement.dac_policy != "cpu"
            and self.dac_state != "CPU_STICKY"
        ):
            evict_runner_fn()
            snap = self.probe()
            dec = admit_dac(
                self.placement,
                snap,
                current_state=self.dac_state,
                is_cuda=self.is_cuda,
                force_gpu=force_gpu,
            )

        self.last_decision = dec

        if dec.action == "reject":
            raise RuntimeError(
                f"Mandatory GPU DAC admission rejected ({dec.reason}; "
                f"need={dec.incremental_bytes / GIB:.2f} GiB, free={(snap.free_bytes or 0) / GIB:.2f} GiB)"
            )

        if dec.action == "park":
            # Resident or staged GPU DAC lacks workspace headroom -> park on CPU FP32 for this decode!
            self._move_dac_to_cpu_fp32()
            self._empty_cache()
            self.dac_state = "CPU_READY"
            self.last_decode_device = "cpu"
            self.last_decode_dtype = "fp32"
            return torch.device("cpu"), dec

        if dec.action == "cpu":
            if self.dac_state in ("GPU_STAGED", "GPU_RESIDENT"):
                self._move_dac_to_cpu_fp32()
                self._empty_cache()
                self.dac_state = "CPU_READY"
            elif self.dac_state == "CPU_READY":
                self._move_dac_to_cpu_fp32()
            self.last_decode_device = "cpu"
            self.last_decode_dtype = "fp32"
            return torch.device("cpu"), dec

        # dec.action == "admit"
        if self.dac_state == "CPU_READY":
            try:
                self._move_dac_to_gpu()
                self.dac_state = "GPU_STAGED"
                self.last_decode_device = str(self.torch_device)
                self.last_decode_dtype = dec.dac_dtype
                return self.torch_device, dec
            except BaseException as exc:
                if not _is_cuda_oom(exc):
                    raise
                self.on_decode_oom()
                if force_gpu:
                    raise
                fallback = AdmitDecision("cpu", dec.incremental_bytes, "cpu_oom_fallback", "fp32")
                self.last_decision = fallback
                return torch.device("cpu"), fallback

        self.last_decode_device = str(self.torch_device)
        self.last_decode_dtype = dec.dac_dtype
        return self.torch_device, dec

    def on_decode_oom(self) -> None:
        """Transition into `CPU_STICKY` after genuine device OOM (sync -> park CPU FP32 -> clear cache)."""
        try:
            self._synchronize()
        except Exception:
            pass
        self._move_dac_to_cpu_fp32()
        self._empty_cache()
        self.dac_state = "CPU_STICKY"
        self.last_decode_device = "cpu"
        self.last_decode_dtype = "fp32"

    def release_staged_dac(self) -> None:
        """Park `GPU_STAGED` DAC back on CPU after request completes; keep `GPU_RESIDENT` warm."""
        if self.dac_state == "GPU_STAGED":
            self._move_dac_to_cpu_fp32()
            self._empty_cache()
            self.dac_state = "CPU_READY"

    def admit_group_runner(
        self,
        *,
        physical_batch: int,
        capacity: int,
        max_prompt: int,
        ragged: bool,
        reusing_existing_runner: bool = False,
        reclaimable_idle_runner_bytes: int = 0,
        evict_runner_fn: Optional[Callable[[], None]] = None,
        on_dac_parked: Optional[Callable[[], None]] = None,
        n_full_attn: int = 10,
        n_linear_attn: int = 30,
        n_tower_attn: int = 13,
        n_kv_heads: int = 2,
        head_dim: int = 256,
        dtype_bytes: int = 2,
    ) -> GroupAdmitDecision:
        """Group-boundary VRAM admission: parks staged DAC / evicts incompatible runner before allocation (P1-05, P1-08)."""
        snap = self.probe()
        dec = admit_group_runtime(
            physical_batch=physical_batch,
            capacity=capacity,
            max_prompt=max_prompt,
            ragged=ragged,
            snap=snap,
            is_cuda=self.is_cuda,
            dac_state=self.dac_state,
            dac_fp16=self.placement.dac_fp16,
            reusing_existing_runner=reusing_existing_runner,
            reclaimable_idle_runner_bytes=reclaimable_idle_runner_bytes,
            n_full_attn=n_full_attn,
            n_linear_attn=n_linear_attn,
            n_tower_attn=n_tower_attn,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dtype_bytes=dtype_bytes,
        )
        if not self.is_cuda:
            return dec

        took_action = False
        # Park staged DAC whenever needed (or proactively whenever runner is NOT being reused and VRAM is tight)
        if dec.park_staged_dac and self.dac_state == "GPU_STAGED":
            self.release_staged_dac()
            if on_dac_parked is not None:
                on_dac_parked()
            took_action = True
        if dec.evict_idle_runner and evict_runner_fn is not None and not reusing_existing_runner:
            evict_runner_fn()
            took_action = True
        if dec.flush_recommended or took_action:
            self._empty_cache()
            took_action = True

        if took_action:
            snap = self.probe()
            dec = admit_group_runtime(
                physical_batch=physical_batch,
                capacity=capacity,
                max_prompt=max_prompt,
                ragged=ragged,
                snap=snap,
                is_cuda=self.is_cuda,
                dac_state=self.dac_state,
                dac_fp16=self.placement.dac_fp16,
                reusing_existing_runner=reusing_existing_runner,
                reclaimable_idle_runner_bytes=0 if (dec.evict_idle_runner and evict_runner_fn is not None) else reclaimable_idle_runner_bytes,
                n_full_attn=n_full_attn,
                n_linear_attn=n_linear_attn,
                n_tower_attn=n_tower_attn,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                dtype_bytes=dtype_bytes,
            )

        if not dec.admitted:
            raise RuntimeError(
                f"Group VRAM admission rejected before cache allocation: {dec.reason}. "
                "Reduce batch_size, voice_guidance, or max_new_tokens."
            )
        return dec

    def admit_encoder_for_refs(self, encoder_model: Any, max_duration_s: float) -> Tuple[Any, bool, AdmitDecision]:
        """Duration-aware placement of the reference encoder on GPU with automatic CPU fallback."""
        import torch

        snap = self.probe()
        dec = admit_ref_encoder(max_duration_s, self.placement, snap, is_cuda=self.is_cuda)
        if dec.action == "cpu" and dec.flush_recommended and self.is_cuda:
            self._empty_cache()
            snap = self.probe()
            dec = admit_ref_encoder(max_duration_s, self.placement, snap, is_cuda=self.is_cuda)

        if dec.action != "admit":
            return torch.device("cpu"), False, dec

        try:
            encoder_model.to(self.torch_device)
            return self.torch_device, True, dec
        except BaseException as exc:
            if not _is_cuda_oom(exc):
                raise
            encoder_model.to("cpu")
            self._empty_cache()
            return torch.device("cpu"), False, AdmitDecision("cpu", dec.incremental_bytes, "ref_enc_oom_cpu", "fp32")

    def release_encoder(self, encoder_model: Any, moved: bool) -> None:
        if moved and encoder_model is not None:
            try:
                encoder_model.to("cpu")
            finally:
                self._empty_cache()

    def close(self) -> None:
        self._decode_codec = None
        self.dac_state = "CPU_READY"
        gc.collect()
        if self.is_cuda:
            try:
                self._synchronize()
            except Exception:
                pass
            try:
                import torch

                clear_ws = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
                if callable(clear_ws):
                    clear_ws()
            except Exception:
                pass
            self._empty_cache()
