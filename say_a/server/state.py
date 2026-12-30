"""Server configuration, device/model catalog, and exclusive backend lease/reload state."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..audio import ensure_ffmpeg_on_path
from ..backends import (
    AUDIOCPP_TTS_FAMILIES,
    DEFAULT_AUDIOCPP_BIN,
    PERMISSIVE_BACKENDS,
    BaseTTSBackend,
    make_backend,
)
from ..catalog import (
    discover_all_models,
    discover_models_for_backend,
    resolve_model_path_in_dir,
    resolve_requested_model as _catalog_resolve_requested_model,
)
from ..config import APPROVED_IRODORI_HF_REPOS, GENERIC_MODEL_ALIASES, IRODORI_MODEL_ALIASES
from ..hardware import (
    MEMORY_MODES,
    GPUDeviceInfo,
    RuntimePlan,
    build_runtime_plan,
    detect_gpus,
    device_choices,
    get_system_ram_gib,
    infer_format_from_filename,
)

log = logging.getLogger("say_a.server.state")


class ServerConfig:
    """Admin-controlled server settings (never mutable from untrusted web clients)."""

    def __init__(
        self,
        api_key: str = "",
        allowed_ref_dir: Optional[str] = None,
        allowed_model_dir: Optional[str] = None,
        voice_dir: Optional[str] = None,
        audiocpp_bin: str = DEFAULT_AUDIOCPP_BIN,
        upstream_url: str = "http://127.0.0.1:8000",
        gptsovits_url: str = "http://127.0.0.1:9880",
        max_concurrency: int = 1,
        default_memory_mode: str = "auto",
        default_vram_budget_gib: Optional[float] = None,
        default_family: str = "auto",
        autoload: bool = False,
        allow_dry_run_api: bool = False,
    ) -> None:
        self.api_key = api_key or os.environ.get("SAY_A_API_KEY") or os.environ.get("DRAMA3_API_KEY", "")
        self.allowed_ref_dir = Path(allowed_ref_dir).resolve() if allowed_ref_dir else None
        self.allowed_model_dir = Path(allowed_model_dir).resolve() if allowed_model_dir else None
        self.voice_dir = Path(voice_dir).resolve() if voice_dir else None
        self.audiocpp_bin = audiocpp_bin
        self.upstream_url = upstream_url
        self.gptsovits_url = gptsovits_url
        self.max_concurrency = max(1, int(max_concurrency))
        self.default_memory_mode = default_memory_mode if default_memory_mode in MEMORY_MODES else "auto"
        vb = float(default_vram_budget_gib) if default_vram_budget_gib is not None else 0.0
        self.default_vram_budget_gib: Optional[float] = vb if vb > 0.0 else None
        self.default_family = default_family if default_family in AUDIOCPP_TTS_FAMILIES else "auto"
        self.autoload = bool(autoload)
        self.allow_dry_run_api = bool(allow_dry_run_api)


class ServerState:
    """Thread-safe lifecycle owner for loaded backend, exclusive reload draining, and model catalog."""

    APPROVED_IRODORI_HF_REPOS = (
        "Aratako/Irodori-TTS-v5-Small-MF",
        "Aratako/Irodori-TTS-v5-Small",
    )

    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        ensure_ffmpeg_on_path()
        self.devices: List[GPUDeviceInfo] = detect_gpus(audiocpp_bin=cfg.audiocpp_bin)
        self.device: GPUDeviceInfo = self.devices[0]
        self.plan: RuntimePlan = build_runtime_plan(
            self.device,
            "gguf_q2k_mix",
            "Auto",
            vram_cap_gib=cfg.default_vram_budget_gib,
            memory_mode=cfg.default_memory_mode,
        )
        self.backend: BaseTTSBackend = make_backend("dry_run")
        self.backend.load("", self.device, self.plan)
        self.sem = threading.Semaphore(cfg.max_concurrency)
        self._lifecycle_cond = threading.Condition()
        self._switch_lock = threading.Lock()
        self._active_requests: int = 0
        self._loading: bool = False
        self._shutting_down: bool = False
        self._shutdown_unload_pending: bool = False
        self._backend_gen: int = 0
        self._active_memory_mode: str = cfg.default_memory_mode
        self._active_vram_budget_gib: Optional[float] = cfg.default_vram_budget_gib
        self._active_model_name: str = ""
        self._last_load_spec: Optional[Dict[str, Any]] = None
        self.init_status: str = "Say-A 준비됨 (상단에서 모델을 로드해 주세요)"

        if cfg.autoload:
            models = self.list_allowed_models()
            if models:
                chosen = models[0]
                fmt = infer_format_from_filename(chosen)
                auto_backend = "audiocpp"
                if self.cfg.allowed_model_dir:
                    cand = (self.cfg.allowed_model_dir / chosen).resolve()
                    if cand.is_dir() and (cand / "fitq_manifest.json").is_file():
                        auto_backend = "say_a_native"
                    elif (cand.is_file() and cand.suffix == ".fitq") or (
                        cand.is_dir() and (cand / "model.fitq").is_file()
                    ):
                        auto_backend = "fitq_drama3"
                try:
                    self.init_status = self.load(
                        device_choices(self.devices)[0],
                        fmt,
                        auto_backend,
                        chosen,
                        cfg.default_memory_mode,
                        cfg.default_family,
                        vram_budget_gib=cfg.default_vram_budget_gib,
                    )
                except Exception as exc:
                    log.warning("Autoload skipped: %s", exc)

    @property
    def backend_generation(self) -> int:
        with self._lifecycle_cond:
            return self._backend_gen

    def _finish_active_request_release(self, *, release_sem: bool) -> None:
        deferred_backend: Optional[BaseTTSBackend] = None
        if release_sem:
            self.sem.release()
        with self._lifecycle_cond:
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                if self._shutdown_unload_pending and not self._loading:
                    self._loading = True
                    self._shutdown_unload_pending = False
                    deferred_backend = self.backend
                    standby = make_backend("dry_run")
                    standby.load("", self.device, self.plan)
                    self.backend = standby
                    self._active_model_name = ""
                    self._backend_gen += 1
                self._lifecycle_cond.notify_all()
        if deferred_backend is not None:
            try:
                deferred_backend.unload()
            except Exception:
                log.exception("Deferred shutdown backend unload failed")
            finally:
                with self._lifecycle_cond:
                    self._loading = False
                    self._lifecycle_cond.notify_all()

    def acquire_backend_lease(
        self,
        timeout: float = 30.0,
        *,
        expected_gen: Optional[int] = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> Optional[Tuple[BaseTTSBackend, int]]:
        """Pin the active backend and acquire a concurrency permit (blocks cleanly during reload/shutdown)."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lifecycle_cond:
            if self._shutting_down:
                return None
            while self._loading:
                if self._shutting_down or (cancel_ev is not None and cancel_ev.is_set()):
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._lifecycle_cond.wait(timeout=min(rem, 0.05) if cancel_ev is not None else rem)
            if self._shutting_down or (cancel_ev is not None and cancel_ev.is_set()):
                return None
            if expected_gen is not None and self._backend_gen != expected_gen:
                raise RuntimeError("Backend generation changed during session")
            self._active_requests += 1
        acquired = False
        while True:
            if self._shutting_down or (cancel_ev is not None and cancel_ev.is_set()):
                break
            rem_sem = deadline - time.monotonic()
            if rem_sem <= 0.0:
                break
            wait_s = min(rem_sem, 0.05)
            if self.sem.acquire(timeout=wait_s):
                acquired = True
                break
        if not acquired:
            self._finish_active_request_release(release_sem=False)
            return None
        abort_none = False
        abort_gen = False
        with self._lifecycle_cond:
            if self._shutting_down or (cancel_ev is not None and cancel_ev.is_set()):
                abort_none = True
            elif expected_gen is not None and self._backend_gen != expected_gen:
                abort_gen = True
            else:
                return (self.backend, self._backend_gen)
        self._finish_active_request_release(release_sem=True)
        if abort_gen:
            raise RuntimeError("Backend generation changed during session")
        return None

    def release_backend_lease(self) -> None:
        self._finish_active_request_release(release_sem=True)

    def pick_device(self, choice_str: str) -> GPUDeviceInfo:
        try:
            idx = int(choice_str.split(":", 1)[0])
            if 0 <= idx < len(self.devices):
                return self.devices[idx]
        except Exception:
            pass
        return self.devices[0]

    def list_allowed_models(self) -> List[str]:
        return discover_models_for_backend("all", self.cfg.allowed_model_dir)

    def list_models_for_backend(self, backend_sel: str) -> List[str]:
        return discover_models_for_backend(backend_sel, self.cfg.allowed_model_dir)

    def list_ref_presets(self) -> Dict[str, Dict[str, str]]:
        """Load curated reference samples from allowed_ref_dir/manifest.json (or *.wav fallback)."""
        presets: Dict[str, Dict[str, str]] = {"(직접 업로드 / 사용 안 함)": {"path": "", "transcript": ""}}
        ref_dir = self.cfg.allowed_ref_dir
        if not ref_dir or not ref_dir.is_dir():
            return presets
        ref_root = ref_dir.resolve()
        manifest = (ref_root / "manifest.json").resolve()
        if manifest.is_relative_to(ref_root) and manifest.is_file():
            try:
                rows = json.loads(manifest.read_text(encoding="utf-8"))
                for row in rows:
                    fname = str(row.get("file", "")).strip()
                    cand = (ref_root / fname).resolve()
                    if fname and cand.is_relative_to(ref_root) and cand.is_file():
                        label = str(row.get("label") or fname)
                        presets[label] = {
                            "path": str(cand),
                            "transcript": str(row.get("transcript", "")),
                        }
                return presets
            except Exception as exc:
                log.warning("Failed reading sample manifest: %s", exc)
        for wav in sorted(ref_root.glob("*.wav")):
            cand = wav.resolve()
            if cand.is_relative_to(ref_root) and cand.is_file():
                presets[wav.stem] = {"path": str(cand), "transcript": ""}
        return presets

    def resolve_model_path(
        self,
        model_name: str,
        *,
        allow_fitq: bool = False,
        allow_fitq2: bool = False,
        require_nonempty: bool = False,
    ) -> str:
        return resolve_model_path_in_dir(
            model_name,
            self.cfg.allowed_model_dir,
            allow_fitq=allow_fitq,
            allow_fitq2=allow_fitq2,
            require_nonempty=require_nonempty,
        )

    GENERIC_MODEL_ALIASES = GENERIC_MODEL_ALIASES
    IRODORI_MODEL_ALIASES = IRODORI_MODEL_ALIASES

    def list_available_models(self) -> List[Dict[str, Any]]:
        """Unified catalog of all switchable models across installed backends."""
        with self._lifecycle_cond:
            cur_be = self.backend.name if self.backend.loaded else ""
            cur_model = self._active_model_name if self.backend.loaded else ""
        return discover_all_models(
            self.cfg.allowed_model_dir,
            active_backend=cur_be,
            active_model=cur_model,
        )

    def resolve_requested_model(self, requested: Optional[str]) -> Optional[Tuple[str, str]]:
        """Resolve an API `model` selector to `(backend_name, model_id)` or None for generic aliases."""
        return _catalog_resolve_requested_model(requested, self.list_available_models())

    def pin_active_generation(self, expected_gen: int, timeout: float = 30.0) -> None:
        """Reserve an active-request slot for `expected_gen` so concurrent model switches cannot unload it."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lifecycle_cond:
            while self._loading:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise RuntimeError("Timed out waiting for model load to complete.")
                self._lifecycle_cond.wait(timeout=rem)
            if self._backend_gen != expected_gen:
                raise RuntimeError("Active model changed concurrently before synthesis started.")
            self._active_requests += 1

    def unpin_active_generation(self) -> None:
        """Release a slot acquired via `pin_active_generation`."""
        with self._lifecycle_cond:
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                self._lifecycle_cond.notify_all()

    def ensure_model_for_request(self, requested: Optional[str]) -> Tuple[str, str, bool, int]:
        """Auto-switch active backend/model when an API request targets a different model.

        Returns `(model_label, backend_name, switched, backend_generation)`.
        """
        try:
            resolved = self.resolve_requested_model(requested)
        except FileNotFoundError:
            with self._lifecycle_cond:
                if self.cfg.allow_dry_run_api and self.backend.name == "dry_run":
                    return ("", self.backend.name, False, self._backend_gen)
            raise
        if resolved is None:
            with self._lifecycle_cond:
                return ("", self.backend.name, False, self._backend_gen)
        target_backend, target_model = resolved
        with self._switch_lock:
            with self._lifecycle_cond:
                if (
                    self.backend.loaded
                    and self.backend.name == target_backend
                    and self._active_model_name == target_model
                ):
                    return (target_model, target_backend, False, self._backend_gen)
            log.info("Auto-switching model for API request: backend=%s model=%s", target_backend, target_model)
            self.reload_with_memory(model_name=target_model, backend_sel=target_backend)
            with self._lifecycle_cond:
                return (target_model, target_backend, True, self._backend_gen)

    def load(
        self,
        dev_str: str,
        model_format: str,
        backend_sel: str,
        model_name: str,
        memory_mode: str = "auto",
        family: str = "auto",
        pin_experts: Optional[bool] = None,
        vram_budget_gib: Optional[float] = None,
    ) -> str:
        if backend_sel not in PERMISSIVE_BACKENDS:
            raise ValueError("허용되지 않은 백엔드입니다.")
        if memory_mode not in MEMORY_MODES:
            raise ValueError("허용되지 않은 메모리 모드입니다.")
        if family not in AUDIOCPP_TTS_FAMILIES:
            raise ValueError("허용되지 않은 TTS 패밀리입니다.")
        eff_budget: Optional[float] = None
        if vram_budget_gib is not None:
            vb_f = float(vram_budget_gib)
            if vb_f < 0.0 or vb_f > 512.0:
                raise ValueError("vram_budget_gib는 0 ~ 512 범위여야 합니다.")
            eff_budget = vb_f if vb_f > 0.0 else None
        if backend_sel == "say_a_native":
            resolved_model = self.resolve_model_path(model_name, allow_fitq2=True, require_nonempty=True)
        elif backend_sel == "audiocpp":
            resolved_model = self.resolve_model_path(model_name, allow_fitq=False)
        elif backend_sel == "fitq_drama3":
            resolved_model = self.resolve_model_path(model_name, allow_fitq=True, require_nonempty=True)
        elif backend_sel == "irodori_native":
            clean_name = (model_name or "").strip()
            if not clean_name or clean_name in self.APPROVED_IRODORI_HF_REPOS:
                resolved_model = clean_name
            elif self.cfg.allowed_model_dir:
                model_root = self.cfg.allowed_model_dir.resolve()
                cand = (model_root / clean_name).resolve()
                if not (cand.is_relative_to(model_root) and cand.is_file() and cand.suffix in (".safetensors", ".pt")):
                    raise ValueError(
                        "허용된 모델 디렉터리 내의 Irodori 체크포인트(.safetensors/.pt) 또는 승인된 공식 모델만 선택할 수 있습니다."
                    )
                resolved_model = str(cand)
            else:
                raise ValueError("허용되지 않은 Irodori 모델 경로입니다.")
        else:
            resolved_model = ""

        # Mark `_loading = True` BEFORE draining active requests so new arrivals cannot starve reload.
        deadline = time.monotonic() + 30.0
        with self._lifecycle_cond:
            if self._shutting_down:
                raise RuntimeError("서버가 종료 중입니다.")
            while self._loading:
                if self._shutting_down:
                    raise RuntimeError("서버가 종료 중입니다.")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise RuntimeError("다른 모델 로드가 이미 진행 중입니다.")
                self._lifecycle_cond.wait(timeout=rem)
            if self._shutting_down:
                raise RuntimeError("서버가 종료 중입니다.")
            self._loading = True
            try:
                while self._active_requests > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise RuntimeError("다른 생성 작업이 진행 중입니다. 잠시 후 다시 로드해 주세요.")
                    self._lifecycle_cond.wait(timeout=rem)
            except BaseException:
                self._loading = False
                self._lifecycle_cond.notify_all()
                raise

        try:
            old_backend = self.backend
            standby = make_backend("dry_run")
            standby.load("", self.device, self.plan)
            # Clear active model metadata atomically when entering dry_run standby (P1-17).
            self.backend = standby
            self._active_model_name = ""
            self._backend_gen += 1
            try:
                old_backend.unload()
            except Exception:
                log.exception("Previous backend unload failed during reload")

            new_device = self.pick_device(dev_str)
            new_plan = build_runtime_plan(
                new_device,
                model_format,
                backend_sel,
                vram_cap_gib=eff_budget,
                memory_mode=memory_mode,
            )
            candidate = make_backend(new_plan.backend)
            extra_cfg: Dict[str, Any] = {
                "endpoint": self.cfg.upstream_url,
                "gptsovits_url": self.cfg.gptsovits_url,
                "audiocpp_bin": self.cfg.audiocpp_bin,
                "allowed_model_root": str(self.cfg.allowed_model_dir.resolve()) if self.cfg.allowed_model_dir else "",
                "family": family,
                "cpu_expert_layers": new_plan.est_cpu_expert_layers,
                "moe_disk_experts": new_plan.moe_disk_experts,
                "moe_disk_cache_slots": new_plan.moe_disk_cache_slots,
                "moe_pin_experts": new_plan.moe_pin_experts,
                "fp32_safe_mode": new_plan.fp32_safe_mode,
                "cpu_threads": new_plan.cpu_threads,
            }
            if eff_budget is not None:
                extra_cfg["vram_budget_gib"] = eff_budget
            elif memory_mode == "vram_save" and new_device.backend != "cpu" and new_plan.vram_gib > 0.0:
                extra_cfg["vram_budget_gib"] = float(new_plan.vram_gib)
            if pin_experts is not None:
                extra_cfg["pin_experts"] = bool(pin_experts)
            try:
                msg = candidate.load(
                    model_path=resolved_model,
                    device=new_device,
                    plan=new_plan,
                    extra=extra_cfg,
                )
            except BaseException:
                try:
                    candidate.unload()
                except Exception:
                    pass
                raise
            commit_aborted = False
            with self._lifecycle_cond:
                if self._shutting_down or self._shutdown_unload_pending:
                    commit_aborted = True
                else:
                    self.device = new_device
                    self.plan = new_plan
                    self.backend = candidate
                    self._active_memory_mode = memory_mode
                    self._active_vram_budget_gib = eff_budget
                    self._active_model_name = (model_name or "").strip()
                    self._last_load_spec = {
                        "dev_str": dev_str,
                        "model_format": model_format,
                        "backend_sel": backend_sel,
                        "model_name": (model_name or "").strip(),
                        "memory_mode": memory_mode,
                        "family": family,
                        "pin_experts": pin_experts,
                        "vram_budget_gib": eff_budget,
                    }
                    self._backend_gen += 1
            if commit_aborted:
                try:
                    candidate.unload()
                except Exception:
                    log.exception("Aborted backend unload failed during shutdown")
                raise RuntimeError("서버가 종료 중입니다.")
            return msg
        finally:
            self._release_loading_and_drain_shutdown()

    def unload(self, timeout: float = 30.0) -> str:
        """Drain active requests exclusively, unload active backend, and return to dry_run standby."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lifecycle_cond:
            while self._loading:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise RuntimeError("모델 로드가 진행 중입니다. 완료 후 언로드해 주세요.")
                self._lifecycle_cond.wait(timeout=rem)
            self._loading = True
            try:
                while self._active_requests > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise RuntimeError("다른 생성 작업이 진행 중입니다. 중지 후 언로드해 주세요.")
                    self._lifecycle_cond.wait(timeout=rem)
            except BaseException:
                self._loading = False
                self._lifecycle_cond.notify_all()
                raise

        try:
            old_backend = self.backend
            standby = make_backend("dry_run")
            standby.load("", self.device, self.plan)
            self.backend = standby
            self._active_model_name = ""
            self._backend_gen += 1
            try:
                old_backend.unload()
            except Exception:
                log.exception("Backend unload failed")
            return "모델 언로드 완료 (GPU VRAM 해제됨)"
        finally:
            with self._lifecycle_cond:
                self._loading = False
                self._lifecycle_cond.notify_all()

    def shutdown(self, timeout: float = 10.0) -> None:
        """Graceful server shutdown: block new leases, drain active requests, or defer unload to last lease release (P1-20)."""
        with self._lifecycle_cond:
            self._shutting_down = True
            self._lifecycle_cond.notify_all()
        try:
            self.unload(timeout=timeout)
        except Exception:
            deferred_now: Optional[BaseTTSBackend] = None
            with self._lifecycle_cond:
                if self._active_requests == 0 and not self._loading:
                    self._loading = True
                    self._shutdown_unload_pending = False
                    deferred_now = self.backend
                    standby = make_backend("dry_run")
                    standby.load("", self.device, self.plan)
                    self.backend = standby
                    self._active_model_name = ""
                    self._backend_gen += 1
                else:
                    self._shutdown_unload_pending = True
            if deferred_now is not None:
                try:
                    deferred_now.unload()
                except Exception:
                    log.exception("Shutdown backend unload failed")
                finally:
                    with self._lifecycle_cond:
                        self._loading = False
                        self._lifecycle_cond.notify_all()
            else:
                log.warning(
                    "Graceful drain timed out during shutdown; scheduled deferred backend unload upon last lease release",
                    exc_info=True,
                )

    def _release_loading_and_drain_shutdown(self) -> None:
        """Release `_loading` and execute deferred shutdown unload if pending and idle (P1-20)."""
        deferred: Optional[BaseTTSBackend] = None
        with self._lifecycle_cond:
            if self._shutdown_unload_pending and self._active_requests == 0:
                self._shutdown_unload_pending = False
                deferred = self.backend
                standby = make_backend("dry_run")
                standby.load("", self.device, self.plan)
                self.backend = standby
                self._active_model_name = ""
                self._backend_gen += 1
            else:
                self._loading = False
                self._lifecycle_cond.notify_all()
        if deferred is not None:
            try:
                deferred.unload()
            except Exception:
                log.exception("Deferred shutdown unload failed after exclusive op exit")
            finally:
                with self._lifecycle_cond:
                    self._loading = False
                    self._lifecycle_cond.notify_all()

    def clear_caches(
        self,
        *,
        clear_prefix: bool = True,
        clear_refs: bool = True,
        release_runner: bool = True,
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        """Drain active requests exclusively and reclaim transient backend caches without unloading weights."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lifecycle_cond:
            if self._shutting_down:
                raise RuntimeError("서버가 종료 중입니다.")
            while self._loading:
                if self._shutting_down:
                    raise RuntimeError("서버가 종료 중입니다.")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise RuntimeError("모델 로드/언로드가 진행 중입니다.")
                self._lifecycle_cond.wait(timeout=rem)
            if self._shutting_down:
                raise RuntimeError("서버가 종료 중입니다.")
            self._loading = True
            try:
                while self._active_requests > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise RuntimeError("다른 생성 작업이 진행 중입니다. 완료 후 캐시를 정리해 주세요.")
                    self._lifecycle_cond.wait(timeout=rem)
            except BaseException:
                self._loading = False
                self._lifecycle_cond.notify_all()
                raise

        try:
            res = self.backend.clear_caches(
                clear_prefix=bool(clear_prefix),
                clear_refs=bool(clear_refs),
                release_runner=bool(release_runner),
            )
            return dict(res or {"cleared": False})
        finally:
            self._release_loading_and_drain_shutdown()

    def reload_with_memory(
        self,
        *,
        memory_mode: Optional[str] = None,
        vram_budget_gib: Optional[float] = None,
        clear_vram_budget: bool = False,
        model_name: Optional[str] = None,
        dev_str: Optional[str] = None,
        backend_sel: Optional[str] = None,
        family: Optional[str] = None,
        pin_experts: Optional[bool] = None,
    ) -> str:
        """Reload current (or last-loaded / explicitly specified) model with updated memory settings."""
        spec = dict(self._last_load_spec) if self._last_load_spec is not None else {}
        eff_model = (model_name if model_name is not None else spec.get("model_name", "")).strip()
        if not eff_model:
            models = self.list_allowed_models()
            if models:
                eff_model = models[0]
        if not eff_model and (backend_sel or spec.get("backend_sel")) not in ("dry_run", "irodori_native"):
            raise ValueError("리로드할 모델이 지정되지 않았습니다 (먼저 모델을 로드하거나 model_name을 지정하세요).")

        eff_dev = dev_str or spec.get("dev_str") or device_choices(self.devices)[0]
        eff_backend = backend_sel or spec.get("backend_sel") or "fitq_drama3"
        if not spec.get("backend_sel") and backend_sel is None and eff_model:
            if eff_model.endswith(".gguf"):
                eff_backend = "audiocpp"
        eff_fmt = (
            infer_format_from_filename(eff_model)
            if eff_model
            else (spec.get("model_format") or "fitq_3p63bpw")
        )
        eff_mode = memory_mode if memory_mode is not None else spec.get("memory_mode", self.cfg.default_memory_mode)
        eff_fam = family if family is not None else spec.get("family", self.cfg.default_family)
        eff_pin = pin_experts if pin_experts is not None else spec.get("pin_experts")
        if clear_vram_budget or (memory_mode is not None and vram_budget_gib is None):
            eff_budget: Optional[float] = None
        elif vram_budget_gib is not None:
            eff_budget = float(vram_budget_gib) if float(vram_budget_gib) > 0.0 else None
        else:
            eff_budget = spec.get("vram_budget_gib", self.cfg.default_vram_budget_gib)

        return self.load(
            eff_dev,
            eff_fmt,
            eff_backend,
            eff_model,
            eff_mode,
            eff_fam,
            pin_experts=eff_pin,
            vram_budget_gib=eff_budget,
        )

    def memory_status(self) -> Dict[str, Any]:
        """Return live memory telemetry without eagerly importing torch on standby/CPU servers."""
        tot_ram, avail_ram = get_system_ram_gib()
        with self._lifecycle_cond:
            backend = self.backend
            active_reqs = int(self._active_requests)
            loading = bool(self._loading)
            gen = int(self._backend_gen)
            dev = self.device
            plan = self.plan
            mem_mode = self._active_memory_mode
            vram_cap = self._active_vram_budget_gib
            model_name = self._active_model_name
            last_spec = dict(self._last_load_spec) if self._last_load_spec is not None else None

        be_mem: Dict[str, Any] = {}
        try:
            be_mem = dict(backend.memory_info() or {})
        except Exception as exc:
            log.warning("Backend memory_info failed: %s", exc)

        vram_info = be_mem.get("vram")
        if vram_info is None and "torch" in sys.modules:
            try:
                torch = sys.modules["torch"]
                if callable(getattr(getattr(torch, "cuda", None), "is_available", None)) and torch.cuda.is_available():
                    idx = dev.index if (dev and dev.backend in ("cuda", "rocm") and 0 <= dev.index < torch.cuda.device_count()) else 0
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    alloc_b = int(torch.cuda.memory_allocated(idx))
                    res_b = int(torch.cuda.memory_reserved(idx))
                    gib = float(1024 ** 3)
                    vram_info = {
                        "total_gib": round(float(total_b) / gib, 3),
                        "free_gib": round(float(free_b) / gib, 3),
                        "allocated_gib": round(float(alloc_b) / gib, 3),
                        "reserved_gib": round(float(res_b) / gib, 3),
                    }
            except Exception:
                vram_info = None

        return {
            "loaded": bool(backend.loaded and backend.name != "dry_run"),
            "backend": backend.name,
            "model_name": model_name,
            "device": plan.device_label,
            "preset": plan.preset,
            "memory_mode": mem_mode,
            "vram_budget_gib": vram_cap,
            "effective_plan_vram_gib": round(float(plan.vram_gib), 2),
            "active_requests": active_reqs,
            "loading": loading,
            "backend_generation": gen,
            "can_reload_last": bool(last_spec is not None or self.list_allowed_models()),
            "host_ram": {
                "total_gib": round(float(tot_ram), 2),
                "available_gib": round(float(avail_ram), 2),
            },
            "vram": vram_info,
            "placement": be_mem.get("placement"),
            "dac_state": be_mem.get("dac_state"),
            "caches": be_mem.get("caches"),
        }
