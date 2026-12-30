"""Multi-family audio.cpp backend adapter (CUDA / Vulkan / ROCm / Metal / CPU; upstream audio.cpp is Apache-2.0).
Supports:
  1. Persistent loopback `audiocpp_server` child process when available alongside `audiocpp_cli`:
     - ZERO model reload between requests (keeps GGUF hot in VRAM/RAM/SSD cache)
     - TRUE live SSE audio streaming (`POST /v1/tasks/stream` with `stream_format="sse"`)
  2. Automatic graceful fallback to `audiocpp_cli` subprocess if `audiocpp_server` is absent.
Supports Fish Drama 3, Irodori-TTS, CosyVoice 3, Chatterbox, Qwen3-TTS, F5-TTS, IndexTTS 2, Kokoro, and more.
"""
from __future__ import annotations

import atexit
import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from ..audio import SAMPLE_RATE, encode_wav_bytes, load_audio_44k_mono, read_wav_bytes
from ..hardware import GPUDeviceInfo, RuntimePlan
from .base import BaseTTSBackend, SynthesisRequest, SynthesisResult

DEFAULT_AUDIOCPP_BIN = os.environ.get("SAY_A_AUDIOCPP_BIN") or os.environ.get("AUDIOCPP_BIN", "")
DEFAULT_CUDA_LIB = os.environ.get("SAY_A_CUDA_LIB_DIR") or os.environ.get("DRAMA3_CUDA_LIB_DIR", "")

AUDIOCPP_TTS_FAMILIES = (
    "auto",
    "fish_drama3",
    "irodori_tts",
    "cosyvoice3",
    "chatterbox",
    "chatterbox_turbo",
    "qwen3_tts",
    "f5_tts",
    "index_tts2",
    "kokoro_tts",
    "moss_tts_local",
    "zipvoice",
)


def infer_family_from_filename(filename: str) -> str:
    low = os.path.basename(filename or "").lower()
    mapping = (
        ("drama3", "fish_drama3"),
        ("drama_3", "fish_drama3"),
        ("irodori", "irodori_tts"),
        ("cosyvoice", "cosyvoice3"),
        ("chatterbox_turbo", "chatterbox_turbo"),
        ("chatterbox", "chatterbox"),
        ("qwen3_tts", "qwen3_tts"),
        ("qwen3", "qwen3_tts"),
        ("f5_tts", "f5_tts"),
        ("index_tts", "index_tts2"),
        ("indextts", "index_tts2"),
        ("kokoro", "kokoro_tts"),
        ("moss_tts", "moss_tts_local"),
        ("zipvoice", "zipvoice"),
    )
    for needle, fam in mapping:
        if needle in low:
            return fam
    return "fish_drama3"


def _find_server_binary(cli_bin: str, explicit: str = "") -> str:
    if explicit and os.path.isfile(explicit):
        return explicit
    env_srv = os.environ.get("SAY_A_AUDIOCPP_SERVER_BIN", "")
    if env_srv and os.path.isfile(env_srv):
        return env_srv
    if cli_bin and os.path.isfile(cli_bin):
        p = Path(cli_bin).resolve()
        if p.name.lower().startswith("audiocpp_server"):
            return str(p)
        parent = p.parent
        for name in ("audiocpp_server.exe", "audiocpp_server"):
            cand = parent / name
            if cand.is_file():
                return str(cand)
    return shutil.which("audiocpp_server") or shutil.which("audiocpp_server.exe") or ""


def _build_runtime_env(bin_path: str) -> Dict[str, str]:
    env = os.environ.copy()
    lib_dirs: List[str] = []
    dyn_cuda = os.environ.get("SAY_A_CUDA_LIB_DIR") or os.environ.get("DRAMA3_CUDA_LIB_DIR") or DEFAULT_CUDA_LIB
    if dyn_cuda:
        for seg in dyn_cuda.split(os.pathsep):
            if seg and os.path.isdir(seg):
                lib_dirs.append(seg)
    if os.name != "nt" and bin_path and os.path.isfile(bin_path):
        lib_dirs.append(str(Path(bin_path).resolve().parent))
    if lib_dirs and os.name != "nt":
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    return env


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _decode_audio_chunk(raw: bytes, fallback_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    if raw[:4] == b"RIFF":
        return read_wav_bytes(raw)
    usable = len(raw) - (len(raw) % 2)
    arr = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32767.0
    return arr, fallback_sr


class AudioCppBackend(BaseTTSBackend):
    name = "audiocpp"
    license_tag = "CC-BY-NC-SA-4.0 (audio.cpp upstream: Apache-2.0)"

    def __init__(self) -> None:
        super().__init__()
        self.cli_bin: str = ""
        self.server_bin: str = ""
        self.gguf_path: str = ""
        self.family: str = "fish_drama3"
        self.backend_flag: str = "cuda"
        self.device_index: int = 0
        self.device_name: str = ""
        self.cuda_perf: bool = True
        self.cpu_expert_layers: int = 0
        self.moe_disk_experts: bool = False
        self.moe_disk_cache_slots: int = 32
        self.moe_pin_experts: bool = True
        self.fp32_safe_mode: bool = False
        self.cpu_threads: int = 4
        self._srv_proc: Optional[subprocess.Popen] = None
        self._srv_url: str = ""
        self._srv_cfg_path: str = ""
        atexit.register(self._stop_server)

    def _stop_server(self) -> None:
        proc = self._srv_proc
        self._srv_proc = None
        self._srv_url = ""
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._srv_cfg_path and os.path.exists(self._srv_cfg_path):
            try:
                os.remove(self._srv_cfg_path)
            except OSError:
                pass
        self._srv_cfg_path = ""

    def unload(self) -> None:
        self._stop_server()
        super().unload()

    def _session_options_dict(self) -> Dict[str, object]:
        opts: Dict[str, object] = {}
        if self.family == "irodori_tts":
            # NVIDIA Vulkan drivers exhibit NVVM shader artifacts on Semantic-DACVAE, whereas
            # AMD RDNA Vulkan (e.g. Radeon 680M) matches CPU F32 at corr=0.99999983 while running 3x faster.
            is_nvidia_vulkan = self.backend_flag == "vulkan" and "nvidia" in (self.device_name or "").lower()
            if is_nvidia_vulkan or (self.fp32_safe_mode and self.backend_flag != "cpu"):
                opts["irodori_tts.codec_backend"] = "cpu"
            return opts
        if self.family != "fish_drama3":
            return opts
        opts["fish_drama3.codec_backend"] = "same"
        opts["fish_drama3.codec_async_decode"] = True
        if self.backend_flag == "vulkan" or (self.fp32_safe_mode and self.backend_flag != "cpu"):
            opts["fish_drama3.codec_encoder_f32_accumulation"] = True
        if self.cuda_perf and self.backend_flag == "cuda":
            opts["fish_drama3.perf_mode"] = "cuda_perf"
        # Shared MoE runtime options in upstream moe_options.cpp (no fish_drama3. prefix)
        if self.moe_disk_experts:
            opts["moe_disk_experts"] = True
            opts["moe_expert_cache_size"] = int(self.moe_disk_cache_slots)
            opts["moe_pin_experts"] = bool(self.moe_pin_experts)
        elif self.cpu_expert_layers > 0 and self.backend_flag != "cpu":
            opts["moe_cpu_expert_layers"] = int(self.cpu_expert_layers)
        return opts

    def build_server_config(self, port: int) -> Dict[str, object]:
        default_req_opts: Dict[str, object] = {}
        if self.family == "irodori_tts":
            if "-mf" in os.path.basename(self.gguf_path or "").lower():
                default_req_opts["num_inference_steps"] = 4
        else:
            default_req_opts["max_tokens"] = 500
        model_entry: Dict[str, object] = {
            "id": "say-a-active",
            "family": self.family,
            "path": self.gguf_path,
            "task": "tts",
            "mode": "streaming",
        }
        if default_req_opts:
            model_entry["default_request_options"] = default_req_opts
        sess = self._session_options_dict()
        if sess:
            model_entry["session_options"] = sess
        return {
            "host": "127.0.0.1",
            "port": port,
            "backend": self.backend_flag,
            "device": int(self.device_index),
            "threads": int(self.cpu_threads),
            "lazy_load": True,
            "max_loaded_models": 1,
            "idle_unload_ms": 600000,
            "ui": False,
            "models": [model_entry],
        }

    def _start_server_if_available(self) -> bool:
        self._stop_server()
        if not self.server_bin or not os.path.isfile(self.server_bin) or not self.gguf_path or not os.path.isfile(self.gguf_path):
            return False
        port = _pick_free_loopback_port()
        cfg = self.build_server_config(port)
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(cfg, tf, ensure_ascii=False, indent=2)
            self._srv_cfg_path = tf.name

        env = _build_runtime_env(self.server_bin)
        err_log_path = ""
        try:
            with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as ef:
                err_log_path = ef.name
            with open(err_log_path, "wb") as err_f:
                proc = subprocess.Popen(
                    [self.server_bin, "--config", self._srv_cfg_path],
                    stdout=subprocess.DEVNULL,
                    stderr=err_f,
                    env=env,
                )
        except Exception:
            if err_log_path and os.path.exists(err_log_path):
                os.remove(err_log_path)
            self._stop_server()
            return False

        self._srv_proc = proc
        url = f"http://127.0.0.1:{port}"
        started = False
        try:
            for _ in range(60):
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1.0) as resp:
                        if resp.status == 200:
                            self._srv_url = url
                            started = True
                            break
                except Exception:
                    time.sleep(0.15)
            if not started:
                detail = ""
                if err_log_path and os.path.exists(err_log_path):
                    try:
                        detail = Path(err_log_path).read_text(encoding="utf-8", errors="replace")[-600:].strip()
                    except Exception:
                        pass
                if detail:
                    import logging
                    logging.getLogger("say_a").warning("audiocpp_server startup failed: %s", detail)
                self._stop_server()
            return started
        finally:
            if err_log_path and os.path.exists(err_log_path):
                try:
                    os.remove(err_log_path)
                except OSError:
                    pass

    def load(self, model_path: str, device: GPUDeviceInfo, plan: RuntimePlan, extra: Optional[dict] = None) -> str:
        self._stop_server()
        super().load(model_path, device, plan, extra)
        extra = extra or {}
        self.cli_bin = (
            extra.get("audiocpp_bin")
            or (DEFAULT_AUDIOCPP_BIN if os.path.isfile(DEFAULT_AUDIOCPP_BIN) else "")
            or (shutil.which("audiocpp_cli") or shutil.which("audiocpp_cli.exe") or "")
        )
        self.server_bin = _find_server_binary(self.cli_bin, str(extra.get("audiocpp_server_bin") or ""))
        self.backend_flag = device.backend if device.backend in ("cuda", "vulkan", "rocm", "metal", "cpu") else "cuda"
        self.device_index = device.index
        self.device_name = device.name or ""
        self.cuda_perf = bool(extra.get("cuda_perf", self.backend_flag == "cuda"))
        self.cpu_expert_layers = int(extra.get("cpu_expert_layers", plan.est_cpu_expert_layers))
        self.moe_disk_experts = bool(extra.get("moe_disk_experts", plan.moe_disk_experts))
        self.moe_disk_cache_slots = int(extra.get("moe_disk_cache_slots", plan.moe_disk_cache_slots))
        self.moe_pin_experts = bool(extra.get("moe_pin_experts", plan.moe_pin_experts))
        self.fp32_safe_mode = bool(extra.get("fp32_safe_mode", plan.fp32_safe_mode))
        self.cpu_threads = int(extra.get("cpu_threads", plan.cpu_threads))

        p = Path(model_path) if model_path else Path("")
        if p.is_file() and p.suffix == ".gguf":
            self.gguf_path = str(p)
        elif p.is_dir():
            ggufs = sorted(p.glob("*.gguf"))
            self.gguf_path = str(ggufs[0]) if ggufs else ""
        else:
            self.gguf_path = ""

        req_family = str(extra.get("family", "auto")).strip() or "auto"
        self.family = infer_family_from_filename(self.gguf_path) if req_family == "auto" else req_family

        live_srv = False
        if bool(extra.get("enable_live_server", True)):
            live_srv = self._start_server_if_available()

        mode_tag = (
            f"SSD캐시({self.moe_disk_cache_slots}슬롯)"
            if (self.family == "fish_drama3" and self.moe_disk_experts)
            else (
                f"CPU전용({self.cpu_threads}T)"
                if self.backend_flag == "cpu"
                else (f"CPU오프로드({self.cpu_expert_layers}층)" if self.cpu_expert_layers > 0 else "풀VRAM")
            )
        )
        stream_tag = "실시간 SSE 서버 상주" if live_srv else "CLI 모드"
        return f"[Say-A · audio.cpp/{self.backend_flag} · {self.family}] 준비 완료 · {mode_tag} · {stream_tag} · GGUF={os.path.basename(self.gguf_path) or '미지정'}"

    def _normalize_ref(self, req: SynthesisRequest) -> Tuple[SynthesisRequest, Optional[str]]:
        for r in req.references:
            if r.audio_path and os.path.isfile(r.audio_path) and not r.audio_path.lower().endswith(".wav"):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rtmp:
                    rtmp.write(encode_wav_bytes(load_audio_44k_mono(r.audio_path), SAMPLE_RATE))
                    temp_ref_wav = rtmp.name
                norm_refs = [replace(x, audio_path=temp_ref_wav if x is r else x.audio_path) for x in req.references]
                return replace(req, references=norm_refs), temp_ref_wav
        return req, None

    def build_task_request_body(self, req: SynthesisRequest, stream_sse: bool) -> Dict[str, object]:
        if self.family == "irodori_tts":
            opts: Dict[str, str] = {}
            if "-mf" in os.path.basename(self.gguf_path or "").lower():
                opts["num_inference_steps"] = "4"
            task_req: Dict[str, object] = {
                "text": req.script,
                "seed": int(req.seed),
            }
            if opts:
                task_req["options"] = opts
            for r in req.references:
                if r.audio_path and os.path.isfile(r.audio_path):
                    task_req["voice_ref"] = os.path.abspath(r.audio_path)
                    break
        else:
            opts = {
                "temperature": str(req.temperature),
                "top_p": str(req.top_p),
                "top_k": str(req.top_k),
            }
            task_req = {
                "text": req.script,
                "max_tokens": int(req.max_new_tokens),
                "seed": int(req.seed),
                "options": opts,
            }
            valid_refs = [r for r in req.references if r.audio_path and os.path.isfile(r.audio_path)]
            if len(valid_refs) >= 2 and self.family == "fish_drama3":
                ref_list = []
                for r in valid_refs:
                    tr = r.transcript.strip() or "..."
                    if not tr.startswith("<|speaker:"):
                        tr = f"<|speaker:{int(r.speaker_id)}|> {tr}"
                    ref_list.append({"text": tr, "audio_path": os.path.abspath(r.audio_path)})
                opts["references"] = json.dumps(ref_list, ensure_ascii=False)
            elif len(valid_refs) == 1:
                r = valid_refs[0]
                task_req["voice_ref"] = os.path.abspath(r.audio_path)
                if r.transcript.strip():
                    opts["reference_text"] = r.transcript.strip()
        body: Dict[str, object] = {"model": "say-a-active", "request": task_req}
        if stream_sse:
            body["stream_format"] = "sse"
        return body

    def build_command(self, req: SynthesisRequest, out_wav: str) -> List[str]:
        cmd: List[str] = [
            self.cli_bin,
            "--task", "tts",
            "--family", self.family,
            "--backend", self.backend_flag,
            "--device", str(self.device_index),
            "--mode", "streaming" if req.stream else "offline",
            "--model", self.gguf_path,
            "--text", req.script,
            "--seed", str(req.seed),
            "--out", out_wav,
        ]
        if self.family == "irodori_tts":
            if "-mf" in os.path.basename(self.gguf_path or "").lower():
                cmd += ["--num-inference-steps", "4"]
        else:
            cmd += [
                "--max-tokens", str(req.max_new_tokens),
                "--request-option", f"temperature={req.temperature}",
                "--request-option", f"top_p={req.top_p}",
                "--request-option", f"top_k={req.top_k}",
            ]
        if (self.backend_flag == "cpu" or self.cpu_expert_layers > 0) and self.cpu_threads > 0:
            cmd += ["--threads", str(self.cpu_threads)]
        for k, v in self._session_options_dict().items():
            val = "true" if v is True else ("false" if v is False else str(v))
            cmd += ["--session-option", f"{k}={val}"]
        valid_refs = [r for r in req.references if r.audio_path and os.path.isfile(r.audio_path)]
        if len(valid_refs) >= 2 and self.family == "fish_drama3":
            ref_list = []
            for r in valid_refs:
                tr = r.transcript.strip() or "..."
                if not tr.startswith("<|speaker:"):
                    tr = f"<|speaker:{int(r.speaker_id)}|> {tr}"
                ref_list.append({"text": tr, "audio_path": os.path.abspath(r.audio_path)})
            cmd += ["--request-option", f"references={json.dumps(ref_list, ensure_ascii=False)}"]
        elif len(valid_refs) == 1:
            r = valid_refs[0]
            cmd += ["--voice-ref", r.audio_path]
            if self.family != "irodori_tts" and r.transcript.strip():
                cmd += ["--request-option", f"reference_text={r.transcript.strip()}"]
        return cmd

    def _server_alive(self) -> bool:
        return bool(self._srv_url and self._srv_proc is not None and self._srv_proc.poll() is None)

    def synthesize_stream(self, req: SynthesisRequest) -> Iterator[Tuple[int, np.ndarray, Dict[str, object]]]:
        if not self._server_alive():
            yield from super().synthesize_stream(req)
            return

        norm_req, temp_ref_wav = self._normalize_ref(req)
        body = json.dumps(self.build_task_request_body(norm_req, stream_sse=True), ensure_ascii=False).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self._srv_url}/v1/tasks/stream",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        t0 = time.perf_counter()
        ttfa_s: Optional[float] = None
        total_samples = 0
        sr_seen = SAMPLE_RATE
        chunk_idx = 0
        timeout_s = 900 if (self.moe_disk_experts or self.backend_flag == "cpu") else 300
        try:
            with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("type") == "error":
                        raise RuntimeError(f"audiocpp_server 스트리밍 오류: {ev}")
                    if ev.get("type") == "task.stream.event":
                        b64 = (ev.get("event") or {}).get("audio")
                        if not b64:
                            continue
                        chunk, sr_seen = _decode_audio_chunk(base64.b64decode(b64), sr_seen)
                        if len(chunk) == 0:
                            continue
                        now = time.perf_counter()
                        if ttfa_s is None:
                            ttfa_s = round(now - t0, 2)
                        total_samples += len(chunk)
                        dur = total_samples / float(sr_seen)
                        elapsed = max(now - t0, 1e-6)
                        yield sr_seen, chunk, {
                            "chunk_idx": chunk_idx,
                            "ttfa_s": ttfa_s,
                            "duration_s": round(dur, 2),
                            "rt_mult": round(dur / elapsed, 2),
                            "backend": f"audiocpp-live({self.family}/{self.backend_flag})",
                            "live_stream": True,
                        }
                        chunk_idx += 1
        finally:
            if temp_ref_wav and os.path.exists(temp_ref_wav):
                os.remove(temp_ref_wav)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._server_alive():
            t0 = time.perf_counter()
            chunks: List[np.ndarray] = []
            sr = SAMPLE_RATE
            ttfa_s: Optional[float] = None
            for chunk_sr, ch, meta in self.synthesize_stream(req):
                sr = chunk_sr
                if ttfa_s is None:
                    ttfa_s = meta.get("ttfa_s")  # type: ignore[assignment]
                chunks.append(ch)
            if chunks:
                audio = np.concatenate(chunks)
                elapsed = time.perf_counter() - t0
                dur = len(audio) / float(sr)
                rtf = elapsed / max(dur, 1e-6)
                return SynthesisResult(
                    sample_rate=sr, audio=audio,
                    duration_sec=round(dur, 2), elapsed_sec=round(elapsed, 2),
                    rtf=round(rtf, 3), rt_mult=round(1.0 / max(rtf, 1e-6), 2),
                    backend_used=f"audiocpp-server({self.family}/{self.backend_flag})",
                    telemetry={"gguf": os.path.basename(self.gguf_path), "ttfa_s": ttfa_s, "live_server": True},
                )

        if not self.cli_bin or not os.path.isfile(self.cli_bin) or Path(self.cli_bin).name.lower().startswith("audiocpp_server"):
            raise RuntimeError(
                f"audiocpp_server가 실행 중이 아니며 fallback audiocpp_cli도 없습니다: {self.cli_bin} "
                "(CUDA 12 라이브러리 경로 SAY_A_CUDA_LIB_DIR 및 모델 경로를 확인하세요)"
            )
        if not self.gguf_path or not os.path.isfile(self.gguf_path):
            raise RuntimeError(f"GGUF 모델 파일을 찾을 수 없습니다: {self.model_path}")

        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            out_wav = tmp.name

        norm_req, temp_ref_wav = self._normalize_ref(req)
        env = _build_runtime_env(self.cli_bin)

        cmd = self.build_command(norm_req, out_wav)
        timeout_s = 900 if (self.moe_disk_experts or self.backend_flag == "cpu") else 300
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout_s, env=env,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"audiocpp_cli 실패 (exit {proc.returncode}): {(proc.stderr or '')[-800:]}")
            with open(out_wav, "rb") as f:
                audio, sr = read_wav_bytes(f.read())
        finally:
            if os.path.exists(out_wav):
                os.remove(out_wav)
            if temp_ref_wav and os.path.exists(temp_ref_wav):
                os.remove(temp_ref_wav)

        elapsed = time.perf_counter() - t0
        dur = len(audio) / float(sr)
        rtf = elapsed / max(dur, 1e-6)
        return SynthesisResult(
            sample_rate=sr, audio=audio,
            duration_sec=round(dur, 2), elapsed_sec=round(elapsed, 2),
            rtf=round(rtf, 3), rt_mult=round(1.0 / max(rtf, 1e-6), 2),
            backend_used=f"audiocpp({self.family}/{self.backend_flag})",
            telemetry={"gguf": os.path.basename(self.gguf_path), "family": self.family, "backend": self.backend_flag},
        )
