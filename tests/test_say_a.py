"""Automated unit, multi-family CLI contract, GPT-SoVITS contract, streaming API, security,
portability, and AST orphan-code audit for Say-A (`say_a`).
"""
import ast
import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from say_a.app import ServerConfig, create_server, validate_bind_policy
from say_a.audio import encode_wav_bytes, make_streaming_wav_header, read_wav_bytes
from say_a.backends import (
    AudioCppBackend,
    GPTSoVITSHttpBackend,
    SpeakerRef,
    SynthesisRequest,
    infer_family_from_filename,
)
from say_a.hardware import GPUDeviceInfo, build_runtime_plan, detect_gpus, infer_format_from_filename


def test_hardware_planner():
    devs = detect_gpus()
    assert len(devs) >= 1 and any(d.backend == "cpu" for d in devs), "CPU fallback must always be exposed"
    cases = [
        (GPUDeviceInfo(0, "nvidia", "cuda", "RTX 3090 24GB", 24.0, "8.6"), "gguf_q3_k", "Full VRAM", 0),
        (GPUDeviceInfo(0, "nvidia", "cuda", "RTX 3090 24GB", 24.0, "8.6"), "gguf_q4_k", "Hybrid Offload", 5),
        (GPUDeviceInfo(0, "amd", "vulkan", "Radeon RX 7600 8GB", 8.0, "vulkan", True), "gguf_q3_k", "Low VRAM", 40),
        (GPUDeviceInfo(0, "nvidia", "cuda", "80GB CUDA GPU", 79.3, "8.0"), "gguf_q8_0", "Full VRAM", 0),
        (GPUDeviceInfo(0, "cpu", "cpu", "CPU Only", 0.0, "cpu", True), "gguf_q2k_mix", "CPU Only", 0),
    ]
    for dev, fmt, exp_preset, min_cpu_layers in cases:
        plan = build_runtime_plan(dev, fmt, ram_override_gib=(32.0, 28.0))
        assert plan.preset == exp_preset, f"Expected {exp_preset}, got {plan.preset}"
        assert plan.est_cpu_expert_layers >= min_cpu_layers
    # Under tighter 16 GiB host RAM, 8 GB GPU + gguf_q3_k must switch to SSD Expert Cache
    low_ram_plan = build_runtime_plan(
        GPUDeviceInfo(0, "amd", "vulkan", "Radeon RX 7600 8GB", 8.0, "vulkan", True),
        "gguf_q3_k",
        ram_override_gib=(16.0, 11.0),
    )
    assert low_ram_plan.preset.startswith("SSD Expert Cache") and low_ram_plan.moe_disk_experts is True
    cpu_ssd = build_runtime_plan(
        GPUDeviceInfo(0, "cpu", "cpu", "CPU Only", 0.0, "cpu", True), "gguf_q2k_mix", memory_mode="ssd_cache_32"
    )
    assert cpu_ssd.moe_disk_experts is True and cpu_ssd.cpu_threads >= 1

    # Simulated Google Colab Free T4 (15.0 GiB VRAM, Turing sm_75, 12.7 GiB RAM / 10.5 GiB free)
    t4 = GPUDeviceInfo(0, "nvidia", "cuda", "Tesla T4", 15.0, "7.5", True)
    t4_plan = build_runtime_plan(t4, "gguf_q2k_mix", memory_mode="t4_safe", ram_override_gib=(12.7, 10.5))
    assert t4_plan.preset == "Colab T4 Safe" and t4_plan.est_cpu_expert_layers == 5
    assert t4_plan.fp32_safe_mode is True and t4_plan.moe_disk_experts is False and t4_plan.est_gpu_vram_gib <= 13.6

    t4_auto = build_runtime_plan(t4, "gguf_q2k_mix", memory_mode="auto", ram_override_gib=(12.7, 10.5))
    assert t4_auto.preset == "Hybrid Offload" and t4_auto.moe_disk_experts is False and t4_auto.fp32_safe_mode is True

    t4_q3 = build_runtime_plan(t4, "gguf_q3_k", memory_mode="t4_safe", ram_override_gib=(12.7, 10.5))
    assert t4_q3.preset == "Colab T4 Safe" and t4_q3.moe_disk_experts is False and t4_q3.est_cpu_expert_layers >= 20

    t4_q8 = build_runtime_plan(t4, "gguf_q8_0", memory_mode="t4_safe", ram_override_gib=(12.7, 10.5))
    assert t4_q8.moe_disk_experts is True  # Q8_0 offload exceeds 12.7 GiB Colab RAM -> SSD cache guard

    # Simulated 16 GB Windows Vulkan iGPU laptop -> must engage SSD Expert Cache automatically
    igpu = GPUDeviceInfo(0, "amd", "vulkan", "Radeon 680M (Vulkan)", 8.0, "vulkan", True)
    igpu_plan = build_runtime_plan(igpu, "gguf_q2k_mix", memory_mode="auto", ram_override_gib=(13.35, 9.0))
    assert igpu_plan.moe_disk_experts is True

    assert infer_format_from_filename("drama3-q2k-mix.gguf") == "gguf_q2k_mix"
    assert infer_format_from_filename("drama3_audiocpp_t4_q2k_bb4_towerq8.gguf") == "gguf_q2k_mix"
    assert infer_format_from_filename("irodori_tts_q8_0.gguf") == "gguf_compact"
    print("[OK] Hardware planner verified across CPU/Colab-T4/16G-iGPU/24G/80G")


def test_audio_roundtrip():
    t = np.linspace(0, 0.2, 8820, endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    wav = encode_wav_bytes(sig, 44100)
    dec, sr = read_wav_bytes(wav)
    assert sr == 44100 and len(dec) == len(sig) and float(np.max(np.abs(dec - sig))) < 1e-4
    assert len(make_streaming_wav_header(44100)) == 44
    print("[OK] Audio WAV encode/decode & streaming header roundtrip")


def test_audiocpp_multi_family_contract():
    assert infer_family_from_filename("drama3_audiocpp_q2_k.gguf") == "fish_drama3"
    assert infer_family_from_filename("irodori_tts_fp16.gguf") == "irodori_tts"
    assert infer_family_from_filename("kokoro_tts_q8.gguf") == "kokoro_tts"

    # 1. Drama 3 on AMD Vulkan + SSD cache (exact moe_options.cpp keys!)
    dev = GPUDeviceInfo(0, "amd", "vulkan", "Radeon 680M (Vulkan)", 8.0, "vulkan", True)
    plan = build_runtime_plan(dev, "gguf_q2k_mix", "audiocpp", memory_mode="ssd_cache_32")
    be = AudioCppBackend()
    be.load("/tmp/drama3_t4.gguf", dev, plan, extra={"audiocpp_bin": "/tmp/audiocpp_cli", "family": "fish_drama3"})
    be.gguf_path = "/tmp/drama3_t4.gguf"
    cmd = be.build_command(
        SynthesisRequest(script="테스트", references=[SpeakerRef(0, __file__, "참조")], temperature=0.9, top_p=0.9, top_k=4097, stream=True),
        "/tmp/out.wav",
    )
    assert "fish_drama3.codec_backend=same" in cmd
    assert "fish_drama3.codec_encoder_f32_accumulation=true" in cmd
    assert "moe_disk_experts=true" in cmd
    assert "moe_expert_cache_size=32" in cmd
    assert "moe_pin_experts=false" in cmd
    assert "reference_text=참조" in cmd
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "streaming"
    assert "--metrics" not in cmd

    # 2. Non-Drama-3 family (Irodori-TTS) must NOT emit fish_drama3.* or moe_* options
    be2 = AudioCppBackend()
    be2.load("/tmp/irodori_tts.gguf", dev, plan, extra={"audiocpp_bin": "/tmp/audiocpp_cli", "family": "irodori_tts"})
    be2.gguf_path = "/tmp/irodori_tts.gguf"
    cmd2 = be2.build_command(SynthesisRequest(script="こんにちは"), "/tmp/out2.wav")
    assert cmd2[cmd2.index("--family") + 1] == "irodori_tts"
    assert not any("fish_drama3." in a or "moe_disk_experts" in a for a in cmd2)

    # 3. CPU-only mode must emit --backend cpu and --threads
    cpu_dev = GPUDeviceInfo(0, "cpu", "cpu", "CPU Only", 0.0, "cpu", True)
    cpu_plan = build_runtime_plan(cpu_dev, "gguf_q2k_mix", "audiocpp")
    be3 = AudioCppBackend()
    be3.load("/tmp/drama3_t4.gguf", cpu_dev, cpu_plan, extra={"audiocpp_bin": "/tmp/audiocpp_cli", "family": "fish_drama3"})
    be3.gguf_path = "/tmp/drama3_t4.gguf"
    cmd3 = be3.build_command(SynthesisRequest(script="CPU 테스트"), "/tmp/out3.wav")
    assert cmd3[cmd3.index("--backend") + 1] == "cpu" and "--threads" in cmd3

    # 4. Persistent live audiocpp_server config & SSE task stream payload
    srv_cfg = be.build_server_config(19999)
    assert srv_cfg["host"] == "127.0.0.1" and srv_cfg["port"] == 19999 and srv_cfg["ui"] is False
    m0 = srv_cfg["models"][0]
    assert m0["mode"] == "streaming" and m0["session_options"]["moe_disk_experts"] is True
    assert m0["session_options"]["moe_expert_cache_size"] == 32
    sse_body = be.build_task_request_body(
        SynthesisRequest(script="스트리밍", references=[SpeakerRef(0, __file__, "참조")], stream=True),
        stream_sse=True,
    )
    assert sse_body["stream_format"] == "sse" and sse_body["request"]["options"]["reference_text"] == "참조"

    # 5. Colab T4 server-only contract (Turing sm_75 FP32 codec + 2 CPU layers + cuda_perf)
    t4_dev = GPUDeviceInfo(0, "nvidia", "cuda", "Tesla T4", 15.0, "7.5", True)
    t4_plan = build_runtime_plan(t4_dev, "gguf_q2k_mix", "audiocpp", memory_mode="t4_safe", ram_override_gib=(12.7, 10.5))
    be4 = AudioCppBackend()
    be4.load("/tmp/drama3_t4.gguf", t4_dev, t4_plan, extra={"audiocpp_bin": "/tmp/audiocpp_server", "family": "fish_drama3", "enable_live_server": False})
    be4.gguf_path = "/tmp/drama3_t4.gguf"
    t4_cfg = be4.build_server_config(19998)
    t4_opts = t4_cfg["models"][0]["session_options"]
    assert t4_opts["fish_drama3.codec_encoder_f32_accumulation"] is True
    assert t4_opts["fish_drama3.perf_mode"] == "cuda_perf"
    assert t4_opts["moe_cpu_expert_layers"] == 5
    assert "moe_disk_experts" not in t4_opts
    print("[OK] AudioCppBackend multi-family, SSD-cache, Colab-T4, CPU & live SSE server contract verified")


def test_gptsovits_contract():
    be = GPTSoVITSHttpBackend()
    dev = GPUDeviceInfo(0, "cpu", "cpu", "CPU Only", 0.0, "cpu", True)
    be.load("", dev, build_runtime_plan(dev), extra={"gptsovits_url": "http://127.0.0.1:9880"})
    payload = be.build_payload(
        SynthesisRequest(script="안녕하세요!", references=[SpeakerRef(0, "/tmp/ref.wav", "こんにちは")])
    )
    assert payload["text_lang"] == "ko" and payload["prompt_lang"] == "ja"
    assert payload["ref_audio_path"] == "/tmp/ref.wav" and payload["media_type"] == "wav"
    print("[OK] GPT-SoVITS api_v2 payload contract verified")


def test_bind_policy():
    from say_a.app import build_arg_parser

    # Default CLI port is 8877 and Cloudflare Quick Tunnel is closed (False) by default
    old_port = os.environ.pop("SAY_A_PORT", None)
    old_cf = os.environ.pop("SAY_A_CLOUDFLARE_TUNNEL", None)
    try:
        defaults = build_arg_parser().parse_args([])
        assert defaults.port == 8877, f"Expected default port 8877, got {defaults.port}"
        assert defaults.cloudflare_tunnel is False, "Cloudflare tunnel must be disabled by default"
        enabled = build_arg_parser().parse_args(["--cloudflare-tunnel"])
        assert enabled.cloudflare_tunnel is True
        disabled = build_arg_parser().parse_args(["--cloudflare-tunnel", "--no-cloudflare-tunnel"])
        assert disabled.cloudflare_tunnel is False
    finally:
        if old_port is not None:
            os.environ["SAY_A_PORT"] = old_port
        if old_cf is not None:
            os.environ["SAY_A_CLOUDFLARE_TUNNEL"] = old_cf

    validate_bind_policy("127.0.0.1", "", False, share=False)
    validate_bind_policy("127.0.0.1", "secret-token", False, share=True)
    validate_bind_policy("127.0.0.1", "secret-token", False, cloudflare_tunnel=True)
    validate_bind_policy("0.0.0.0", "secret-token", False, share=False)
    try:
        validate_bind_policy("0.0.0.0", "", False, share=False)
        raise AssertionError("Non-loopback without API key should have failed!")
    except SystemExit:
        pass
    try:
        validate_bind_policy("127.0.0.1", "", False, share=True)
        raise AssertionError("Public --share tunnel without API key should have failed!")
    except SystemExit:
        pass
    try:
        validate_bind_policy("127.0.0.1", "", True, share=True)
        raise AssertionError("Public --share tunnel without API key must fail even with allow_unauth_lan!")
    except SystemExit:
        pass
    try:
        validate_bind_policy("127.0.0.1", "", False, cloudflare_tunnel=True)
        raise AssertionError("Public --cloudflare-tunnel without API key should have failed!")
    except SystemExit:
        pass
    try:
        validate_bind_policy("127.0.0.1", "", True, cloudflare_tunnel=True)
        raise AssertionError("Public --cloudflare-tunnel without API key must fail even with allow_unauth_lan!")
    except SystemExit:
        pass
    # Verify Colab launcher never puts --api-key secret into CLI argv (parse notebook cells directly)
    colab_sh = (REPO_ROOT / "colab" / "setup_and_run_colab_t4.sh").read_text(encoding="utf-8")
    assert "--api-key" not in colab_sh, "Colab shell launcher must pass SAY_A_API_KEY via env, not argv"
    colab_nb = json.loads((REPO_ROOT / "colab" / "Say_A_Colab_T4.ipynb").read_text(encoding="utf-8"))
    for cell in colab_nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell_src = "".join(cell.get("source", []))
            assert "--api-key" not in cell_src, "Colab notebook code cell must pass SAY_A_API_KEY via env, not argv"
    print("[OK] Default port 8877, Cloudflare tunnel default-OFF/auth guard, non-loopback & Colab secret-env hygiene verified")


def test_portability_and_license_hygiene():
    py_files = (
        sorted((REPO_ROOT / "say_a").rglob("*.py"))
        + sorted((REPO_ROOT / "tools").rglob("*.py"))
        + sorted((REPO_ROOT / "benchmarks").rglob("*.py"))
        + [REPO_ROOT / "launch.py"]
    )
    banned_imports = {"comfy", "comfy_kitchen", "drama3", "fitq", "pykakasi"}
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for forbidden in ("/home/", "/mnt/", "C:\\Users", "ComfyUI-Drama3"):
            assert forbidden not in src, f"Forbidden hardcoded/GPL token {forbidden!r} in {p}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = (alias.name or "").split(".")[0]
                    assert top not in banned_imports, f"Forbidden non-Apache/external import {alias.name!r} in {p}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top not in banned_imports, f"Forbidden non-Apache/external import {node.module!r} in {p}"
    for req_file in sorted(REPO_ROOT.rglob("requirements*.txt")):
        req_text = req_file.read_text(encoding="utf-8").lower()
        for gpl_pkg in ("pykakasi", "gpl", "comfy"):
            for line in req_text.splitlines():
                stripped = line.split("#", 1)[0].strip()
                assert gpl_pkg not in stripped, f"Forbidden GPL/non-Apache package {gpl_pkg!r} in {req_file}"
    assert (REPO_ROOT / "LICENSE").is_file() and (REPO_ROOT / "NOTICE").is_file() and (REPO_ROOT / "AGENTS.md").is_file()
    print(f"[OK] Portability, AST & strict Zero-GPL hygiene verified across say_a/tools/benchmarks ({len(py_files)} Python files)")


def test_fitq_and_ref_allowlist_containment():
    import tempfile
    from say_a.app import ServerState
    from say_a.backends.fitq_drama3 import FitqDrama3Backend
    from say_a.fish_api import VoiceModelStore

    with tempfile.TemporaryDirectory(prefix="say_a_allow_") as td:
        base = Path(td)
        model_root = base / "models"
        outside = base / "outside"
        ref_root = base / "refs"
        model_root.mkdir()
        outside.mkdir()
        ref_root.mkdir()

        # Outside files
        out_secret = outside / "secret.bin"
        out_secret.write_bytes(b"secret")
        out_wav = outside / "escape.wav"
        out_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        in_wav = ref_root / "safe.wav"
        in_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        (ref_root / "escaped_link.wav").symlink_to(out_wav)

        # Good FITQ dir inside model_root
        good_dir = model_root / "good_fitq"
        good_dir.mkdir()
        for fn in ("model.fitq", "config.json", "tokenizer.json", "drama3_codec.safetensors"):
            (good_dir / fn).write_bytes(b"{}")

        # Symlink-escaping FITQ dir inside model_root (config.json points outside)
        bad_dir = model_root / "bad_fitq"
        bad_dir.mkdir()
        (bad_dir / "model.fitq").write_bytes(b"x")
        (bad_dir / "tokenizer.json").write_bytes(b"{}")
        (bad_dir / "config.json").symlink_to(out_secret)

        state = ServerState(ServerConfig(allowed_model_dir=str(model_root), allowed_ref_dir=str(ref_root)))
        # 1) Empty FITQ model selection rejected
        try:
            state.resolve_model_path("", allow_fitq=True, require_nonempty=True)
            raise AssertionError("Empty FITQ model selection must be rejected")
        except ValueError:
            pass
        # 2) Good FITQ model allowed
        assert state.resolve_model_path("good_fitq", allow_fitq=True, require_nonempty=True) == str(good_dir.resolve())
        # 3) Symlink escape inside FITQ companion files rejected
        try:
            state.resolve_model_path("bad_fitq", allow_fitq=True, require_nonempty=True)
            raise AssertionError("FITQ dir with outside symlink companion must be rejected")
        except ValueError:
            pass
        # 4) FitqDrama3Backend.load enforces allowed_model_root before torch import (no env/cwd fallback, no outside codec)
        be = FitqDrama3Backend()
        dev = GPUDeviceInfo(0, "nvidia", "cuda", "Mock", 24.0, "cuda", False)
        plan = build_runtime_plan(dev, "fitq", "fitq_drama3")
        for bad_call in (
            ("", {"allowed_model_root": str(model_root)}),
            (str(bad_dir), {"allowed_model_root": str(model_root)}),
            (str(good_dir), {"allowed_model_root": str(model_root), "codec_path": str(out_secret)}),
        ):
            try:
                be.load(bad_call[0], dev, plan, extra=bad_call[1])
                raise AssertionError(f"Expected ValueError for disallowed FITQ load: {bad_call}")
            except ValueError:
                pass
        # 5) Fallback *.wav preset discovery in app.py & fish_api.py skips outside symlinks
        presets = state.list_ref_presets()
        assert "safe" in presets and "escaped_link" not in presets
        store = VoiceModelStore(allowed_ref_dir=ref_root)
        try:
            ids = {m["_id"] for m in store.list_models()["items"]}
            assert "safe" in ids and "escaped_link" not in ids
        finally:
            store.cleanup()

        # 6) Outside-root manifest.json symlink is NOT read by app.py or fish_api.py
        out_manifest = outside / "leaked_manifest.json"
        out_manifest.write_text(
            json.dumps([{"id": "leaked_voice", "label": "LeakedVoice", "file": "safe.wav", "transcript": "secret"}]),
            encoding="utf-8",
        )
        (ref_root / "manifest.json").symlink_to(out_manifest)
        presets_m = state.list_ref_presets()
        assert "LeakedVoice" not in presets_m and "safe" in presets_m
        store_m = VoiceModelStore(allowed_ref_dir=ref_root)
        try:
            ids_m = {m["_id"] for m in store_m.list_models()["items"]}
            assert "leaked_voice" not in ids_m and "safe" in ids_m
        finally:
            store_m.cleanup()

        # 7) Bounded LRU _ref_cache handles full-cache mixed hit (oldest entry) + miss without KeyError
        import contextlib
        import types
        from unittest.mock import patch
        import say_a.backends.fitq_drama3 as fitq_mod

        class _FakeTensor:
            def __init__(self, tag: str) -> None:
                self.tag = tag
            def unsqueeze(self, _d: int):
                return self
            def to(self, _dev):
                return self
            def cpu(self):
                return self

        fake_torch = types.ModuleType("torch")
        fake_torch.device = lambda d: d
        fake_torch.inference_mode = contextlib.nullcontext
        fake_torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)

        ref_files = []
        for idx in range(17):
            rf = ref_root / f"ref_{idx:02d}.wav"
            rf.write_bytes(b"RIFF\x00\x00\x00\x00WAVE" + f"{idx:02d}".encode("ascii"))
            ref_files.append(SpeakerRef(0, str(rf), f"line {idx}"))

        import say_a.backends.drama3.refs as refs_mod
        from say_a.backends.drama3.budget import MemorySnapshot, ModelLayout, choose_placement
        from say_a.backends.drama3.resources import ResourceManager

        be_lru = FitqDrama3Backend()
        be_lru._codec = types.SimpleNamespace(model=types.SimpleNamespace(encode=lambda w: [w]))
        be_lru._tidy_ref = False
        be_lru._codec_on_cpu = True
        be_lru._torch_device = types.SimpleNamespace(type="cpu")
        p_cpu = choose_placement(ModelLayout(40, 256, 8, "t3p5", True, False), MemorySnapshot("cpu", 0))
        be_lru._resources = ResourceManager(be_lru._torch_device, p_cpu)

        had_torch = "torch" in sys.modules
        prev_torch = sys.modules.get("torch")
        if not had_torch:
            sys.modules["torch"] = fake_torch
        try:
            with patch.object(refs_mod, "load_ref_mono_torch", side_effect=lambda r, _sr=44100: _FakeTensor(Path(r.audio_path).read_bytes().decode("ascii", errors="ignore"))):
                for rf in ref_files[:16]:
                    be_lru._encode_refs([rf])
                assert len(be_lru._ref_encoder) == 16
                # Mixed request containing OLDEST cached entry (ref_00) + brand new miss (ref_16)
                res = be_lru._encode_refs([ref_files[0], ref_files[16]])
                assert len(res) == 2 and len(be_lru._ref_encoder) == 16
                assert res[0][1].tag.endswith("00") and res[1][1].tag.endswith("16")
                cached_tags = [v[0].tag for v in be_lru._ref_encoder._entries.values()]
                assert any(t.endswith("00") for t in cached_tags) and any(t.endswith("16") for t in cached_tags)
                assert not any(t.endswith("01") for t in cached_tags)
                # P1-18: overwriting ref_00 with new audio bytes at IDENTICAL mtime must NOT hit stale cache!
                st0 = os.stat(ref_files[0].audio_path)
                Path(ref_files[0].audio_path).write_bytes(b"RIFF\x00\x00\x00\x00WAVE99")
                os.utime(ref_files[0].audio_path, ns=(st0.st_atime_ns, st0.st_mtime_ns))
                res_new = be_lru._encode_refs([ref_files[0]])
                assert res_new[0][1].tag.endswith("99")
        finally:
            if not had_torch:
                sys.modules.pop("torch", None)
            elif prev_torch is not None:
                sys.modules["torch"] = prev_torch
    print("[OK] FITQ companion-file, manifest/WAV symlink containment & full-cache mixed LRU verified")


def _post_raw(url: str, body: bytes, content_type: str, token: str = "", extra_headers: dict | None = None):
    headers = {"Content-Type": content_type}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=15)


def _post_json(url: str, payload: dict, token: str = "", extra_headers: dict | None = None):
    return _post_raw(url, json.dumps(payload).encode(), "application/json", token=token, extra_headers=extra_headers)


def _req_json(method: str, url: str, token: str = "", payload: dict | None = None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    return urllib.request.urlopen(req, timeout=10)


def test_hardened_server_and_security():
    import asyncio
    from say_a.fish_api import pack_msgpack, unpack_msgpack

    secret = "say-a-secret-key-99"
    app, srv_state = create_server(ServerConfig(api_key=secret))
    port = 17885
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=2) as r:
                    data = json.loads(r.read().decode())
                    assert data["app"] == "Say-A" and data["status"] == "ok"
                    assert data["api_spec"] == "fish-audio-v1" and data["auth_enabled"] is True
                    assert r.headers.get("X-Content-Type-Options") == "nosniff"
                    assert r.headers.get("X-Frame-Options") == "DENY"
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("Server failed to start")

        # 1. Security guards (REST + mounted Gradio UI + FITQ path allowlist!)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5)
            raise AssertionError("Expected 401 on unauthenticated Gradio UI root /")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        req_ui = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            headers={"Authorization": "Basic " + base64.b64encode(f"say-a:{secret}".encode()).decode()},
        )
        with urllib.request.urlopen(req_ui, timeout=5) as r_ui:
            assert r_ui.getcode() == 200
        print("[OK] Mounted Gradio UI enforces auth -> HTTP 401 unauth, HTTP 200 with Basic/Bearer")

        try:
            _post_json(f"http://127.0.0.1:{port}/v1/tts", {"text": "blocked", "format": "wav"})
            raise AssertionError("Expected 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        print("[OK] Auth enforcement -> HTTP 401 without Bearer token")

        try:
            _post_json(
                f"http://127.0.0.1:{port}/v1/tts",
                {"text": "hi", "format": "wav", "references": [{"audio_path": "/etc/passwd", "text": "x"}]},
                token=secret,
            )
            raise AssertionError("Expected 403")
        except urllib.error.HTTPError as e:
            assert e.code == 403
        print("[OK] Arbitrary local audio_path blocked -> HTTP 403")

        try:
            _post_json(
                f"http://127.0.0.1:{port}/v1/tts",
                {"text": "hi", "format": "wav", "references": [{"audio": base64.b64encode(b"NOT_AUDIO_DATA_PAYLOAD").decode(), "text": "x"}]},
                token=secret,
            )
            raise AssertionError("Expected 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        print("[OK] Non-audio reference magic check blocked -> HTTP 400")

        try:
            _post_json(f"http://127.0.0.1:{port}/v1/tts", {"text": "A" * 5000, "format": "wav"}, token=secret)
            raise AssertionError("Expected 422")
        except urllib.error.HTTPError as e:
            assert e.code == 422
        print("[OK] Oversized text rejected -> HTTP 422")

        # P1-04: Invalid sample_rate must return clean JSON HTTP 422 (never 500 TypeError!)
        try:
            _post_json(f"http://127.0.0.1:{port}/v1/tts", {"text": "hi", "format": "wav", "sample_rate": 22050}, token=secret)
            raise AssertionError("Expected 422 for unsupported sample_rate=22050")
        except urllib.error.HTTPError as e:
            assert e.code == 422
            err_body = json.loads(e.read().decode())
            assert "detail" in err_body
        print("[OK] Invalid sample_rate returns serializable HTTP 422 (P1-04)")

        # P0-05: Standby dry_run backend must return HTTP 503 until a real speech engine is loaded
        try:
            _post_json(f"http://127.0.0.1:{port}/v1/tts", {"text": "should 503", "format": "wav"}, token=secret)
            raise AssertionError("Expected 503 when only dry_run standby is active (P0-05)")
        except urllib.error.HTTPError as e:
            assert e.code == 503
        print("[OK] Standby dry_run rejects API with HTTP 503 instead of fake 440Hz beep (P0-05)")

        # Explicitly opt in dry_run API for the remaining HTTP/WS wire-protocol tests
        srv_state.cfg.allow_dry_run_api = True

        # P0-01: Non-ASCII Unicode model header in streaming response must NEVER leak semaphore permit!
        with _post_json(
            f"http://127.0.0.1:{port}/v1/audio/speech",
            {"model": "한국어", "input": "테스트", "response_format": "wav", "stream": True},
            token=secret,
        ) as r:
            wav_u = r.read()
            assert r.getcode() == 200 and wav_u[:4] == b"RIFF"
        # Immediate follow-up proves semaphore was cleanly released (no permanent deadlock!)
        with _post_json(
            f"http://127.0.0.1:{port}/v1/tts",
            {"text": "follow up after unicode stream", "format": "wav"},
            token=secret,
        ) as r:
            assert r.getcode() == 200 and r.read()[:4] == b"RIFF"
        print("[OK] Unicode model streaming header & semaphore release verified (P0-01)")

        # Prepare tiny valid WAV sample for Fish Audio ReferenceAudio & /model tests
        t = np.linspace(0, 0.1, 4410, endpoint=False, dtype=np.float32)
        ref_wav = encode_wav_bytes(0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32), 44100)
        ref_b64 = base64.b64encode(ref_wav).decode("ascii")

        # 2. Fish Audio POST /v1/tts (JSON: wav, pcm, mp3 default, opus, prosody, sample_rate, streaming)
        with _post_json(
            f"http://127.0.0.1:{port}/v1/tts",
            {"text": "Say-A Fish Audio JSON WAV", "format": "wav", "sample_rate": 24000, "prosody": {"speed": 1.1, "volume": -2.0}},
            token=secret,
            extra_headers={"model": "drama-3"},
        ) as r:
            wav = r.read()
            assert r.getcode() == 200 and wav[:4] == b"RIFF"
            assert r.headers.get("X-App") == "Say-A" and r.headers.get("X-Model") == "drama-3"
            assert r.headers.get("X-Sample-Rate") == "24000"

        with _post_json(
            f"http://127.0.0.1:{port}/v1/tts",
            {"text": "Say-A Fish Audio PCM low latency", "format": "pcm", "latency": "low"},
            token=secret,
            extra_headers={"model": "s3-pro"},
        ) as r:
            pcm = r.read()
            assert r.getcode() == 200 and len(pcm) > 4000 and r.headers.get("X-Streaming") == "true"
            assert "audio/pcm" in (r.headers.get("Content-Type") or "")

        # Official Fish Audio default format is mp3 (when ffmpeg is available)
        import shutil as _shutil
        if _shutil.which("ffmpeg"):
            with _post_json(
                f"http://127.0.0.1:{port}/v1/tts",
                {"text": "Say-A default MP3", "mp3_bitrate": 128},
                token=secret,
                extra_headers={"model": "s2-pro"},
            ) as r:
                mp3 = r.read()
                assert r.getcode() == 200 and len(mp3) > 500 and "audio/mpeg" in (r.headers.get("Content-Type") or "")

            with _post_json(
                f"http://127.0.0.1:{port}/v1/tts",
                {"text": "Say-A Opus test", "format": "opus", "opus_bitrate": 32},
                token=secret,
            ) as r:
                opus = r.read()
                assert r.getcode() == 200 and opus[:4] == b"OggS"

        # 3. Fish Audio POST /v1/tts with MessagePack + binary ReferenceAudio bytes!
        mp_body = pack_msgpack({
            "text": "<|speaker:0|> Fish Audio MessagePack 테스트",
            "format": "wav",
            "latency": "balanced",
            "streaming": True,
            "references": [{"audio": ref_wav, "text": "reference transcript"}],
        })
        with _post_raw(
            f"http://127.0.0.1:{port}/v1/tts",
            mp_body,
            "application/msgpack",
            token=secret,
            extra_headers={"model": "drama-3"},
        ) as r:
            wav = r.read()
            assert r.getcode() == 200 and wav[:4] == b"RIFF" and r.headers.get("X-Streaming") == "true"
        print("[OK] Fish Audio POST /v1/tts (JSON + MessagePack + mp3/wav/pcm/opus + prosody + model header) -> HTTP 200")

        # 4. Fish Audio /model Voice CRUD + reference_id (single & multi-speaker array)
        with _req_json("POST", f"http://127.0.0.1:{port}/model", token=secret, payload={
            "title": "Sample Voice", "description": "Test voice", "visibility": "private",
            "tags": ["anime", "ko"], "voices": [{"audio": ref_b64, "text": "hello"}],
        }) as r:
            assert r.getcode() == 201
            m_obj = json.loads(r.read().decode())
            vid = m_obj["_id"]
            assert m_obj["type"] == "tts" and m_obj["state"] == "trained" and m_obj["title"] == "Sample Voice"

        with _req_json("GET", f"http://127.0.0.1:{port}/model?title=sample", token=secret) as r:
            listed = json.loads(r.read().decode())
            assert listed["total"] >= 1 and any(x["_id"] == vid for x in listed["items"])

        with _req_json("PATCH", f"http://127.0.0.1:{port}/model/{vid}", token=secret, payload={"title": "Sample v2"}) as r:
            patched = json.loads(r.read().decode())
            assert patched["title"] == "Sample v2"

        # Use created voice ID as multi-speaker reference_id array
        with _post_json(
            f"http://127.0.0.1:{port}/v1/tts",
            {"text": "<|speaker:0|> 안녕! <|speaker:1|> 반가워!", "format": "wav", "reference_id": [vid, vid]},
            token=secret,
        ) as r:
            assert r.getcode() == 200 and r.read()[:4] == b"RIFF"

        # Combining reference_id + references must fail with HTTP 400 (Fish Audio spec)
        try:
            _post_json(
                f"http://127.0.0.1:{port}/v1/tts",
                {"text": "conflict", "format": "wav", "reference_id": vid, "references": [{"audio": ref_b64, "text": "x"}]},
                token=secret,
            )
            raise AssertionError("Expected 400 when combining reference_id and references")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        with _req_json("DELETE", f"http://127.0.0.1:{port}/model/{vid}", token=secret) as r:
            assert r.getcode() == 204
        print("[OK] Fish Audio /model CRUD + reference_id (single/multi-speaker) verified")

        # 5. Fish Audio WebSocket WS /v1/tts/live (MessagePack bidirectional streaming)
        async def _test_ws():
            import websockets
            # Unauthenticated WS must be rejected (explicit exception type — never swallow AssertionError!)
            rejected = False
            try:
                async with websockets.connect(f"ws://127.0.0.1:{port}/v1/tts/live") as ws:
                    await asyncio.wait_for(ws.recv(), timeout=5)
            except (websockets.exceptions.WebSocketException, OSError):
                rejected = True
            assert rejected, "Expected unauthenticated WS /v1/tts/live connection to be rejected"

            headers = {"Authorization": f"Bearer {secret}", "model": "drama-3"}
            async with websockets.connect(f"ws://127.0.0.1:{port}/v1/tts/live", additional_headers=headers) as ws:
                await ws.send(pack_msgpack({"event": "start", "request": {"text": "", "format": "wav"}}))
                await ws.send(pack_msgpack({"event": "text", "text": "안녕하세요, 실시간 웹소켓 테스트입니다. "}))
                await ws.send(pack_msgpack({"event": "flush"}))
                await ws.send(pack_msgpack({"event": "stop"}))
                audio_bytes = bytearray()
                got_finish = False
                while True:
                    frame = await asyncio.wait_for(ws.recv(), timeout=10)
                    ev = unpack_msgpack(frame)
                    if ev.get("event") == "audio":
                        audio_bytes.extend(ev["audio"])
                    elif ev.get("event") == "finish":
                        assert ev.get("reason") == "stop"
                        got_finish = True
                        break
                assert got_finish and bytes(audio_bytes[:4]) == b"RIFF" and len(audio_bytes) > 4000

        asyncio.run(_test_ws())
        print("[OK] Fish Audio WS /v1/tts/live (MessagePack start/text/flush/stop -> audio + finish) verified")

        # 6. OpenAI /v1/audio/speech convenience alias
        with _post_json(
            f"http://127.0.0.1:{port}/v1/audio/speech",
            {"model": "drama-3", "input": "Say-A OpenAI alias test", "response_format": "wav", "stream": True},
            token=secret,
        ) as r:
            wav = r.read()
            assert r.getcode() == 200 and wav[:4] == b"RIFF" and r.headers.get("X-Streaming") == "true"
        print("[OK] OpenAI /v1/audio/speech convenience alias -> HTTP 200")
    finally:
        server.should_exit = True
        th.join(timeout=5)


def test_fitq_and_irodori_contracts():
    import tempfile
    from say_a.app import ServerConfig, ServerState
    from say_a.backends import DRAMA3_SPEAKER_MODES, PERMISSIVE_BACKENDS, HttpOmniBackend, make_backend
    from say_a.backends.drama3_prompt import as_speaker_0, retag, speaker_of, with_speaker_tag
    from say_a.backends.drama3.script import by_speaker, split_text
    from say_a.backends.fitq_drama3 import compute_fitq_offload_plan
    from say_a.backends.fitq_reader import StandaloneFitqFile
    from say_a.backends.irodori_native import parse_irodori_speaker_segments
    from say_a.hardware import infer_format_from_filename

    assert "fitq_drama3" in PERMISSIVE_BACKENDS and "irodori_native" in PERMISSIVE_BACKENDS
    assert len(DRAMA3_SPEAKER_MODES) == 4 and "together" in DRAMA3_SPEAKER_MODES
    assert "one take per line, hearing the line before" in DRAMA3_SPEAKER_MODES
    assert infer_format_from_filename("drama3-fitq-3.7bpw/model.fitq") == "fitq_3p7bpw"
    assert infer_format_from_filename("drama3-fitq-3.63bpw/model.fitq") == "fitq_3p63bpw"
    assert infer_format_from_filename("drama3_fitq_t3p5/model.fitq") == "fitq_3p5bpw"

    # Zero-PyTorch standalone prompt utilities
    assert speaker_of("<|speaker:2|> 안녕하세요") == 2
    assert as_speaker_0("<|speaker:2|> 안녕", 2) == "<|speaker:0|> 안녕"
    assert with_speaker_tag("hello", 1) == "<|speaker:1|> hello"
    assert retag("<|speaker:0|> a\n<|speaker:1|> b", {0: 1, 1: 0}) == "<|speaker:1|> a\n<|speaker:0|> b"
    sp_chunks = split_text("<|speaker:0|> 첫째 줄\n<|speaker:1|> 둘째 줄", 1000, 1)
    assert len(sp_chunks) == 2 and speaker_of(sp_chunks[0]) == 0 and speaker_of(sp_chunks[1]) == 1
    grouped, pos = by_speaker(["<|speaker:0|> a", "<|speaker:1|> b", "<|speaker:0|> c"], 1000)
    assert len(grouped) == 2 and pos == [[0, 2], [1]]

    # Zero-PyTorch FITQ 1.0 magic/integrity guard on invalid file
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "bad.fitq"
        bad.write_bytes(b"NOT_A_FITQ_CONTAINER_PAYLOAD")
        try:
            StandaloneFitqFile(bad)
            raise AssertionError("Invalid FITQ magic should have failed!")
        except ValueError:
            pass

        # Gradio/Server .fitq model directory discovery & allowlist
        m_sub = Path(td) / "drama3-fitq-3.63bpw"
        m_sub.mkdir()
        (m_sub / "model.fitq").write_bytes(b"stub")
        (m_sub / "config.json").write_bytes(b"{}")
        (m_sub / "tokenizer.json").write_bytes(b"{}")
        ctrl = ServerState(ServerConfig(allowed_model_dir=Path(td).resolve()))
        found = ctrl.list_allowed_models()
        assert "drama3-fitq-3.63bpw" in found, f"FITQ not discovered: {found}"
        resolved = ctrl.resolve_model_path("drama3-fitq-3.63bpw", allow_fitq=True)
        assert Path(resolved).is_dir() and (Path(resolved) / "model.fitq").is_file()
        try:
            ctrl.resolve_model_path("../escape.fitq", allow_fitq=True)
            raise AssertionError("Path traversal must fail!")
        except ValueError:
            pass
        try:
            ctrl.load("0", "fitq_3p63bpw", "fitq_drama3", "/etc/passwd")
            raise AssertionError("Absolute FITQ path outside allowed_model_dir must fail!")
        except ValueError:
            pass
        ctrl_nodir = ServerState(ServerConfig())
        try:
            ctrl_nodir.load("0", "fitq_3p63bpw", "fitq_drama3", "/etc/passwd")
            raise AssertionError("FITQ path without --model-dir must fail!")
        except ValueError:
            pass

    # Zero-PyTorch FITQ PCIe offload auto-planner across 6G/8G/12G/16G/24G budgets (exact non-MoE + shared_fused!)
    p6 = compute_fitq_offload_plan(6.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=0.92, shared_fused=True)
    p8_fused = compute_fitq_offload_plan(8.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=0.92, shared_fused=True)
    p8_unfused = compute_fitq_offload_plan(8.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=1.18, shared_fused=False)
    p12 = compute_fitq_offload_plan(12.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=0.92, shared_fused=True)
    p16 = compute_fitq_offload_plan(16.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=0.92, shared_fused=True)
    p24 = compute_fitq_offload_plan(24.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=0.92, shared_fused=True)
    assert p6["mode"] == "pcie_offload" and p6["codec_on_cpu"] is True and p6["cpu_embedding"] is True
    assert p8_fused["mode"] == "pcie_offload" and p8_fused["moe_gpu_layers"] == 0 and p8_fused["moe_routed_slots"] == p8_fused["moe_cache_slots"] - 1
    assert p8_unfused["moe_routed_slots"] == p8_unfused["moe_cache_slots"] and p8_fused["moe_routed_slots"] >= 35
    assert p12["mode"] == "pcie_offload" and 0 < p12["moe_gpu_layers"] < 20 and p12["moe_cache_slots"] >= 55
    assert p16["mode"] == "pcie_offload" and p16["moe_gpu_layers"] >= 20 and p16["moe_cache_slots"] >= 64
    assert p24["mode"] == "full_vram" and p24["moe_gpu_layers"] == 40 and p24["moe_cache_slots"] == 0 and p24["cpu_embedding"] is False

    # Zero-PyTorch lazy import verification: both backends instantiate without loading torch
    b_fitq = make_backend("fitq_drama3")
    b_iro = make_backend("irodori_native")
    assert b_fitq.name == "fitq_drama3" and b_iro.name == "irodori_native"

    segs = parse_irodori_speaker_segments(
        "<|speaker:0|> おはようございます！\n<|speaker:1|> おはよう。準備はできた？"
    )
    assert segs == [(0, "おはようございます！"), (1, "おはよう。準備はできた？")]

    # HttpOmniBackend forwards Irodori ref_wav & seed cleanly
    omni = HttpOmniBackend()
    dev = GPUDeviceInfo(0, "cpu", "cpu", "CPU Only", 0.0, "cpu", True)
    omni.load("irodori-tts", dev, build_runtime_plan(dev), extra={"endpoint": "http://127.0.0.1:8088"})
    payload = json.loads(
        omni._payload(
            SynthesisRequest(script="テスト", references=[SpeakerRef(0, "/tmp/sample_voice.wav")], seed=77),
            stream=False,
        ).decode("utf-8")
    )
    assert payload["irodori"]["ref_wav"] == "/tmp/sample_voice.wav" and payload["irodori"]["seed"] == 77
    print("[OK] FitqDrama3 (4-mode acting), IrodoriNative & HttpOmni Irodori contracts verified")


def test_v324_ui_streaming_and_reliability():
    """Verify v3.2.4 adaptive measured-speed streaming, int16 safety, ffmpeg fallback, and P0/P1 fixes."""
    from unittest import mock
    import wave as _wave
    from say_a.app import ServerConfig, ServerState, _run_ui_synth_impl, compute_stream_prebuffer_target
    from say_a.audio import read_wav_bytes
    from say_a.backends.base import SynthesisResult
    from say_a.backends.drama3.script import by_speaker, split_text
    from say_a.backends.fitq_drama3 import compute_fitq_offload_plan
    from say_a.backends.irodori_native import IrodoriNativeBackend

    # 1. Adaptive pre-buffer math across ultra-fast / real-time / sub-real-time tiers
    assert compute_stream_prebuffer_target(3.5, 10.0) == 0.0
    assert compute_stream_prebuffer_target(1.25, 15.0) == 4.0
    slow_buf = compute_stream_prebuffer_target(0.65, 10.0)
    assert 5.5 <= slow_buf <= 7.0, f"unexpected slow_buf={slow_buf}"

    # 2. Direct Gradio UI callback `_run_ui_synth_impl` tests (fast, 1.25x 1-beat buffer, 0.65x buffer, 0-frame EOS, no-ffmpeg fallback)
    class _MockFitq:
        name = "fitq_drama3"
        loaded = True
        license_tag = "CC-BY-NC-SA-4.0"

        def __init__(self, gen_rt_x: float, n_chunks: int = 3, zero_frames: bool = False):
            self.gen_rt_x = gen_rt_x
            self.n_chunks = n_chunks
            self.zero_frames = zero_frames
            self.last_req = None

        def unload(self):
            self.loaded = False

        def synthesize(self, req):
            self.last_req = req
            return SynthesisResult(
                sample_rate=44100,
                audio=np.full(44100, 0.25, dtype=np.float32),
                duration_sec=1.0,
                elapsed_sec=0.5,
                rtf=0.5,
                rt_mult=2.0,
                backend_used="fitq_drama3:mock",
                telemetry={"takes": [{"prefix_cache_hit": True}]},
            )

        def synthesize_stream(self, req):
            self.last_req = req
            if self.zero_frames:
                yield 44100, np.zeros((0,), dtype=np.float32), {"is_final": True, "duration_s": 0.0, "elapsed_s": 0.2, "gen_rt_x": 1.0}
                return
            for i in range(self.n_chunks):
                n_s = 98304 if i == 0 else 90112  # 2.23s, 2.04s
                chunk = np.full(n_s, 0.1 * (i + 1), dtype=np.float32)
                tot_s = (98304 + i * 90112) / 44100.0
                yield 44100, chunk, {
                    "chunk_idx": i,
                    "is_final": (i == self.n_chunks - 1),
                    "duration_s": round(tot_s, 2),
                    "elapsed_s": round(tot_s / max(self.gen_rt_x, 0.1), 3),
                    "gen_rt_x": self.gen_rt_x,
                    "est_total_audio_s": 10.0,
                }

    st = ServerState(ServerConfig())
    # 2a. 1.25x GPU (e.g. RTX 3060 12GB): holds Chunk 0 (2.23s < 4.0s), flushes 2-chunk 4.27s int16 burst on Chunk 1!
    st.backend = _MockFitq(gen_rt_x=1.25, n_chunks=3)
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_125 = list(_run_ui_synth_impl(st, "테스트 문장입니다.", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
    assert st.backend.last_req.max_new_tokens == 0  # P1-16: no 500-frame 23s cap!
    assert any("끊김 방지 버퍼링 중" in o[2] for o in outs_125)
    live_tuples = [o[1] for o in outs_125 if isinstance(o[1], tuple)]
    assert len(live_tuples) == 2  # Chunk 0+1 combined burst, then Chunk 2!
    assert live_tuples[0][1].dtype == np.int16 and len(live_tuples[0][1]) == 98304 + 90112  # P2-04 int16!
    assert isinstance(outs_125[-1][0], tuple) and outs_125[-1][0][1].dtype == np.int16
    assert outs_125[-1][1] is None  # Gradio 6.x StreamingOutput finalize sentinel (NOT gr.update()!)
    assert "첫 응답 도착" in outs_125[-1][2]

    # 2a-bis. Short clip finishing within prebuffer (<= 4.2s on 0.85x GPU) + trailing empty EOS chunk:
    # MUST emit live audio BEFORE final yield AND pass `None` (NOT gr.update()) on final yield
    # so Gradio 6.x `handle_streaming_outputs` opens stream, flushes AAC, and writes #EXT-X-ENDLIST!
    st.backend = _MockFitq(gen_rt_x=0.85, n_chunks=1)
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_short = list(_run_ui_synth_impl(st, "짧은 문장", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
    assert isinstance(outs_short[-2][1], tuple) and outs_short[-2][1][1].dtype == np.int16  # non-final opens stream!
    assert isinstance(outs_short[-1][0], tuple) and outs_short[-1][1] is None  # final closes stream (#EXT-X-ENDLIST)!

    class _MockEmptyTailFitq(_MockFitq):
        def synthesize_stream(self, req):
            self.last_req = req
            chunk = np.full(98304, 0.2, dtype=np.float32)
            yield 44100, chunk, {"chunk_idx": 0, "is_final": False, "duration_s": 2.23, "elapsed_s": 0.6, "gen_rt_x": 3.5, "est_total_audio_s": 5.0}
            yield 44100, np.zeros((0,), dtype=np.float32), {"chunk_idx": 1, "is_final": True, "duration_s": 2.23, "elapsed_s": 0.7, "gen_rt_x": 3.5, "est_total_audio_s": 5.0, "silence_auto_stopped": True}

    st.backend = _MockEmptyTailFitq(gen_rt_x=3.5, n_chunks=2)
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_empty_tail = list(_run_ui_synth_impl(st, "무음 자동 종료 테스트", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
    assert isinstance(outs_empty_tail[-2][1], tuple)
    assert isinstance(outs_empty_tail[-1][0], tuple) and outs_empty_tail[-1][1] is None
    assert "무음 폭주 자동 종료" in outs_empty_tail[-1][2]

    # 2b. 3.5x GPU (24GB resident): immediate Chunk 0 emit with zero pre-buffer delay!
    st.backend = _MockFitq(gen_rt_x=3.5, n_chunks=3)
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_350 = list(_run_ui_synth_impl(st, "빠른 GPU 테스트", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
    assert not any("버퍼링 중" in o[2] for o in outs_350)
    live_fast = [o[1] for o in outs_350 if isinstance(o[1], tuple)]
    assert len(live_fast) == 3 and len(live_fast[0][1]) == 98304
    assert outs_350[-1][1] is None

    # 2c. 0-frame EOS (P2-05): emits clear completion error instead of hanging!
    st.backend = _MockFitq(gen_rt_x=1.0, zero_frames=True)
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_zero = list(_run_ui_synth_impl(st, "빈 EOS", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
    assert "0프레임 EOS" in outs_zero[-1][2]

    # 2d. Missing ffmpeg (P1-07): gracefully falls back to offline synthesis without raising!
    st.backend = _MockFitq(gen_rt_x=1.25, n_chunks=3)
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value=None):
        outs_noff = list(_run_ui_synth_impl(st, "ffmpeg 없는 윈도우", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
    assert "완성본 모드 자동 전환" in outs_noff[-1][2] and isinstance(outs_noff[-1][0], tuple)

    # 3. P0-04: `one take per speaker` preserves 1:1 chronological line positions (zero dropped/reordered lines!)
    script_abcd = "<|speaker:0|>A\n<|speaker:0|>B\n<|speaker:1|>C\n<|speaker:0|>D"
    chs = split_text(script_abcd, max_bytes=700, max_speakers=1)
    grouped, pos = by_speaker(chs, max_bytes=700)
    assert pos == [[0, 1, 3], [2]], f"P0-04 regression: got positions={pos}"
    assert len(grouped[0].split("\n<|audio_separator|>\n")) == 3

    # 4. P1-15: 4,000 punctuation-free Korean chars hard-split safely <= 700 UTF-8 bytes
    long_chs = split_text("가" * 4000, max_bytes=700, max_speakers=1)
    assert len(long_chs) >= 17 and all(len(c.encode("utf-8")) <= 700 for c in long_chs)

    # 5. P1-13 & v3.2.5 Astra-hardened planner feasibility & 8GB Blackwell/Windows margin
    p0 = compute_fitq_offload_plan(8.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=1.10, shared_fused=True, free_vram_gib=0.0)
    p1 = compute_fitq_offload_plan(8.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=1.10, shared_fused=True, free_vram_gib=1.0)
    p8_real = compute_fitq_offload_plan(8.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=1.10, shared_fused=True, free_vram_gib=6.96)
    p8_5060 = compute_fitq_offload_plan(7.93, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=1.10, shared_fused=True, free_vram_gib=6.855)
    p8_bad_override = compute_fitq_offload_plan(8.0, 40, 256, 8, "t3p5", attn_is_w8=True, emb_is_int8=False, non_moe_linear_gib=1.10, shared_fused=True, free_vram_gib=6.96, moe_cache_slots=120)
    assert p0["feasible"] is False and p1["feasible"] is False and p8_bad_override["feasible"] is False
    assert p8_real["feasible"] is True and p8_real["dac_fp16"] is True and p8_real["moe_cache_slots"] >= 40
    assert p8_5060["feasible"] is True and p8_5060["dac_fp16"] is True and p8_5060["est_model_vram_gib"] <= 4.90

    # 6. P1-20: Irodori multi-speaker ref isolation (speaker 1 ref never leaks to speaker 0!)
    iro = IrodoriNativeBackend()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(encode_wav_bytes(np.zeros(4410, dtype=np.float32), 44100))
        ref1_path = tf.name
    try:
        r1 = [SpeakerRef(1, ref1_path, "")]
        assert iro._refs_for_speaker(r1, 0, multi_speaker=True) == []
        assert iro._refs_for_speaker(r1, 1, multi_speaker=True) == [ref1_path]
        assert iro._refs_for_speaker(r1, 0, multi_speaker=False) == [ref1_path]
    finally:
        os.unlink(ref1_path)

    # 7. P2-16: 32-bit PCM WAV decoding
    buf32 = io.BytesIO()
    with _wave.open(buf32, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(4)
        wf.setframerate(44100)
        wf.writeframes(np.array([0, 1073741824], dtype="<i4").tobytes())
    arr32, sr32 = read_wav_bytes(buf32.getvalue())
    assert sr32 == 44100 and len(arr32) == 2 and abs(float(arr32[1]) - 0.5) < 1e-4

    # 8. v4.0 release-gate invariants: plain multiline prose, non-destructive TailProcessor, CJK frame cap
    from say_a.backends.drama3.script import auto_max_frames_for_text
    from say_a.backends.drama3.tail import TailPolicy, TailProcessor
    from say_a.backends.drama3_prompt import LINE_SEPARATOR

    # 8a. Plain 6-line Japanese incident prose MUST preserve `\n` & `\n\n` with ZERO fake <|audio_separator|>!
    jp_incident = "えっ！？\nま、待ってください！\nこれ以上は約束と\n違うじゃないですか！？\n\nお、お散歩！？\n正気ですか！？このまま！？"
    jp_parts = split_text(jp_incident, max_bytes=700, max_speakers=1)
    assert len(jp_parts) == 1
    assert LINE_SEPARATOR not in jp_parts[0] and "<|audio_separator|>" not in jp_parts[0]
    assert jp_parts[0].startswith("<|speaker:0|> ") and "\n\n" in jp_parts[0]
    assert jp_parts[0].count("<|speaker:") == 1

    # 8b. Oversized Japanese prose without spaces splits cleanly on `。！？` & preserves `[acting tags]`!
    jp_long = "[laughs] " + ("これは日本語の長いテスト文です。" * 25)
    jp_long_parts = split_text(jp_long, max_bytes=300, max_speakers=1)
    assert len(jp_long_parts) >= 3 and all(len(p.encode("utf-8")) <= 300 for p in jp_long_parts)
    assert all("<|audio_separator|>" not in p for p in jp_long_parts)

    # 8c. CJK vs EN frame ceiling
    ko_cap = auto_max_frames_for_text("<|speaker:0|> 안녕하세요, 오늘 날씨가 정말 좋네요. 테스트 문장입니다.")
    en_cap = auto_max_frames_for_text("Hello world, this is a quick streaming latency test sentence.")
    assert 350 <= ko_cap <= 550, f"unexpected ko_cap={ko_cap}"
    assert 250 <= en_cap <= 450, f"unexpected en_cap={en_cap}"

    # 8d. Opt-in 8s abort TailProcessor preserves 4s dramatic pause, stops 8s flatline even with stray 50ms clicks
    sr = 44100
    t_speech = np.linspace(0.0, 2.0, 2 * sr, dtype=np.float32)
    voiced_2s = (0.12 * np.sin(2.0 * np.pi * 440.0 * t_speech)).astype(np.float32)
    pause_4s = np.full(4 * sr, 0.0001, dtype=np.float32)
    voiced_1s = voiced_2s[:sr]
    dead_2s = np.full(2 * sr, 0.00009, dtype=np.float32)
    dead_with_click = dead_2s.copy()
    dead_with_click[sr : sr + int(0.05 * sr)] = 0.002

    tp_abort = TailProcessor(TailPolicy(trim_eos=False, abort_silence_s=8.0), sr=sr)
    r0 = tp_abort.push(voiced_2s)
    assert (not r0.abort) and len(r0.emit) == len(voiced_2s)
    r1 = tp_abort.push(pause_4s)
    assert (not r1.abort) and len(r1.emit) == len(pause_4s)
    r2 = tp_abort.push(voiced_1s)
    assert (not r2.abort) and len(r2.emit) == len(voiced_1s)
    for _ in range(3):
        rx = tp_abort.push(dead_with_click)
        assert not rx.abort
    r_end = tp_abort.push(dead_with_click)
    assert r_end.abort is True and len(r_end.emit) == len(dead_with_click)
    r_after = tp_abort.push(dead_with_click)
    assert r_after.abort is True and len(r_after.emit) == 0

    # Confirmed-EOS dead-tail trimmer: preserves speech + 0.25s tail, strips long dead tail on verified EOS
    tp_trim = TailProcessor(TailPolicy(trim_eos=True, min_dead_s=2.0, keep_tail_s=0.25, holdback_s=12.0), sr=sr)
    p_a = tp_trim.push(voiced_2s).emit
    p_b = tp_trim.push(np.full(5 * sr, 0.00008, dtype=np.float32)).emit
    p_c = tp_trim.finish(verified_eos=True).emit
    trimmed = np.concatenate([p_a, p_b, p_c])
    assert tp_trim.trimmed_samples > 4 * sr and 2.1 * sr <= len(trimmed) <= 2.4 * sr

    # Prebuffer cap <= 6.0s & unknown cold rate holds only 1 chunk (2.5s, never 6.0s prefill poison!)
    assert compute_stream_prebuffer_target(0.40, 30.0) <= 6.0
    assert compute_stream_prebuffer_target(None, 10.0) == 2.5

    # 9. Gradio UI v4.0 hardening: native events(), CancelToken stop, incomplete status, safe errors,
    #    never sending None to streaming player before stream starts, NaN/empty seed & ServerState.unload()
    from say_a.app import _parse_ui_seed
    from say_a.backends.base import CancelToken, Outcome, PCM

    assert 0 <= _parse_ui_seed(None) < 2_147_483_647
    assert 0 <= _parse_ui_seed("") < 2_147_483_647
    assert 0 <= _parse_ui_seed(float("nan")) < 2_147_483_647
    assert _parse_ui_seed(123) == 123

    class _MockEventsBackend:
        name = "fitq_drama3"
        loaded = True
        supports_streaming = True
        last_llm_rt_x = 3.5
        last_decode_device = "cuda:0"
        last_decode_dtype = "fp16_snake32"

        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.unloaded = False

        def unload(self) -> None:
            self.loaded = False
            self.unloaded = True

        def events(self, req, *, cancel=None):
            if self.mode == "vram_err":
                raise RuntimeError("GPU VRAM insufficient for selected placement")
            if self.mode == "zero_eos":
                yield Outcome(status="failed", reason="zero_frames_eos", metrics={"elapsed_s": 0.2})
                return
            if self.mode == "incomplete":
                yield PCM(seq=0, offset=0, sr=44100, audio=np.full(44100, 0.2, dtype=np.float32))
                yield Outcome(status="incomplete", reason="frame_limit", metrics={"elapsed_s": 0.5, "llm_rt_x": 3.5, "dac_device": "cuda:0", "dac_compute_dtype": "fp16_snake32"})
                return
            if self.mode == "cancel":
                yield PCM(seq=0, offset=0, sr=44100, audio=np.full(44100, 0.2, dtype=np.float32))
                if cancel is not None:
                    cancel.cancel("user_stop")
                yield Outcome(status="cancelled", reason="user_stop", metrics={"elapsed_s": 0.3, "dac_device": "cuda:0", "dac_compute_dtype": "fp16_snake32"})
                return

    # 9a. RuntimeError before live_started MUST NOT send None to streaming player (prevents stuck 0:00 player!)
    st.backend = _MockEventsBackend("vram_err")
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_err = list(_run_ui_synth_impl(st, "VRAM 오류 테스트", [], "one take per line", 0.0, 0.9, "", True, with_live_slot=True))
    assert "GPU VRAM" in outs_err[-1][2] and outs_err[-1][1] is not None  # gr.update(), NOT None!

    # 9b. Failed zero_frames_eos surfaces safe error & never sends None before stream starts
    st.backend = _MockEventsBackend("zero_eos")
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_ze = list(_run_ui_synth_impl(st, "빈 EOS v4", [], "one take per line", 0.0, 0.9, float("nan"), True, with_live_slot=True))
    assert "0프레임 EOS" in outs_ze[-1][2] and outs_ze[-1][1] is not None

    # 9c. Incomplete (frame_limit) surfaced honestly in BOTH streaming and offline modes
    st.backend = _MockEventsBackend("incomplete")
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_inc_s = list(_run_ui_synth_impl(st, "미완성 스트림", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True))
        outs_inc_o = list(_run_ui_synth_impl(st, "미완성 오프라인", [], "one take per line", 0.0, 0.9, 42, False, with_live_slot=True))
    assert "미완성" in outs_inc_s[-1][2] and "최대 프레임 도달" in outs_inc_s[-1][2]
    assert "미완성" in outs_inc_o[-1][2] and "최대 프레임 도달" in outs_inc_o[-1][2]

    # 9d. CancelToken stop reports [중지됨] and preserves partial waveform; ServerState.unload() drains cleanly
    st.backend = _MockEventsBackend("cancel")
    tok_ui = CancelToken()
    with mock.patch("say_a.app.ensure_ffmpeg_on_path", return_value="/usr/bin/ffmpeg"):
        outs_can = list(_run_ui_synth_impl(st, "중지 테스트", [], "one take per line", 0.0, 0.9, 42, True, with_live_slot=True, cancel_token=tok_ui))
    assert "중지됨" in outs_can[-1][2] and isinstance(outs_can[-1][0], tuple)
    old_gen = st.backend_generation
    old_be = st.backend
    u_msg = st.unload()
    assert "언로드 완료" in u_msg and old_be.unloaded is True and st.backend.name == "dry_run" and st.backend_generation > old_gen

    print("[OK] v4.0 streaming, plain multiline prose, TailProcessor, planner feasibility, int16 & P0/P1/P2 verified")


if __name__ == "__main__":
    import test_architecture
    import test_server_contracts
    import test_script
    import test_resources
    import test_pipeline
    import test_tail
    import test_lifecycle
    test_architecture.run_all()
    test_server_contracts.run_all()
    test_script.run_all()
    test_resources.run_all()
    test_pipeline.run_all()
    test_tail.run_all()
    test_lifecycle.run_all()
    test_hardware_planner()
    test_audio_roundtrip()
    test_audiocpp_multi_family_contract()
    test_gptsovits_contract()
    test_fitq_and_irodori_contracts()
    test_bind_policy()
    test_portability_and_license_hygiene()
    test_fitq_and_ref_allowlist_containment()
    test_v324_ui_streaming_and_reliability()
    test_hardened_server_and_security()
    print("SAY_A_ALL_TESTS_PASSED")
