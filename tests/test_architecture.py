"""Phase 0 architectural invariants & Core Engine Vault immutability tests for Say-A v4.0."""
from __future__ import annotations

import ast
import hashlib
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Byte-frozen Core Engine Vault at baseline 4456473 (v3.2.5-pre-v4-baseline).
# Moving orchestration policy NEVER authorizes mutating verified kernel/model math.
VAULT_FILE_SHA256 = {
    "say_a/backends/fitq_kernels.py": "8a22f2a5aa607f775db8c84c97ce145444245bf2fc148936993082c8fbeca7c7",
    "say_a/backends/fitq_reader.py": "0676e14e15d48f59b10f1b2b66c89ce9612d681657309e7c94a327f36c702cae",
    "say_a/backends/fitq_cuda.py": "6e4c8e83679c2aea9d0a295d5ccd98b5219121df33f03b6e37378d0b6de98f8c",
    "say_a/backends/fitq_cuda_kernels.cu": "84a8c69aedb24a0bb10321b9734b8ca9a9b13b6e6337158c206e67b6b66de839",
    "say_a/backends/drama3_standalone.py": "da2a96823cee045db59c7ae878d9a53e0536d5d4e6ec22e958092c0bcf70d2ff",
    "say_a/backends/drama3_codec_standalone.py": "68f0c2e8ffbda04eee9f9054d96eba2b4d9fe70361986e6539e6ae9054fc30e6",
}

# Frozen low-level CUDA Graph stepper definitions in drama3_fast_decode.py at 4456473.
FROZEN_STEPPER_DEFS_SHA256 = {
    "_tower_mlp_w8_forward": "8440762084e0819fc25f5f93009f5a6ef8a461282546563f2f2366a144f4a695",
    "_RollbackError": "30deeb7f42ae52f11e322a2b553e2c644c6e3b04996932f4a368b8b42e14cfc2",
    "_is_cpu_embedding": "948a222731e98aae2ed426d81e7be26a338269f792cf4d2410709b831240f481",
    "_cpu_embed_rows": "89f67fa909142e584fbcd69b7e6eed22bfaef9bac46b4a84f7a7fd846a7c5d0c",
    "_collect_offload_stats": "c8783b436c922c42c919271cf4b0963e8e79037a76cbfd32132388140d636157",
    "_reset_offload_stats": "4f6fed43877aeb6170b3a231365cf351aac9b4f962ac22550430f440d38a9317",
    "_invalidate_routed_offload_slots": "293cc2d42690c38834f18c1dd7dc24acc9227d9502e102c49111332e17e8cc35",
    "quantize_drama3_tower_w8a8": "831ba316652344606eb04e3955ea2c35d8bd8debc0381bd43c475cfda1c6dd6c",
    "_run_layer_attn_inplace": "5f13f1e2f2af7dad2cea94b8203015f31299bc52e2389a31caea0fa870701b40",
    "_OffloadSplitGraphStepper": "44b0488152d5a27f391bfed386f5944aad355537dcf3da465dddd14c24ca1ba7",
    "_sync_step_in_graph": "5b617623b2143c1830701db6bf5e78520905444ce2272166cf2ed4022ec80847",
}

# Strict downward-only module layer ranks (higher rank may ONLY import strictly lower rank).
# Same-row peers must exchange data via lower-level types or injected callables.
MODULE_LAYER_RANK = {
    "say_a.__main__": 170,
    "say_a.app": 160,
    "say_a.fish_api": 150,
    "say_a.server.batch": 147,
    "say_a.server.synthesis": 145,
    "say_a.server.live": 140,
    "say_a.server.jobs": 130,
    "say_a.server.voices": 120,
    "say_a.server.state": 120,
    "say_a.server.schemas": 115,
    "say_a.server.security": 110,
    "say_a.server.msgpack": 110,
    "say_a.server": 105,
    "say_a.backends": 100,
    "say_a.backends.say_a_native": 90,
    "say_a.backends.fitq_drama3": 90,
    "say_a.backends.audiocpp": 90,
    "say_a.backends.irodori_native": 90,
    "say_a.backends.gptsovits_http": 90,
    "say_a.backends.http_omni": 90,
    "say_a.backends.dry_run": 90,
    "say_a.backends.drama3": 85,
    "say_a.backends.drama3.stream": 80,
    "say_a.backends.drama3.pipeline": 70,
    "say_a.backends.drama3.weights": 60,
    "say_a.backends.drama3.decode": 60,
    "say_a.backends.drama3.dac": 60,
    "say_a.backends.drama3.dac_streaming": 50,
    "say_a.backends.drama3.refs": 60,
    "say_a.backends.drama3.prompt": 60,
    "say_a.backends.drama3.runner": 50,
    "say_a.backends.drama3.prefill": 50,
    "say_a.backends.drama3.experts": 50,
    "say_a.backends.drama3.resources": 50,
    "say_a.backends.drama3.tail": 50,
    "say_a.backends.drama3.prefix": 40,
    "say_a.backends.drama3.script": 40,
    "say_a.backends.drama3_fast_decode": 40,
    "say_a.backends.drama3.budget": 30,
    "say_a.backends.drama3_standalone": 20,
    "say_a.backends.drama3_codec_standalone": 20,
    "say_a.backends.fitq_kernels": 20,
    "say_a.backends.fitq_reader": 20,
    "say_a.backends.base": 20,
    "say_a.backends.drama3_prompt": 10,
    "say_a.backends.fitq_cuda": 10,
    "say_a.tunnels": 15,
    "say_a.hardware": 10,
    "say_a.audio": 10,
    "say_a.catalog": 8,
    "say_a.config": 6,
    "say_a": 5,
}


def _module_name_for(path: pathlib.Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import(curr_mod: str, is_pkg_init: bool, node: ast.AST) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "say_a" or alias.name.startswith("say_a."):
                targets.append(alias.name)
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            if node.module and (node.module == "say_a" or node.module.startswith("say_a.")):
                targets.append(node.module)
                for alias in node.names:
                    cand = f"{node.module}.{alias.name}"
                    if cand in MODULE_LAYER_RANK:
                        targets.append(cand)
        else:
            pkg_parts = curr_mod.split(".") if is_pkg_init else curr_mod.split(".")[:-1]
            up = node.level - 1
            if up > len(pkg_parts):
                return targets
            base_parts = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
            if node.module:
                full = ".".join(base_parts + node.module.split("."))
                targets.append(full)
                for alias in node.names:
                    cand = f"{full}.{alias.name}"
                    if cand in MODULE_LAYER_RANK:
                        targets.append(cand)
            else:
                for alias in node.names:
                    cand = ".".join(base_parts + [alias.name])
                    targets.append(cand)
    return targets


def test_vault_immutability() -> None:
    for rel, expected in VAULT_FILE_SHA256.items():
        path = ROOT / rel
        assert path.is_file(), f"Missing vault file: {rel}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, (
            f"Core Engine Vault file mutated! {rel}: expected {expected[:12]}, got {actual[:12]}"
        )

    fast_decode_path = ROOT / "say_a/backends/drama3_fast_decode.py"
    src = fast_decode_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    found: dict[str, str] = {}
    for node in tree.body:
        name = getattr(node, "name", None)
        if name in FROZEN_STEPPER_DEFS_SHA256:
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            found[name] = hashlib.sha256(seg.encode("utf-8")).hexdigest()

    for name, expected in FROZEN_STEPPER_DEFS_SHA256.items():
        assert name in found, f"Missing frozen stepper definition in drama3_fast_decode.py: {name}"
        assert found[name] == expected, (
            f"Frozen stepper definition mutated! {name}: expected {expected[:12]}, got {found[name][:12]}"
        )
    print("[OK] Core Engine Vault (6 files + 11 frozen stepper defs) byte-verified against 4456473")


def test_import_dag() -> None:
    violations: list[str] = []
    # Package __init__ re-export files intentionally import their children.
    package_inits = {"say_a", "say_a.backends", "say_a.server", "say_a.backends.drama3"}

    for py in sorted((ROOT / "say_a").rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        mod = _module_name_for(py)
        assert mod in MODULE_LAYER_RANK, f"Unregistered module in DAG table: {mod} ({py})"
        if mod in package_inits:
            continue
        src_rank = MODULE_LAYER_RANK[mod]
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        is_pkg = py.name == "__init__.py"
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for tgt in _resolve_import(mod, is_pkg, node):
                if tgt == mod:
                    continue
                # Normalize submodule path to longest registered prefix
                probe = tgt
                while probe and probe not in MODULE_LAYER_RANK:
                    if "." not in probe:
                        probe = ""
                        break
                    probe = probe.rsplit(".", 1)[0]
                if not probe or probe == mod:
                    continue
                # Parent package implicit import when importing a child module via `from say_a.backends.base import ...`
                if mod.startswith(probe + "."):
                    continue
                # Allow `say_a.backends` package import ONLY from above registry (app/fish_api/server)
                tgt_rank = MODULE_LAYER_RANK[probe]
                if tgt_rank >= src_rank:
                    # One narrow legacy allowance during migration: drama3_fast_decode still references
                    # drama3_standalone/drama3_prompt (both strictly lower rank 20/10 < 40, so already allowed).
                    violations.append(
                        f"{mod} (rank {src_rank}) -> {probe} (rank {tgt_rank}) at L{getattr(node, 'lineno', 0)}"
                    )

    assert not violations, "Import DAG violations:\n  " + "\n  ".join(violations)
    print("[OK] Strict downward-only Import DAG verified (including inside-function lazy imports)")


def test_no_torch_on_registry_import() -> None:
    code = (
        "import sys; "
        "import say_a.backends, say_a.audio, say_a.hardware; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'triton' not in sys.modules, 'triton eagerly imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, f"Lazy Torch/Triton invariant failed:\n{proc.stdout}\n{proc.stderr}"
    print("[OK] Zero eager torch/triton imports on registry/audio/hardware load")


def run_all() -> None:
    test_vault_immutability()
    test_import_dag()
    test_no_torch_on_registry_import()


if __name__ == "__main__":
    run_all()
    print("ARCHITECTURE_TESTS_PASSED")
