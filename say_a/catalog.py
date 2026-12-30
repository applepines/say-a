# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
"""Single-source model catalog, format inference, discovery, and selector resolution (pure stdlib)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    APPROVED_IRODORI_HF_REPOS,
    CATALOG_MODELS,
    GENERIC_MODEL_ALIASES,
    IRODORI_MODEL_ALIASES,
    MODEL_SUFFIX_STRIP_ORDER,
)

_CATALOG_ALIAS_TO_ID: Dict[str, str] = {
    str(alias).strip().lower(): str(entry["id"]).strip().lower()
    for entry in CATALOG_MODELS
    for alias in entry.get("aliases", ())
    if str(alias).strip() and str(entry.get("id", "")).strip()
}


def strip_model_suffix(name: str) -> str:
    """Strip internal packaging suffixes (-a2-slim, -dp-slim, -slim) deterministically."""
    s = (name or "").strip().lower()
    for suf in MODEL_SUFFIX_STRIP_ORDER:
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def infer_format_from_filename(filename: str) -> str:
    """Infer model quantization/format key from a filename or checkpoint directory name."""
    low = (filename or "").lower()
    base = os.path.basename(low)
    if "fitq2" in low:
        if "4.00" in low or "4p00" in low or "4.0bpw" in low or "4bpw" in low:
            return "fitq2_4p00bpw"
        if "2.73" in low or "2p73" in low:
            return "fitq2_2p73bpw"
    if "fitq" in low or base.endswith(".fitq"):
        if "4.00" in low or "4p00" in low or "4.0bpw" in low or "4bpw" in low:
            return "fitq2_4p00bpw"
        if "2.73" in low or "2p73" in low:
            return "fitq2_2p73bpw"
        if "3p63" in low or "3.63" in low or "deltanet90" in low:
            return "fitq_3p63bpw"
        if "3p7" in low or "3.7" in low or "w8protect" in low or "w8attn" in low:
            return "fitq_3p7bpw"
        return "fitq_3p5bpw"
    if any(k in base for k in ("irodori", "kokoro", "cosyvoice", "chatterbox", "qwen3", "f5", "index", "zipvoice")):
        return "gguf_compact"
    if "mix" in base or "t4" in base or "towerq8" in base:
        return "gguf_q2k_mix"
    if "q2_k" in base or "q2k" in base:
        return "gguf_q2_k"
    if "q3_k" in base or "q3k" in base:
        return "gguf_q3_k"
    if "q4_k" in base or "q4k" in base:
        return "gguf_q4_k"
    if "q8" in base:
        return "gguf_q8_0"
    return "gguf_q2k_mix"


def is_generic_model_alias(requested: Optional[str]) -> bool:
    return (requested or "").strip().lower() in GENERIC_MODEL_ALIASES


def discover_models_for_backend(backend_sel: str, allowed_model_dir: Optional[Path]) -> List[str]:
    """List verified, root-contained models available for a specific backend."""
    if backend_sel == "say_a_native":
        if not allowed_model_dir or not allowed_model_dir.is_dir():
            return []
        model_root = allowed_model_dir.resolve()
        found: List[str] = []
        for sub in model_root.iterdir():
            if sub.is_dir():
                sub_res = sub.resolve()
                mf = (sub / "fitq_manifest.json").resolve()
                cfg2 = (sub / "config.json").resolve()
                tok2 = (sub / "tokenizer.json").resolve()
                if (
                    sub_res.is_relative_to(model_root)
                    and mf.is_relative_to(model_root) and mf.is_file()
                    and cfg2.is_relative_to(model_root) and cfg2.is_file()
                    and tok2.is_relative_to(model_root) and tok2.is_file()
                ):
                    found.append(str(sub.name))
        return sorted(set(found))

    if backend_sel == "irodori_native":
        found = list(APPROVED_IRODORI_HF_REPOS)
        if allowed_model_dir and allowed_model_dir.is_dir():
            model_root = allowed_model_dir.resolve()
            for pattern in ("*.safetensors", "*.pt"):
                for p in model_root.glob(pattern):
                    cand = p.resolve()
                    if cand.is_relative_to(model_root) and cand.is_file():
                        found.append(str(p.name))
        return found

    if backend_sel == "fitq_drama3":
        if not allowed_model_dir or not allowed_model_dir.is_dir():
            return []
        model_root = allowed_model_dir.resolve()
        found = []
        for p in model_root.glob("*.fitq"):
            cand = p.resolve()
            if cand.is_relative_to(model_root) and cand.is_file():
                found.append(str(p.name))
        for sub in model_root.iterdir():
            if sub.is_dir():
                sub_res = sub.resolve()
                mf = (sub / "model.fitq").resolve()
                if sub_res.is_relative_to(model_root) and mf.is_relative_to(model_root) and mf.is_file():
                    found.append(str(sub.name))
        return sorted(set(found))

    if not allowed_model_dir or not allowed_model_dir.is_dir():
        return []
    model_root = allowed_model_dir.resolve()
    out: List[str] = []
    for pattern in ("*.gguf", "*.fitq"):
        for p in model_root.glob(pattern):
            cand = p.resolve()
            if cand.is_relative_to(model_root) and cand.is_file():
                out.append(str(p.name))
    for sub in model_root.iterdir():
        if sub.is_dir():
            sub_res = sub.resolve()
            mf = (sub / "model.fitq").resolve()
            mf2 = (sub / "fitq_manifest.json").resolve()
            if sub_res.is_relative_to(model_root) and (
                (mf.is_relative_to(model_root) and mf.is_file())
                or (mf2.is_relative_to(model_root) and mf2.is_file())
            ):
                out.append(str(sub.name))
    return sorted(set(out))


def discover_all_models(
    allowed_model_dir: Optional[Path],
    *,
    active_backend: str = "",
    active_model: str = "",
) -> List[Dict[str, Any]]:
    """Unified catalog of all switchable models across installed backends."""
    items: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()

    def _add(backend_name: str, model_id: str) -> None:
        key = (backend_name, model_id)
        if key in seen:
            return
        seen.add(key)
        items.append({
            "id": model_id,
            "object": "model",
            "backend": backend_name,
            "loaded": bool(active_backend == backend_name and active_model == model_id),
        })

    for m in discover_models_for_backend("say_a_native", allowed_model_dir):
        _add("say_a_native", m)
    for m in discover_models_for_backend("fitq_drama3", allowed_model_dir):
        _add("fitq_drama3", m)
    if allowed_model_dir and allowed_model_dir.is_dir():
        model_root = allowed_model_dir.resolve()
        for p in sorted(model_root.glob("*.gguf")):
            cand = p.resolve()
            if cand.is_relative_to(model_root) and cand.is_file():
                _add("audiocpp", str(p.name))
    for m in discover_models_for_backend("irodori_native", allowed_model_dir):
        _add("irodori_native", m)
    return items


def resolve_model_path_in_dir(
    model_name: str,
    allowed_model_dir: Optional[Path],
    *,
    allow_fitq: bool = False,
    allow_fitq2: bool = False,
    require_nonempty: bool = False,
) -> str:
    """Resolve and strictly root-validate a model file/directory inside `allowed_model_dir`."""
    name = (model_name or "").strip()
    if not name:
        if require_nonempty:
            raise ValueError("선택된 모델이 비어 있습니다. 허용된 모델 디렉터리 내의 모델을 지정하세요.")
        return ""
    if not allowed_model_dir:
        raise ValueError("서버 시작 시 --model-dir가 지정되지 않아 모델 경로를 열 수 없습니다.")
    model_root = allowed_model_dir.resolve()
    target = (model_root / name).resolve()
    if not target.is_relative_to(model_root):
        raise ValueError("허용된 모델 디렉터리 밖의 경로는 선택할 수 없습니다.")
    is_gguf = target.is_file() and target.suffix == ".gguf"
    is_fitq = allow_fitq and (
        (target.is_file() and target.suffix == ".fitq")
        or (target.is_dir() and (target / "model.fitq").is_file())
    )
    is_fitq2 = allow_fitq2 and target.is_dir() and (target / "fitq_manifest.json").is_file()
    if not (is_gguf or is_fitq or is_fitq2):
        raise ValueError("허용된 모델 디렉터리 내의 .gguf 또는 FITQ 모델만 선택할 수 있습니다.")
    if is_fitq or is_fitq2:
        fitq_dir = target.parent if target.is_file() else target
        if not fitq_dir.resolve().is_relative_to(model_root):
            raise ValueError("허용된 모델 디렉터리 밖의 FITQ 디렉터리는 열 수 없습니다.")
        req_files = (
            ("fitq_manifest.json", "config.json", "tokenizer.json")
            if is_fitq2
            else ("model.fitq", "config.json", "tokenizer.json")
        )
        for req_name in req_files:
            comp = (fitq_dir / req_name).resolve()
            if not (comp.is_relative_to(model_root) and comp.is_file()):
                raise ValueError(f"허용된 모델 디렉터리 내의 유효한 FITQ 파일이 아닙니다: {req_name}")
        sibling_codec = fitq_dir / "drama3_codec.safetensors"
        if sibling_codec.exists() or sibling_codec.is_symlink():
            comp_codec = sibling_codec.resolve()
            if not (comp_codec.is_relative_to(model_root) and comp_codec.is_file()):
                raise ValueError("허용된 모델 디렉터리 밖의 코덱 심볼릭 링크는 열 수 없습니다.")
    return str(target)


def resolve_requested_model(
    requested: Optional[str],
    catalog: List[Dict[str, Any]],
) -> Optional[Tuple[str, str]]:
    """Resolve an API `model` selector to `(backend_name, model_id)` or None for generic aliases.

    Explicitly rejects ambiguous clean-alias or substring matches (P1-18).
    """
    raw = (requested or "").strip()
    lc = raw.lower()
    if lc in GENERIC_MODEL_ALIASES:
        return None
    if lc in IRODORI_MODEL_ALIASES:
        return ("irodori_native", IRODORI_MODEL_ALIASES[lc])

    # Expand declared catalog aliases (e.g. "4bpw", "4.0bpw", "2.73bpw") to canonical IDs.
    lc = _CATALOG_ALIAS_TO_ID.get(lc, lc)

    # 1) Exact match on model ID
    exact_hits = [e for e in catalog if str(e["id"]).lower() == lc]
    if len(exact_hits) == 1:
        return (str(exact_hits[0]["backend"]), str(exact_hits[0]["id"]))
    if len(exact_hits) > 1:
        names = ", ".join(f"{e['backend']}:{e['id']}" for e in exact_hits[:6])
        raise ValueError(f"Ambiguous model selector {raw!r}; matches: {names}")

    # 2) Clean display-name match (reject ambiguity explicitly, P1-18)
    clean_hits = [e for e in catalog if strip_model_suffix(str(e["id"])) == lc]
    if len(clean_hits) == 1:
        return (str(clean_hits[0]["backend"]), str(clean_hits[0]["id"]))
    if len(clean_hits) > 1:
        names = ", ".join(str(e["id"]) for e in clean_hits[:6])
        raise ValueError(f"Ambiguous model selector {raw!r}; matches: {names}")

    # 3) Unique substring match
    matches = [
        e for e in catalog
        if lc in str(e["id"]).lower() or lc in strip_model_suffix(str(e["id"]))
    ]
    if len(matches) == 1:
        return (str(matches[0]["backend"]), str(matches[0]["id"]))
    if len(matches) > 1:
        names = ", ".join(str(e["id"]) for e in matches[:6])
        raise ValueError(f"Ambiguous model selector {raw!r}; matches: {names}")

    available = ", ".join(str(e["id"]) for e in catalog[:10]) or "(none)"
    raise FileNotFoundError(f"Requested model {raw!r} not found. Available: {available}")
