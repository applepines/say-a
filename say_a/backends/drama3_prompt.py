# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright 2026 Say-A Contributors
# Licensed under CC BY-NC-SA 4.0 (see repository root LICENSE and NOTICE).
"""Leaf Drama 3 prompt encoder (`reference-bracket-v1`) and speaker tag primitives.

Kept minimal and zero-cycle so `drama3_standalone.py` (Core Engine Vault) and
`say_a.backends.drama3.{script,prompt}` can import it directly.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_SPEAKER = 15
LINE_SEPARATOR = "\n<|audio_separator|>\n"
CHUNK_BYTES = 700
CHUNK_MAX_SPEAKERS = 4
LINE_HEAD_IDS = (198, 252196)

_SPEAKER_TAG_RE = re.compile(r"<\|speaker:(\d+)\|>")
_LEADING_SPEAKER_RE = re.compile(r"^\s*<\|speaker:(\d+)\|>")
_ANY_PIPE_CTRL_RE = re.compile(r"<\|([^|]*)\|>")
_RESERVED_SPECIAL_RE = re.compile(
    r"(?:<tts_pad>|<tts_text_bos>|<tts_text_eod>|<tts_text_bos_single>|"
    r"<tool_call>|</tool_call>|<tool_response>|</tool_response>|<think>|</think>)"
)
_SPEAKER_BODY_STRICT_RE = re.compile(r"^speaker:(\d+)$")


def validate_text_controls(
    text: str,
    *,
    allow_speaker: bool = False,
    allow_separator: bool = False,
    allow_brackets: bool = True,
    context: str = "text",
) -> None:
    """Reject unauthorized model special/boundary tokens everywhere, including inside `[...]` spans (P1-10)."""
    s = text or ""
    m_res = _RESERVED_SPECIAL_RE.search(s)
    if m_res:
        raise ValueError(
            f"Forbidden reserved model token {m_res.group(0)!r} in {context} at offset {m_res.start()}"
        )

    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if allow_brackets and ch == "[":
            close = s.find("]", i + 1)
            if close != -1 and "\n" not in s[i + 1 : close]:
                inner = s[i + 1 : close]
                if "<|" in inner or "|>" in inner:
                    bad_off = i + 1 + (inner.find("<|") if "<|" in inner else inner.find("|>"))
                    raise ValueError(
                        f"Forbidden control token syntax inside bracket span in {context} at offset {bad_off}"
                    )
                i = close + 1
                continue
        if ch == "<" and i + 1 < n and s[i + 1] == "|":
            close = s.find("|>", i + 2)
            if close == -1:
                raise ValueError(f"Malformed unclosed control token in {context} at offset {i}")
            body = s[i + 2 : close]
            token_str = s[i : close + 2]
            if body == "audio_separator" and allow_separator:
                i = close + 2
                continue
            m_spk = _SPEAKER_BODY_STRICT_RE.match(body)
            if m_spk and allow_speaker:
                sid = int(m_spk.group(1))
                if 0 <= sid <= MAX_SPEAKER:
                    i = close + 2
                    continue
                raise ValueError(f"Speaker ID {sid} out of range 0..{MAX_SPEAKER} in {context} at offset {i}")
            raise ValueError(f"Forbidden control token {token_str!r} in {context} at offset {i}")
        i += 1


def speaker_of(text: str, default: int = 0) -> int:
    m = _LEADING_SPEAKER_RE.match(text or "")
    if m:
        sid = int(m.group(1))
        return max(0, min(MAX_SPEAKER, sid))
    m2 = _SPEAKER_TAG_RE.search(text or "")
    if m2:
        sid = int(m2.group(1))
        return max(0, min(MAX_SPEAKER, sid))
    return default


def with_speaker_tag(text: str, speaker_id: int = 0) -> str:
    s = (text or "").strip()
    sid = max(0, min(MAX_SPEAKER, int(speaker_id)))
    m = _LEADING_SPEAKER_RE.match(s)
    if m:
        if int(m.group(1)) == sid:
            return s
        rest = s[m.end():].lstrip()
        return f"<|speaker:{sid}|> {rest}" if rest else f"<|speaker:{sid}|>"
    return f"<|speaker:{sid}|> {s}" if s else f"<|speaker:{sid}|>"


def retag(text: str, mapping: Dict[int, int]) -> str:
    """Retag only structural `<|speaker:N|>` atoms outside `[...]` protected spans (P1-10)."""
    if not mapping or not text:
        return text

    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "[":
            close = text.find("]", i + 1)
            if close != -1 and "\n" not in text[i + 1 : close]:
                out.append(text[i : close + 1])
                i = close + 1
                continue
        if ch == "<" and i + 1 < n and text[i + 1] == "|":
            close = text.find("|>", i + 2)
            if close != -1:
                body = text[i + 2 : close]
                m_spk = _SPEAKER_BODY_STRICT_RE.match(body)
                if m_spk:
                    old = int(m_spk.group(1))
                    new = mapping.get(old, old)
                    out.append(f"<|speaker:{max(0, min(MAX_SPEAKER, new))}|>")
                    i = close + 2
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def as_speaker_0(text: str, speaker_id: Optional[int] = None) -> str:
    spk = speaker_of(text) if speaker_id is None else int(speaker_id)
    if spk == 0 and _LEADING_SPEAKER_RE.match(text or ""):
        return text
    if _SPEAKER_TAG_RE.search(text or ""):
        return retag(text, {spk: 0})
    return with_speaker_tag(text, 0)


def _encode_text_segment(tokenizer: Any, text: str, num_codebooks: int):
    import torch

    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        return torch.zeros((0, 1 + num_codebooks), dtype=torch.long)
    rows = torch.zeros((len(ids), 1 + num_codebooks), dtype=torch.long)
    rows[:, 0] = torch.tensor(ids, dtype=torch.long)
    return rows


def _encode_audio_codes(codes, sem_start: int, num_codebooks: int):
    import torch

    # codes: [10, frames] -> [frames, 11] with col 0 = sem_start + c0, cols 1..10 = codes.T
    if codes.ndim == 3:
        codes = codes[0]
    c = codes.long().cpu()
    if c.shape[0] != num_codebooks and c.shape[1] == num_codebooks:
        c = c.T
    frames = c.shape[1]
    rows = torch.zeros((frames, 1 + num_codebooks), dtype=torch.long)
    rows[:, 0] = c[0] + int(sem_start)
    rows[:, 1:] = c.T
    return rows


def build_prompt(
    tokenizer: Any,
    config: Any,
    text: str,
    references: Sequence[Tuple[str, Any]] = (),
    history: Sequence[Tuple[str, Any]] = (),
):
    """Build `[rows, 11]` int64 Drama 3 `reference-bracket-v1` prompt tensor (segment-exact tokenization!)."""
    import torch

    num_cb = int(config.tower.num_codebooks)
    sem_start = int(config.semantic_start_token_id)
    parts: List[torch.Tensor] = []

    def add_seg(s: str) -> None:
        if s:
            parts.append(_encode_text_segment(tokenizer, s, num_cb))

    # 1) System turn (with optional [Reference N] blocks)
    if references:
        add_seg("<|im_start|>system\n")
        add_seg("convert the provided text to speech reference to the following:\n\n")
        for idx, (ref_text, ref_codes) in enumerate(references, start=1):
            validate_text_controls(
                ref_text,
                allow_speaker=True,
                allow_separator=False,
                allow_brackets=True,
                context=f"reference[{idx}].transcript",
            )
            add_seg(f"[Reference {idx}]\n")
            add_seg("Text: ")
            add_seg(ref_text)
            add_seg("\nSpeech: ")
            parts.append(_encode_audio_codes(ref_codes, sem_start, num_cb))
            if idx < len(references):
                add_seg("\n\n")
        add_seg("<|im_end|>\n")
    else:
        add_seg("<|im_start|>system\n")
        add_seg("convert the provided text to speech")
        add_seg("<|im_end|>\n")

    sys_prefix_len = sum(int(p.shape[0]) for p in parts)

    # 2) Optional multi-turn history
    for turn_text, turn_frames in history:
        validate_text_controls(
            turn_text,
            allow_speaker=True,
            allow_separator=True,
            allow_brackets=True,
            context="history.text",
        )
        add_seg("<|im_start|>user\n")
        add_seg(turn_text)
        add_seg("<|im_end|>\n")
        add_seg("<|im_start|>assistant\n<|voice|>")
        parts.append(turn_frames.long().cpu())
        add_seg("<|im_end|>\n")

    # 3) Current user turn + open assistant voice generation
    validate_text_controls(
        text,
        allow_speaker=True,
        allow_separator=True,
        allow_brackets=True,
        context="user.text",
    )
    add_seg("<|im_start|>user\n")
    add_seg(text)
    add_seg("<|im_end|>\n")
    add_seg("<|im_start|>assistant\n<|voice|>")

    out = torch.cat(parts, dim=0).contiguous()
    # Record exact system-turn boundary (only meaningful when references are present) for aligned prefix caching.
    out._say_a_sys_prefix_len = sys_prefix_len if references else 0
    return out
