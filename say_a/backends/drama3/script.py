"""Canonical single-pass script lexer, protected-span splitter, and 4-mode take planner for Drama 3."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..base import DRAMA3_SPEAKER_MODES, SynthesisRequest
from ..drama3_prompt import (
    CHUNK_BYTES,
    CHUNK_MAX_SPEAKERS,
    LINE_SEPARATOR,
    MAX_SPEAKER,
    speaker_of,
    validate_text_controls,
)

GUIDED_MODES = frozenset({"one take per line, hearing the line before", "together"})
MAX_AUTO_FRAMES = 2200

_CONTROL_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_SPEAKER_BODY_RE = re.compile(r"^speaker:(\d+)$")
_SPECIAL_TAG_STRIP_RE = re.compile(r"<\|[^|]+\|>")
_CJK_PUNCT = frozenset("。！？")
_LATIN_PUNCT = frozenset(".!?")


@dataclass(frozen=True)
class TakeSpec:
    id: int
    text: str                         # rendered take text before local speaker remap
    speakers: Tuple[int, ...]         # distinct speakers in occurrence order
    positions: Tuple[int, ...]        # chronological output fragment indices (0-based)
    history_ids: Tuple[int, ...]      # prior take IDs eligible for own/global history
    heard_id: Optional[int]           # immediate predecessor take ID when hearing another speaker
    lines: bool                       # True iff structural LINE_SEPARATOR is present in rendered text
    max_frames: int
    seed: int


@dataclass(frozen=True)
class PlannedScript:
    mode: str
    takes: Tuple[TakeSpec, ...]
    position_count: int
    warnings: Tuple[str, ...]
    cast_dialogue: bool = False


def auto_max_frames_for_text(text: str, ceiling: int = MAX_AUTO_FRAMES) -> int:
    """Script-aware generation ceiling (21.533 frames/s). Never a playback-duration estimate."""
    clean = _SPECIAL_TAG_STRIP_RE.sub("", text or "").strip()
    if not clean:
        return 160
    high_cp = 0
    word_cp = 0
    other_cp = 0
    for ch in clean:
        if ord(ch) >= 0x1100:
            high_cp += 1
        elif ch.isalnum():
            word_cp += 1
        elif not ch.isspace():
            other_cp += 1
    est = int(round(120 + high_cp * 10.0 + word_cp * 3.5 + other_cp * 1.5))
    return max(160, min(int(ceiling), est))


# ---------------------------------------------------------------------------
# Single-pass protected-span lexer (lexes `[...]` spans BEFORE tags/punct)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Atom:
    kind: str       # "bracket" | "speaker" | "separator" | "text"
    text: str
    offset: int
    speaker_id: int = -1


def _lex_script(raw: str) -> List[_Atom]:
    """Lex normalized script into bracket spans, validated control tokens, and literal text."""
    # Validate reserved special/boundary tokens EVERYWHERE first, including inside `[...]` spans (P1-10).
    validate_text_controls(
        raw,
        allow_speaker=True,
        allow_separator=True,
        allow_brackets=True,
        context="script",
    )
    atoms: List[_Atom] = []
    n = len(raw)
    i = 0
    text_start = 0

    def _flush_text(end: int) -> None:
        nonlocal text_start
        if end > text_start:
            atoms.append(_Atom("text", raw[text_start:end], text_start))
        text_start = end

    while i < n:
        ch = raw[i]
        # 1. Protected `[acting markup]` spans (NO arbitrary 48-char cutoff; validated free of controls above!)
        if ch == "[":
            close = raw.find("]", i + 1)
            if close != -1 and "\n" not in raw[i + 1 : close]:
                _flush_text(i)
                atoms.append(_Atom("bracket", raw[i : close + 1], i))
                i = close + 1
                text_start = i
                continue
        # 2. Control tokens `<|...|>` outside bracket spans
        if ch == "<" and i + 1 < n and raw[i + 1] == "|":
            close = raw.find("|>", i + 2)
            if close == -1:
                raise ValueError(f"Malformed unclosed control token at offset {i}")
            body = raw[i + 2 : close]
            token_str = raw[i : close + 2]
            if body == "audio_separator":
                _flush_text(i)
                atoms.append(_Atom("separator", token_str, i))
                i = close + 2
                text_start = i
                continue
            m_spk = _SPEAKER_BODY_RE.match(body)
            if m_spk:
                sid = int(m_spk.group(1))
                if sid < 0 or sid > MAX_SPEAKER:
                    raise ValueError(f"Speaker ID {sid} out of range 0..{MAX_SPEAKER} at offset {i}")
                _flush_text(i)
                atoms.append(_Atom("speaker", token_str, i, speaker_id=sid))
                i = close + 2
                text_start = i
                continue
            if body.startswith("speaker:"):
                raise ValueError(f"Malformed speaker control token {token_str!r} at offset {i}")
            raise ValueError(f"Forbidden control token {token_str!r} at offset {i}")
        i += 1
    _flush_text(n)
    return atoms


def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _split_atoms_to_byte_budget(
    atoms: Sequence[_Atom],
    prefix_tag: str,
    max_bytes: float,
    *,
    preserve_leading_ws: bool = False,
) -> List[str]:
    """Split a sequence of text/bracket atoms into pieces <= max_bytes without severing `[...]` spans."""
    raw_joined = "".join(a.text for a in atoms)
    if not preserve_leading_ws:
        raw_joined = raw_joined.strip()
    if not raw_joined:
        return []
    full = f"{prefix_tag}{raw_joined}"
    if max_bytes == math.inf or _utf8_len(full) <= max_bytes:
        return [full]

    avail = int(max_bytes) - _utf8_len(prefix_tag)
    if avail <= 0:
        raise ValueError(f"Byte budget {max_bytes} too small for speaker prefix {prefix_tag!r}")

    # Expand into indivisible tokens: whole `[...]` spans, or single chars of text atoms
    # First validate that no single bracket span exceeds `avail`
    units: List[Tuple[str, int, bool]] = []  # (piece, offset, is_bracket)
    for a in atoms:
        if a.kind == "bracket":
            if _utf8_len(a.text) > avail:
                raise ValueError(
                    f"Unsplittable bracket span ({_utf8_len(a.text)} B > {avail} B budget) at offset {a.offset}"
                )
            units.append((a.text, a.offset, True))
        else:
            for idx, ch in enumerate(a.text):
                units.append((ch, a.offset + idx, False))

    # Strip outer whitespace from units list
    while units and not units[0][2] and units[0][0].isspace():
        units.pop(0)
    while units and not units[-1][2] and units[-1][0].isspace():
        units.pop()
    if not units:
        return []

    pieces: List[str] = []
    pos = 0
    total = len(units)
    while pos < total:
        # Skip leading whitespace on new chunk
        while pos < total and not units[pos][2] and units[pos][0].isspace():
            pos += 1
        if pos >= total:
            break

        # Greedily advance up to `avail` bytes while tracking best natural breakpoints
        cur_bytes = 0
        end = pos
        best_para = -1
        best_line = -1
        best_sent = -1
        best_space = -1

        while end < total:
            u_txt, u_off, u_br = units[end]
            ub = _utf8_len(u_txt)
            if cur_bytes + ub > avail:
                break
            cur_bytes += ub
            end += 1

            # Record candidate breakpoints strictly AFTER `end` (outside brackets)
            if not u_br and end < total:
                if u_txt == "\n":
                    # Check if this ends a blank paragraph `\n\n`
                    if end >= pos + 2 and not units[end - 2][2] and units[end - 2][0] == "\n":
                        best_para = end
                    else:
                        best_line = end
                elif u_txt in _CJK_PUNCT:
                    best_sent = end
                elif u_txt in _LATIN_PUNCT and not units[end][2] and units[end][0].isspace():
                    best_sent = end
                elif u_txt.isspace():
                    best_space = end

        if end == pos:
            u_txt, u_off, _ = units[pos]
            raise ValueError(f"Unsplittable atom ({_utf8_len(u_txt)} B > {avail} B budget) at offset {u_off}")

        if end < total:
            # Prefer paragraph > newline > sentence > whitespace > hard Unicode boundary
            cut = (
                best_para
                if best_para > pos
                else best_line
                if best_line > pos
                else best_sent
                if best_sent > pos
                else best_space
                if best_space > pos
                else end
            )
        else:
            cut = end

        chunk_str = "".join(u[0] for u in units[pos:cut]).strip()
        if chunk_str:
            pieces.append(f"{prefix_tag}{chunk_str}")
        pos = cut

    return pieces


def _extract_structured_lines(atoms: Sequence[_Atom]) -> List[Tuple[int, str, List[_Atom]]]:
    """Parse structured dialogue atoms into logical `(speaker_id, prefix_tag, body_atoms)` lines.

    Preserves explicitly authored spacing after `<|speaker:N|>` while auto-adding `<|speaker:N|> `
    for untagged continuation lines.
    """
    # Split atoms on explicit `separator`, `speaker`, and physical newlines inside `text` atoms.
    # Remember: bracket spans never contain newlines and are never split.
    lines: List[Tuple[int, str, List[_Atom]]] = []
    cur_spk = 0
    cur_prefix: Optional[str] = None
    cur_body: List[_Atom] = []

    def _commit_line() -> None:
        nonlocal cur_prefix, cur_body
        # Trim outer whitespace from text atoms at line ends while keeping authored prefix spacing
        raw_body = "".join(a.text for a in cur_body)
        if not raw_body.strip():
            cur_prefix = None
            cur_body = []
            return
        if cur_prefix is None:
            # Untagged continuation inherits `cur_spk` with standard ASCII space
            prefix = f"<|speaker:{cur_spk}|> "
            # Strip leading whitespace on first text atom
            trimmed: List[_Atom] = []
            stripping = True
            for a in cur_body:
                if stripping and a.kind == "text":
                    t = a.text.lstrip()
                    if t:
                        trimmed.append(_Atom("text", t, a.offset + (len(a.text) - len(t))))
                        stripping = False
                else:
                    stripping = False
                    trimmed.append(a)
            body_atoms = trimmed
        else:
            prefix = cur_prefix
            body_atoms = list(cur_body)
        # Strip trailing whitespace on final text atom
        while body_atoms and body_atoms[-1].kind == "text":
            t = body_atoms[-1].text.rstrip()
            if not t:
                body_atoms.pop()
            else:
                body_atoms[-1] = _Atom("text", t, body_atoms[-1].offset)
                break
        if body_atoms:
            lines.append((cur_spk, prefix, body_atoms))
        cur_prefix = None
        cur_body = []

    for atom in atoms:
        if atom.kind == "separator":
            _commit_line()
        elif atom.kind == "speaker":
            _commit_line()
            cur_spk = atom.speaker_id
            cur_prefix = atom.text
        elif atom.kind == "bracket":
            cur_body.append(atom)
        else:
            # Split text atom on newlines
            parts = atom.text.split("\n")
            off = atom.offset
            for p_idx, part in enumerate(parts):
                if p_idx > 0:
                    _commit_line()
                if part:
                    # Preserve authored spacing immediately after explicit `<|speaker:N|>`
                    if cur_prefix is not None and not cur_body:
                        # Capture leading spaces onto prefix so split pieces keep exact tag spacing
                        stripped = part.lstrip(" \t")
                        ws_len = len(part) - len(stripped)
                        if ws_len > 0:
                            cur_prefix = cur_prefix + part[:ws_len]
                            part = stripped
                            off += ws_len
                    if part:
                        cur_body.append(_Atom("text", part, off))
                off += len(part) + 1
    _commit_line()
    return lines


def _speakers_in_text_order(rendered: str) -> Tuple[int, ...]:
    seen: List[int] = []
    for ln in rendered.split(LINE_SEPARATOR):
        spk = speaker_of(ln)
        if spk not in seen:
            seen.append(spk)
    return tuple(seen) or (0,)


def _plan_raw_chunks(
    text: str,
    *,
    mode: str,
    max_bytes: float = CHUNK_BYTES,
    max_speakers: Optional[int] = None,
) -> Tuple[List[str], List[Tuple[int, ...]], int]:
    """Return `(take_texts, take_positions, position_count)` from a single canonical lexer pass."""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        raise ValueError("Script text must not be empty.")

    atoms = _lex_script(raw)
    has_explicit_structure = any(a.kind in ("speaker", "separator") for a in atoms)

    # Path A: Plain prose (preserves internal `\n` and `\n\n`, ZERO `<|audio_separator|>`)
    if not has_explicit_structure:
        chunks = _split_atoms_to_byte_budget(atoms, "<|speaker:0|> ", max_bytes)
        if not chunks:
            raise ValueError("Script text produced no speakable chunks.")
        positions = [(i,) for i in range(len(chunks))]
        return chunks, positions, len(chunks)

    # Path B: Structured dialogue
    logical = _extract_structured_lines(atoms)
    if not logical:
        raise ValueError("Structured script contains no speakable lines.")

    # Expand any single oversized line respecting brackets and preserving exact line order
    expanded: List[Tuple[int, str]] = []  # (speaker_id, rendered_line)
    for spk, prefix, body_atoms in logical:
        pieces = _split_atoms_to_byte_budget(body_atoms, prefix, max_bytes, preserve_leading_ws=True)
        for p in pieces:
            expanded.append((spk, p))

    pos_count = len(expanded)

    if mode == "one take per speaker":
        # Group by speaker in first-appearance order, tracking exact 0-based chronological positions
        order: List[int] = []
        buckets: Dict[int, List[Tuple[int, str]]] = {}
        for pos_idx, (spk, ln) in enumerate(expanded):
            if spk not in buckets:
                order.append(spk)
                buckets[spk] = []
            buckets[spk].append((pos_idx, ln))

        takes_txt: List[str] = []
        takes_pos: List[Tuple[int, ...]] = []
        for spk in order:
            cur_lns: List[str] = []
            cur_pos: List[int] = []
            for pos_idx, ln in buckets[spk]:
                cand = LINE_SEPARATOR.join(cur_lns + [ln])
                if cur_lns and _utf8_len(cand) > max_bytes:
                    takes_txt.append(LINE_SEPARATOR.join(cur_lns))
                    takes_pos.append(tuple(cur_pos))
                    cur_lns = [ln]
                    cur_pos = [pos_idx]
                else:
                    cur_lns.append(ln)
                    cur_pos.append(pos_idx)
            if cur_lns:
                takes_txt.append(LINE_SEPARATOR.join(cur_lns))
                takes_pos.append(tuple(cur_pos))
        return takes_txt, takes_pos, pos_count

    if mode == "together":
        if max_speakers is not None:
            max_spks = max(1, int(max_speakers))
        else:
            max_spks = CHUNK_MAX_SPEAKERS if max_bytes != math.inf else (MAX_SPEAKER + 1)
        takes_txt = []
        takes_pos = []
        cur_lns = []
        cur_pos = []
        cur_spks: set[int] = set()
        for pos_idx, (spk, ln) in enumerate(expanded):
            cand_lns = cur_lns + [ln]
            cand_str = LINE_SEPARATOR.join(cand_lns)
            cand_spks = cur_spks | {spk}
            if cur_lns and (_utf8_len(cand_str) > max_bytes or len(cand_spks) > max_spks):
                takes_txt.append(LINE_SEPARATOR.join(cur_lns))
                takes_pos.append(tuple(cur_pos))
                cur_lns = [ln]
                cur_pos = [pos_idx]
                cur_spks = {spk}
            else:
                cur_lns = cand_lns
                cur_pos.append(pos_idx)
                cur_spks = cand_spks
        if cur_lns:
            takes_txt.append(LINE_SEPARATOR.join(cur_lns))
            takes_pos.append(tuple(cur_pos))
        return takes_txt, takes_pos, pos_count

    # Line modes: pack adjacent lines of the SAME speaker up to max_bytes
    takes_txt = []
    takes_pos = []
    cur_spk = -1
    cur_lns = []
    cur_pos = []
    for pos_idx, (spk, ln) in enumerate(expanded):
        if cur_lns and spk == cur_spk:
            merged = LINE_SEPARATOR.join(cur_lns + [ln])
            if _utf8_len(merged) <= max_bytes:
                cur_lns.append(ln)
                cur_pos.append(pos_idx)
                continue
        if cur_lns:
            takes_txt.append(LINE_SEPARATOR.join(cur_lns))
            takes_pos.append(tuple(cur_pos))
        cur_spk = spk
        cur_lns = [ln]
        cur_pos = [pos_idx]
    if cur_lns:
        takes_txt.append(LINE_SEPARATOR.join(cur_lns))
        takes_pos.append(tuple(cur_pos))
    return takes_txt, takes_pos, pos_count


def split_text(text: str, max_bytes: float = CHUNK_BYTES, max_speakers: int = 1) -> List[str]:
    """Compatibility projection over the single canonical script planner."""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    spk_cap = max(1, int(max_speakers))
    mode = "together" if spk_cap > 1 else "one take per line"
    takes_txt, _, _ = _plan_raw_chunks(raw, mode=mode, max_bytes=max_bytes, max_speakers=spk_cap)
    return takes_txt


def by_speaker(chunks: Sequence[str], max_bytes: float = CHUNK_BYTES) -> Tuple[List[str], List[List[int]]]:
    """Compatibility projection preserving exact 1:1 chronological logical line positions."""
    merged = LINE_SEPARATOR.join(c for c in chunks if (c or "").strip())
    if not merged.strip():
        return [], []
    takes_txt, takes_pos, _ = _plan_raw_chunks(merged, mode="one take per speaker", max_bytes=max_bytes)
    return takes_txt, [list(p) for p in takes_pos]


def plan_script(
    req: SynthesisRequest,
    voiced: FrozenSet[int] = frozenset(),
) -> PlannedScript:
    """Build ONE immutable `PlannedScript` shared identically by offline, streaming, API, and UI."""
    mode = str(req.speaker_mode or "one take per line")
    if mode not in DRAMA3_SPEAKER_MODES:
        raise ValueError(f"Unknown speaker_mode={mode!r}; expected one of {DRAMA3_SPEAKER_MODES}")

    ext = req.extra or {}
    split_long = bool(ext.get("split_long_text", True))
    max_bytes = float(CHUNK_BYTES) if split_long else math.inf

    takes_txt, takes_pos, pos_count = _plan_raw_chunks(req.script, mode=mode, max_bytes=max_bytes)

    all_speakers: set[int] = set()
    take_speakers: List[Tuple[int, ...]] = []
    for txt in takes_txt:
        spks = _speakers_in_text_order(txt)
        take_speakers.append(spks)
        all_speakers.update(spks)

    cast_dialogue = len(all_speakers) > 1 and all_speakers <= set(voiced)
    req_max = int(req.max_new_tokens or 0)
    base_seed = int(req.seed) & 0x7FFFFFFF

    warnings: List[str] = []
    for ref in req.references:
        if ref.transcript:
            validate_text_controls(
                ref.transcript,
                allow_speaker=True,
                allow_separator=False,
                allow_brackets=True,
                context=f"reference[speaker={int(ref.speaker_id)}].transcript",
            )
        has_audio = bool(ref.audio_path or ref.audio_bytes)
        if has_audio and not (ref.transcript or "").strip():
            warnings.append(
                f"empty_transcript:speaker={int(ref.speaker_id)} "
                "(reference audio provided without transcript; compatibility mode active — similarity/EOS may degrade)"
            )

    takes: List[TakeSpec] = []
    prior_by_speaker: Dict[int, List[int]] = {}
    all_prior: List[int] = []

    for tid, (txt, spks, pos_tuple) in enumerate(zip(takes_txt, take_speakers, takes_pos)):
        primary_spk = spks[0]
        heard_id: Optional[int] = None
        if mode == "one take per line, hearing the line before" and tid > 0:
            prev_spk = take_speakers[tid - 1][0]
            if prev_spk != primary_spk:
                heard_id = tid - 1

        if mode == "together":
            if cast_dialogue:
                hist_ids: Tuple[int, ...] = ()
            else:
                hist_list = all_prior[:1] + all_prior[1:][-1:]
                hist_ids = tuple(hist_list)
        else:
            own = prior_by_speaker.get(primary_spk, [])
            hist_list = own[:1] + own[1:][-1:]
            hist_ids = tuple(hist_list)

        max_fr = min(4096, req_max) if req_max > 0 else auto_max_frames_for_text(txt, MAX_AUTO_FRAMES)
        takes.append(
            TakeSpec(
                id=tid,
                text=txt,
                speakers=spks,
                positions=pos_tuple,
                history_ids=hist_ids,
                heard_id=heard_id,
                lines=(LINE_SEPARATOR in txt),
                max_frames=max_fr,
                seed=(base_seed + tid) & 0x7FFFFFFF,
            )
        )
        prior_by_speaker.setdefault(primary_spk, []).append(tid)
        all_prior.append(tid)

    return PlannedScript(
        mode=mode,
        takes=tuple(takes),
        position_count=pos_count,
        warnings=tuple(warnings),
        cast_dialogue=cast_dialogue,
    )
