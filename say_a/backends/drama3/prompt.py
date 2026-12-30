"""Canonical prompt rendering, local speaker remapping, lockstep CFG fitting & span alignment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..drama3_prompt import (
    LINE_SEPARATOR,
    as_speaker_0,
    build_prompt,
    retag,
    speaker_of,
    with_speaker_tag,
)
from .script import GUIDED_MODES, PlannedScript, TakeSpec

DEFAULT_MAX_PROMPT_ROWS = 3800


class AlignmentError(ValueError):
    """Raised when `one take per speaker` generated separators do not match planned positions."""


@dataclass(frozen=True)
class EncodedRef:
    """Encoded reference audio `[10, F]` CPU int64 plus speaker ID and rendered transcript."""

    speaker_id: int
    transcript: str
    codes: Any  # CPU contiguous torch.int64 [10, F]

    def tagged_transcript(self) -> str:
        return with_speaker_tag(self.transcript, self.speaker_id)


@dataclass(frozen=True)
class PromptPair:
    """Positive prompt rows plus optional CFG contrast rows and exact system-turn boundaries."""

    positive: Any
    contrast: Optional[Any]
    sys_prefix_len: int
    contrast_sys_prefix_len: int
    local_map: Dict[int, int]


def _refs_as_encoded(refs: Sequence[Any]) -> List[EncodedRef]:
    out: List[EncodedRef] = []
    for r in refs:
        if isinstance(r, EncodedRef):
            out.append(r)
        else:
            tr, codes = r
            out.append(EncodedRef(speaker_id=speaker_of(tr), transcript=tr, codes=codes))
    return out


def _build_cast_and_history(
    take: TakeSpec,
    plan: PlannedScript,
    refs: Sequence[EncodedRef],
    history: Mapping[int, Any],
    voice_swap: Optional[Dict[int, int]] = None,
) -> Tuple[str, List[Tuple[str, Any]], List[Tuple[str, Any]], Optional[Tuple[str, Any]], Dict[int, int]]:
    """Build `(said, cast, optional_history, required_heard_turn, local_map)`."""
    voice_swap = voice_swap or {}
    together = plan.mode == "together"
    spk = take.speakers[0]

    if together:
        local_map: Dict[int, int] = {}
        said = take.text
        lent = {owner: s for s, owner in voice_swap.items()}
        cast = [(retag(r.tagged_transcript(), lent), r.codes) for r in refs]
        opt_hist: List[Tuple[str, Any]] = []
        for hid in take.history_ids:
            fr = history.get(hid)
            if fr is not None and len(fr) > 0:
                opt_hist.append((plan.takes[hid].text, fr))
        return said, cast, opt_hist, None, local_map

    # Non-together modes: bijective local remap `{spk: 0}` or `{spk: 0, heard_spk: 1}`
    heard_spk: Optional[int] = None
    if take.heard_id is not None and take.heard_id in history and len(history[take.heard_id]) > 0:
        hs = plan.takes[take.heard_id].speakers[0]
        if hs != spk:
            heard_spk = hs

    local_map = {spk: 0}
    if heard_spk is not None:
        local_map[heard_spk] = 1
        said = retag(take.text, local_map)
    else:
        said = as_speaker_0(take.text, spk)

    voice = voice_swap.get(spk, spk)
    cast = [(as_speaker_0(r.tagged_transcript(), voice), r.codes) for r in refs if r.speaker_id == voice]
    if heard_spk is not None:
        hs_voice = voice_swap.get(heard_spk, heard_spk)
        cast.extend(
            (retag(r.tagged_transcript(), {hs_voice: 1}), r.codes)
            for r in refs
            if r.speaker_id == hs_voice and hs_voice != voice
        )

    opt_hist = []
    for hid in take.history_ids:
        fr = history.get(hid)
        if fr is not None and len(fr) > 0:
            opt_hist.append((retag(plan.takes[hid].text, local_map), fr))

    req_heard: Optional[Tuple[str, Any]] = None
    if heard_spk is not None and take.heard_id is not None:
        hfr = history.get(take.heard_id)
        if hfr is not None and len(hfr) > 0:
            req_heard = (retag(plan.takes[take.heard_id].text, local_map), hfr)

    return said, cast, opt_hist, req_heard, local_map


def _contrast_swaps(
    take: TakeSpec,
    plan: PlannedScript,
    voiced: set[int],
    history: Mapping[int, Any],
    guidance: float,
) -> Optional[Dict[int, int]]:
    if guidance <= 0.0 or plan.mode not in GUIDED_MODES:
        return None
    if plan.mode == "together":
        present = sorted(set(take.speakers) & voiced)
        return dict(zip(present, present[1:] + present[:1])) if len(present) > 1 else None
    if take.heard_id is not None and take.heard_id in history and len(history[take.heard_id]) > 0:
        hs = plan.takes[take.heard_id].speakers[0]
        spk = take.speakers[0]
        if hs != spk and hs in voiced:
            return {spk: hs}
    return None


def render_take(
    take: TakeSpec,
    plan: PlannedScript,
    refs: Sequence[Any],
    history: Mapping[int, Any],
    guidance: float,
    tokenizer: Any,
    config: Any,
    *,
    max_prompt_rows: int = DEFAULT_MAX_PROMPT_ROWS,
) -> PromptPair:
    """Render positive + optional contrast `[N, 11]` prompts with lockstep 3,800-row fitting.

    Drops oldest optional history turns first (in lockstep across positive and contrast branches).
    Never truncates references or silently removes guidance; raises `ValueError` if required
    cast + heard turn + text still exceed `max_prompt_rows`.
    """
    enc_refs = _refs_as_encoded(refs)
    voiced = {r.speaker_id for r in enc_refs}

    said_pos, cast_pos, opt_pos, req_heard_pos, local_map = _build_cast_and_history(
        take, plan, enc_refs, history, voice_swap=None
    )
    swaps = _contrast_swaps(take, plan, voiced, history, float(guidance or 0.0))
    if swaps is not None:
        said_ctl, cast_ctl, opt_ctl, req_heard_ctl, _ = _build_cast_and_history(
            take, plan, enc_refs, history, voice_swap=swaps
        )
    else:
        said_ctl, cast_ctl, opt_ctl, req_heard_ctl = None, None, [], None

    drop_count = 0
    max_drops = len(opt_pos)
    while True:
        hist_pos = opt_pos[drop_count:] + ([req_heard_pos] if req_heard_pos is not None else [])
        pos_prompt = build_prompt(tokenizer, config, said_pos, references=cast_pos, history=hist_pos)
        ctl_prompt = None
        if said_ctl is not None and cast_ctl is not None:
            hist_ctl = opt_ctl[drop_count:] + ([req_heard_ctl] if req_heard_ctl is not None else [])
            ctl_prompt = build_prompt(tokenizer, config, said_ctl, references=cast_ctl, history=hist_ctl)

        pos_ok = len(pos_prompt) <= max_prompt_rows
        ctl_ok = ctl_prompt is None or len(ctl_prompt) <= max_prompt_rows
        if pos_ok and ctl_ok:
            return PromptPair(
                positive=pos_prompt,
                contrast=ctl_prompt,
                sys_prefix_len=int(getattr(pos_prompt, "_say_a_sys_prefix_len", 0) or 0),
                contrast_sys_prefix_len=int(getattr(ctl_prompt, "_say_a_sys_prefix_len", 0) or 0)
                if ctl_prompt is not None
                else 0,
                local_map=local_map,
            )
        if drop_count < max_drops:
            drop_count += 1
            continue
        req_rows = max(len(pos_prompt), len(ctl_prompt) if ctl_prompt is not None else 0)
        raise ValueError(
            f"Prompt exceeds max_prompt_rows={max_prompt_rows} even with optional history dropped "
            f"(required={req_rows} rows for take {take.id}). Shorten reference audio or script."
        )


def split_take_spans(
    take: TakeSpec,
    chunk_frames: Any,
    config: Any,
    separator_id: int,
    *,
    strict: bool = False,
) -> List[Tuple[int, Dict[str, Any], Any]]:
    """Split generated rows `[N, 11]` into chronological `(position, span_meta, audio_codes [10, F])` pieces.

    When `strict=True` (used for `one take per speaker` reordering), requires exact separator count
    (`len(positions) - 1`) and nonempty spans, raising `AlignmentError` instead of silently merging
    wrong speakers' tails!
    """
    sem_start = int(config.semantic_start_token_id)
    sem_end = int(config.semantic_end_token_id)
    tokens = chunk_frames[:, 0].tolist() if len(chunk_frames) else []
    sem_mask = (chunk_frames[:, 0] >= sem_start) & (chunk_frames[:, 0] <= sem_end)
    audio_codes = chunk_frames[sem_mask, 1:].T

    lines = take.text.split(LINE_SEPARATOR)
    expected_spans = len(take.positions)
    if expected_spans <= 1:
        n_sem = int(audio_codes.shape[-1])
        if strict and n_sem <= 0:
            raise AlignmentError(
                f"alignment_error: take {take.id} emitted zero semantic frames for position {take.positions}"
            )
        pos0 = take.positions[0] if take.positions else take.id
        span_meta = {
            "chunk": take.id,
            "speaker": take.speakers[0],
            "text": take.text,
            "start": 0,
            "end": n_sem,
        }
        return [(pos0, span_meta, audio_codes)]

    # Split at every separator token
    boundaries: List[Tuple[int, int]] = []
    cur_start = 0
    sem_idx = 0
    sep_count = 0
    for tok in tokens:
        if sem_start <= tok <= sem_end:
            sem_idx += 1
        elif tok == separator_id:
            sep_count += 1
            boundaries.append((cur_start, sem_idx))
            cur_start = sem_idx
    boundaries.append((cur_start, sem_idx))

    if strict:
        if sep_count != expected_spans - 1:
            raise AlignmentError(
                f"alignment_error: take {take.id} emitted {sep_count} audio separators, "
                f"expected {expected_spans - 1} for positions {take.positions}"
            )
        if any(end <= start for start, end in boundaries):
            raise AlignmentError(
                f"alignment_error: take {take.id} emitted empty audio span among {boundaries}"
            )
    else:
        # Permissive fallback for non-reordered line takes: collapse any excess into last boundary
        while len(boundaries) > expected_spans:
            s_prev, _ = boundaries[-2]
            _, e_last = boundaries[-1]
            boundaries[-2] = (s_prev, e_last)
            boundaries.pop()

    out: List[Tuple[int, Dict[str, Any], Any]] = []
    for idx, (start, end) in enumerate(boundaries):
        pos = take.positions[min(idx, expected_spans - 1)]
        ln_txt = lines[min(idx, len(lines) - 1)]
        meta = {
            "chunk": take.id,
            "speaker": speaker_of(ln_txt),
            "text": ln_txt,
            "start": 0,
            "end": end - start,
        }
        out.append((pos, meta, audio_codes[:, start:end]))
    return out
