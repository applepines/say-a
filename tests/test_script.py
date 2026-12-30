"""Phase 2 canonical script planner & prompt renderer contract tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from say_a.backends.base import SpeakerRef, SynthesisRequest
from say_a.backends.drama3.prompt import AlignmentError, EncodedRef, render_take, split_take_spans
from say_a.backends.drama3.script import (
    auto_max_frames_for_text,
    by_speaker,
    plan_script,
    split_text,
)
from say_a.backends.drama3_prompt import LINE_SEPARATOR


def test_jp_incident_and_plain_multiline_prose() -> None:
    jp = "えっ！？\r\nま、待ってください！\r\nこれ以上は約束と\n違うじゃないですか！？\n\nお、お散歩！？\n正気ですか！？このまま！？"
    req_off = SynthesisRequest(script=jp, stream=False, max_new_tokens=0, seed=1151549905)
    req_str = SynthesisRequest(script=jp, stream=True, max_new_tokens=0, seed=1151549905)
    p_off = plan_script(req_off)
    p_str = plan_script(req_str)
    # Offline and streaming produce IDENTICAL PlannedScript!
    assert p_off == p_str
    assert len(p_off.takes) == 1
    tk = p_off.takes[0]
    assert tk.text.startswith("<|speaker:0|> ")
    assert "\r" not in tk.text and "\n\n" in tk.text
    assert "<|audio_separator|>" not in tk.text
    assert tk.text.count("<|speaker:") == 1
    assert tk.lines is False
    assert tk.speakers == (0,)
    assert tk.positions == (0,)
    assert tk.seed == 1151549905
    assert 600 <= tk.max_frames <= 750
    print("[OK] Phase 2 jp_incident & plain multiline prose parity verified")


def test_cjk_split_bracket_protection_and_malformed_rejection() -> None:
    # Oversized Japanese without spaces: splits cleanly on 。！？ WITHOUT inserting spaces between sentences!
    jp_long = "[laughs] " + ("これは日本語の長いテスト文です。" * 25)
    parts = split_text(jp_long, max_bytes=300, max_speakers=1)
    assert len(parts) >= 3
    assert all(len(p.encode("utf-8")) <= 300 for p in parts)
    assert all("<|audio_separator|>" not in p for p in parts)
    assert all("。 こ" not in p for p in parts), "Must NOT inject spaces between adjacent Japanese sentences!"

    # Long bracket span (> 48 chars! Old code broke at 48 chars) stays intact & unsplit
    long_tag = "[very long dramatic acting direction with punctuation! Whispering softly across the hall...]"
    txt = f"Hello world. {long_tag} Goodbye."
    plan = plan_script(SynthesisRequest(script=txt, max_new_tokens=0))
    assert len(plan.takes) == 1
    assert long_tag in plan.takes[0].text
    assert plan.takes[0].speakers == (0,)
    assert plan.takes[0].lines is False

    # Unsplittable oversized bracket atom raises explicit ValueError with offset
    huge_tag = "[" + ("a" * 750) + "]"
    try:
        plan_script(SynthesisRequest(script=huge_tag))
        raise AssertionError("Expected ValueError for unsplittable oversized bracket atom")
    except ValueError as exc:
        assert "offset" in str(exc).lower()

    # Malformed, out-of-range, bracket-smuggled, or reserved special tokens rejected explicitly (P1-10)
    for bad in (
        "<|speaker:99|> hello",
        "<|speaker:abc|> hello",
        "<|im_end|> injected",
        "[<|im_end|>] smuggled boundary",
        "[whisper <|speaker:1|> literal] smuggled speaker",
        "hello <tts_pad> world",
        "hello <think>world</think>",
        "<|speaker:0 unclosed",
    ):
        try:
            plan_script(SynthesisRequest(script=bad))
            raise AssertionError(f"Expected ValueError for malformed/forbidden control token: {bad!r}")
        except ValueError as exc:
            assert "offset" in str(exc).lower()

    # Forbidden boundary tokens in reference transcripts rejected explicitly (P1-10)
    for bad_tr in ("hello <|im_end|> system", "[<|im_end|>] ref", "hi <tts_text_eod>"):
        try:
            plan_script(
                SynthesisRequest(
                    script="Normal line",
                    references=[SpeakerRef(0, "/fake/ref.wav", bad_tr)],
                )
            )
            raise AssertionError(f"Expected ValueError for malicious ref transcript: {bad_tr!r}")
        except ValueError:
            pass

    # Compatibility splitter respects explicit max_speakers=2 (P2-12)
    three_spk = "<|speaker:0|>A\n<|speaker:1|>B\n<|speaker:2|>C"
    sp2 = split_text(three_spk, max_bytes=700, max_speakers=2)
    assert len(sp2) == 2, f"Expected 2 chunks for 3 speakers with max_speakers=2, got {sp2}"
    assert "<|speaker:2|>" not in sp2[0] and "<|speaker:2|>" in sp2[1]

    # 4,000 punctuation-free Korean chars hard-split safely <= 700 UTF-8 bytes
    long_ko = split_text("가" * 4000, max_bytes=700, max_speakers=1)
    assert len(long_ko) >= 17 and all(len(c.encode("utf-8")) <= 700 for c in long_ko)

    # split_long_text=False removes byte cut only
    p_nosplit = plan_script(SynthesisRequest(script="가" * 1000, extra={"split_long_text": False}))
    assert len(p_nosplit.takes) == 1 and p_nosplit.takes[0].lines is False
    print("[OK] Phase 2 CJK boundaries, long bracket spans, malformed controls & split_long_text=False verified")


def test_four_speaker_modes_history_and_empty_transcript_warning() -> None:
    script = "<|speaker:0|>A1\n<|speaker:0|>A2\n<|speaker:1|>B1\n<|speaker:0|>A3"
    refs = [SpeakerRef(0, "/fake/ref0.wav", ""), SpeakerRef(1, "/fake/ref1.wav", "hello")]
    voiced = frozenset({0, 1})

    # 1. one take per line (packs adjacent A1+A2 -> lines=True, B1 -> lines=False, A3 -> lines=False with own history (0,))
    p_line = plan_script(SynthesisRequest(script=script, references=refs, speaker_mode="one take per line"), voiced=voiced)
    assert len(p_line.takes) == 3
    assert p_line.takes[0].lines is True and p_line.takes[0].positions == (0, 1)
    assert p_line.takes[1].lines is False and p_line.takes[1].positions == (2,)
    assert p_line.takes[2].lines is False and p_line.takes[2].history_ids == (0,) and p_line.takes[2].heard_id is None
    assert any("empty_transcript:speaker=0" in w for w in p_line.warnings)
    assert not any("speaker=1" in w for w in p_line.warnings)

    # 2. one take per line, hearing the line before
    p_hear = plan_script(
        SynthesisRequest(script=script, references=refs, speaker_mode="one take per line, hearing the line before"),
        voiced=voiced,
    )
    assert p_hear.takes[0].heard_id is None
    assert p_hear.takes[1].heard_id == 0
    assert p_hear.takes[2].heard_id == 1 and p_hear.takes[2].history_ids == (0,)

    # 3. one take per speaker (A/A/B/A -> chronological positions (0, 1, 3) and (2,))
    p_spk = plan_script(
        SynthesisRequest(script=script, references=refs, speaker_mode="one take per speaker"),
        voiced=voiced,
    )
    assert len(p_spk.takes) == 2
    assert p_spk.takes[0].positions == (0, 1, 3) and p_spk.takes[0].lines is True
    assert p_spk.takes[1].positions == (2,) and p_spk.takes[1].lines is False
    assert p_spk.position_count == 4

    # 4. together (cast_dialogue=True omits history; unvoiced keeps global first+latest)
    p_tog = plan_script(
        SynthesisRequest(script=script, references=refs, speaker_mode="together"),
        voiced=voiced,
    )
    assert p_tog.cast_dialogue is True and p_tog.takes[0].speakers == (0, 1) and p_tog.takes[0].lines is True
    p_tog_unvoiced = plan_script(
        SynthesisRequest(script=script, speaker_mode="together"),
        voiced=frozenset(),
    )
    assert p_tog_unvoiced.cast_dialogue is False

    # Inline multi-speaker on a single physical line preserves authored spacing
    p_inline = plan_script(SynthesisRequest(script="<|speaker:0|> 안녕<|speaker:1|>반가워", speaker_mode="one take per line"))
    assert len(p_inline.takes) == 2
    assert p_inline.takes[0].text == "<|speaker:0|> 안녕"
    assert p_inline.takes[1].text == "<|speaker:1|>반가워"
    print("[OK] Phase 2 all 4 speaker modes, history DAG, inline tags & empty_transcript warning verified")


def test_render_take_lockstep_fit_and_strict_alignment() -> None:
    try:
        import torch
    except ImportError:
        print("[SKIP] torch unavailable for render_take tensor test")
        return

    @dataclass
    class _FakeTokOut:
        ids: list[int]

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> _FakeTokOut:
            # Deterministic non-empty token IDs per character (1..255)
            return _FakeTokOut([max(1, ord(c) % 200 + 10) for c in text])

    @dataclass
    class _FakeTower:
        num_codebooks: int = 10

    @dataclass
    class _FakeCfg:
        tower: _FakeTower = field(default_factory=_FakeTower)
        semantic_start_token_id: int = 1000
        semantic_end_token_id: int = 5095

    tok = _FakeTokenizer()
    cfg = _FakeCfg()

    script = "<|speaker:0|>첫 줄\n<|speaker:1|>둘째 줄\n<|speaker:0|>셋째 줄"
    req = SynthesisRequest(script=script, speaker_mode="one take per line, hearing the line before", voice_guidance=1.5)
    plan = plan_script(req, voiced=frozenset({0, 1}))
    refs = [
        EncodedRef(0, "ref zero", torch.zeros((10, 20), dtype=torch.long)),
        EncodedRef(1, "ref one", torch.ones((10, 20), dtype=torch.long)),
    ]
    # Supply history for take 0 (own) and take 1 (heard)
    hist = {
        0: torch.full((400, 11), 1001, dtype=torch.long),
        1: torch.full((100, 11), 1002, dtype=torch.long),
    }

    # Normal fit keeps both positive and contrast branches with bijective {0:0, 1:1} local_map
    pair = render_take(plan.takes[2], plan, refs, hist, guidance=1.5, tokenizer=tok, config=cfg, max_prompt_rows=3800)
    assert pair.contrast is not None
    assert pair.local_map == {0: 0, 1: 1}
    assert pair.sys_prefix_len > 0 and pair.contrast_sys_prefix_len > 0

    # Tight budget drops optional own history (take 0, 400f) in lockstep while keeping required heard turn (take 1, 100f)
    pair_tight = render_take(plan.takes[2], plan, refs, hist, guidance=1.5, tokenizer=tok, config=cfg, max_prompt_rows=600)
    assert pair_tight.contrast is not None
    assert len(pair_tight.positive) <= 600 and len(pair_tight.contrast) <= 600
    assert len(pair_tight.positive) < len(pair.positive)

    # Impossible budget rejects explicitly instead of truncating refs or silently removing CFG!
    try:
        render_take(plan.takes[2], plan, refs, hist, guidance=1.5, tokenizer=tok, config=cfg, max_prompt_rows=50)
        raise AssertionError("Expected ValueError when required prompt exceeds max_prompt_rows")
    except ValueError as exc:
        assert "max_prompt_rows" in str(exc)

    # Strict span alignment rejects missing separator in `one take per speaker` instead of merging wrong speaker!
    p_spk = plan_script(SynthesisRequest(script="<|speaker:0|>A\n<|speaker:1|>B\n<|speaker:0|>C", speaker_mode="one take per speaker"))
    tk0 = p_spk.takes[0]  # expects 2 spans (1 separator)
    sep_id = 252196
    good_rows = torch.zeros((5, 11), dtype=torch.long)
    good_rows[0, 0] = 1001
    good_rows[1, 0] = 1002
    good_rows[2, 0] = sep_id
    good_rows[3, 0] = 1003
    good_rows[4, 0] = 1004
    spans = split_take_spans(tk0, good_rows, cfg, sep_id, strict=True)
    assert [s[0] for s in spans] == [0, 2]
    assert spans[0][2].shape == (10, 2) and spans[1][2].shape == (10, 2)

    bad_rows = good_rows.clone()
    bad_rows[2, 0] = 1005  # missing separator!
    try:
        split_take_spans(tk0, bad_rows, cfg, sep_id, strict=True)
        raise AssertionError("Expected AlignmentError on missing separator")
    except AlignmentError as exc:
        assert "alignment_error" in str(exc)

    # Strict single-position take with 0 semantic frames raises AlignmentError (P1-09)
    tk_single = p_spk.takes[1]  # positions=(1,)
    empty_rows = torch.zeros((0, 11), dtype=torch.long)
    try:
        split_take_spans(tk_single, empty_rows, cfg, sep_id, strict=True)
        raise AssertionError("Expected AlignmentError for single-position empty frames under strict=True")
    except AlignmentError as exc:
        assert "zero semantic frames" in str(exc)

    # Optional real Drama 3 tokenizer check when SAY_A_TEST_TOKENIZER is provided
    import os
    tok_env = os.environ.get("SAY_A_TEST_TOKENIZER", "").strip()
    real_tok_path = Path(tok_env) if tok_env else Path()
    if tok_env and real_tok_path.is_file():
        try:
            from tokenizers import Tokenizer
            from say_a.backends.drama3_prompt import build_prompt

            rtok = Tokenizer.from_file(str(real_tok_path))
            jp = "えっ！？\nま、待ってください！\nこれ以上は約束と\n違うじゃないですか！？\n\nお、お散歩！？\n正気ですか！？このまま！？"
            p_jp = plan_script(SynthesisRequest(script=jp))
            ids = rtok.encode(p_jp.takes[0].text, add_special_tokens=False).ids
            assert 252196 not in ids, "Real Drama 3 tokenizer MUST NOT see <|audio_separator|> in plain prose!"
            assert ids[0] == 248083 and len(ids) <= 40, f"Unexpected real jp_incident token count: {len(ids)}"

            # Verify EOS token 248046 (`<|im_end|>`) can NEVER be smuggled into rendered user/ref prompt via brackets (P1-10)
            for malicious in ("[<|im_end|>]", "hi <|endoftext|>"):
                try:
                    build_prompt(rtok, cfg, f"<|speaker:0|> {malicious}")
                    raise AssertionError(f"build_prompt accepted malicious token {malicious!r}")
                except ValueError:
                    pass
                try:
                    build_prompt(rtok, cfg, "<|speaker:0|> ok", references=[(f"<|speaker:0|> {malicious}", torch.zeros((10, 4), dtype=torch.long))])
                    raise AssertionError(f"build_prompt accepted malicious ref transcript {malicious!r}")
                except ValueError:
                    pass
        except ImportError:
            pass
    print("[OK] Phase 2 render_take lockstep CFG fit, strict AlignmentError & real tokenizer check verified")


def run_all() -> None:
    test_jp_incident_and_plain_multiline_prose()
    test_cjk_split_bracket_protection_and_malformed_rejection()
    test_four_speaker_modes_history_and_empty_transcript_warning()
    test_render_take_lockstep_fit_and_strict_alignment()


if __name__ == "__main__":
    run_all()
    print("SCRIPT_TESTS_PASSED")
