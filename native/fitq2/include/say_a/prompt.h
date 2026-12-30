// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include "say_a/config.h"
#include "say_a/tokenizer.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace say_a::fitq2 {

constexpr int kMaxSpeakerId = 15;
constexpr int32_t kLineHeadIds[2] = {198, 252196};

struct ReferenceTurn {
    std::string text;
    // Audio codes layout: [num_codebooks, frames] row-major (codes[cb * frames + t]).
    std::vector<int32_t> codes;
    int frames = 0;
    int num_codebooks = 10;
    // Optional explicit speaker slot (0..kMaxSpeakerId), or -1 to infer from text tag / default 0.
    int speaker_id = -1;
};

struct DialogueTake {
    int speaker_id = 0;
    // Text ready for single-speaker isolated synthesis (<|speaker:0|> ... when structured).
    std::string text;
};

struct ScriptPlan {
    // True when script contains explicit <|speaker:N|> or <|audio_separator|> outside [...] spans.
    bool is_structured = false;
    std::vector<DialogueTake> takes;
};

struct HistoryTurn {
    std::string text;
    // Pre-encoded frame rows: [rows, 1 + num_codebooks] row-major.
    std::vector<int64_t> frames;
    int rows = 0;
};

struct PromptFrames {
    int rows = 0;
    int cols = 11;           // 1 + num_codebooks
    int sys_prefix_len = 0;  // Exact system-turn boundary when references are present
    std::vector<int64_t> data; // flat [rows * cols]
};

// Reject unauthorized model special/boundary tokens everywhere (exact port of drama3_prompt.py).
void validate_text_controls(
    std::string_view text,
    bool allow_speaker,
    bool allow_separator,
    bool allow_brackets,
    const char* context
);

// Extract first valid <|speaker:N|> ID outside [...] bracket spans, or default_sid if absent.
int extract_speaker_id(std::string_view text, int default_sid = -1) noexcept;

// Normalize a reference transcript to speaker 0 (<|speaker:0|> or <|speaker:0|> text).
std::string format_ref_text_as_speaker_0(std::string_view text);

// Plan single-speaker (auto-chunked when oversized) or multi-speaker dialogue into isolated
// per-speaker takes ("one take per line", matching say_a/backends/drama3/script.py).
ScriptPlan plan_dialogue_takes(
    std::string_view text,
    size_t max_take_bytes = 700,
    size_t max_takes = 32
);

// Select only the references belonging to speaker_id and retag them to <|speaker:0|>.
// When is_structured == false (plain single-speaker), copies all_refs and normalizes each transcript to <|speaker:0|>.
std::vector<ReferenceTurn> select_refs_for_speaker(
    const std::vector<ReferenceTurn>& all_refs,
    int speaker_id,
    bool is_structured
);

// Build `[rows, 1 + num_codebooks]` int64 Drama 3 `reference-bracket-v1` prompt tensor
// with exact segment-by-segment tokenization parity against drama3_prompt.py!
PromptFrames build_drama3_prompt(
    const Qwen3Tokenizer& tokenizer,
    const Drama3Config& cfg,
    std::string_view text,
    const std::vector<ReferenceTurn>& references = {},
    const std::vector<HistoryTurn>& history = {}
);

} // namespace say_a::fitq2
