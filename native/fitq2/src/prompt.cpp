// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/prompt.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <stdexcept>

namespace say_a::fitq2 {
namespace {

constexpr const char* kReservedSpecials[] = {
    "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
};

bool parse_speaker_body(std::string_view body, int& out_sid) noexcept {
    constexpr std::string_view prefix = "speaker:";
    if (body.size() <= prefix.size() || body.substr(0, prefix.size()) != prefix) return false;
    std::string_view digits = body.substr(prefix.size());
    if (digits.size() > 1 && digits.front() == '0') return false; // Reject noncanonical leading zeros (e.g. speaker:01)
    for (unsigned char c : digits) {
        if (!std::isdigit(c)) return false;
    }
    int v = -1;
    auto r = std::from_chars(digits.data(), digits.data() + digits.size(), v);
    if (r.ec != std::errc() || r.ptr != digits.data() + digits.size()) return false;
    out_sid = v;
    return true;
}

void append_text_segment(
    const Qwen3Tokenizer& tok,
    std::string_view seg,
    int cols,
    std::vector<int64_t>& out,
    int& rows
) {
    if (seg.empty()) return;
    std::vector<int32_t> ids = tok.encode(seg);
    if (ids.empty()) return;
    const size_t base = out.size();
    out.resize(base + ids.size() * static_cast<size_t>(cols), 0);
    for (size_t i = 0; i < ids.size(); ++i) {
        out[base + i * static_cast<size_t>(cols)] = static_cast<int64_t>(ids[i]);
    }
    rows += static_cast<int>(ids.size());
}

void append_audio_codes(
    const ReferenceTurn& ref,
    int32_t sem_start,
    int num_cb,
    std::vector<int64_t>& out,
    int& rows
) {
    if (ref.frames <= 0) return;
    if (ref.num_codebooks != num_cb ||
        ref.codes.size() != static_cast<size_t>(num_cb) * static_cast<size_t>(ref.frames)) {
        throw std::runtime_error("ReferenceTurn codes shape mismatch");
    }
    const int cols = 1 + num_cb;
    const size_t base = out.size();
    out.resize(base + static_cast<size_t>(ref.frames) * static_cast<size_t>(cols), 0);
    for (int t = 0; t < ref.frames; ++t) {
        int64_t* row = out.data() + base + static_cast<size_t>(t) * static_cast<size_t>(cols);
        const int64_t c0 = static_cast<int64_t>(ref.codes[static_cast<size_t>(t)]);
        row[0] = static_cast<int64_t>(sem_start) + c0;
        for (int cb = 0; cb < num_cb; ++cb) {
            row[1 + cb] = static_cast<int64_t>(ref.codes[static_cast<size_t>(cb) * static_cast<size_t>(ref.frames) + static_cast<size_t>(t)]);
        }
    }
    rows += ref.frames;
}

} // namespace

void validate_text_controls(
    std::string_view text,
    bool allow_speaker,
    bool allow_separator,
    bool allow_brackets,
    const char* context
) {
    for (const char* res : kReservedSpecials) {
        const size_t p = text.find(res);
        if (p != std::string_view::npos) {
            throw std::invalid_argument(
                std::string("Forbidden reserved model token '") + res + "' in " + context +
                " at offset " + std::to_string(p)
            );
        }
    }

    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const char ch = text[i];
        if (allow_brackets && ch == '[') {
            const size_t close = text.find(']', i + 1);
            if (close != std::string_view::npos) {
                std::string_view inner = text.substr(i + 1, close - (i + 1));
                if (inner.find('\n') == std::string_view::npos) {
                    if (inner.find("<|") != std::string_view::npos || inner.find("|>") != std::string_view::npos) {
                        throw std::invalid_argument(
                            std::string("Forbidden control token syntax inside bracket span in ") + context
                        );
                    }
                    i = close + 1;
                    continue;
                }
            }
        }
        if (ch == '<' && i + 1 < n && text[i + 1] == '|') {
            const size_t close = text.find("|>", i + 2);
            if (close == std::string_view::npos) {
                throw std::invalid_argument(
                    std::string("Malformed unclosed control token in ") + context + " at offset " + std::to_string(i)
                );
            }
            std::string_view body = text.substr(i + 2, close - (i + 2));
            if (body == "audio_separator" && allow_separator) {
                i = close + 2;
                continue;
            }
            int sid = -1;
            if (parse_speaker_body(body, sid) && allow_speaker) {
                if (sid >= 0 && sid <= kMaxSpeakerId) {
                    i = close + 2;
                    continue;
                }
                throw std::invalid_argument(
                    std::string("Speaker ID out of range in ") + context + ": " + std::to_string(sid)
                );
            }
            throw std::invalid_argument(
                std::string("Forbidden control token '") + std::string(text.substr(i, close + 2 - i)) +
                "' in " + context
            );
        }
        ++i;
    }
}

PromptFrames build_drama3_prompt(
    const Qwen3Tokenizer& tokenizer,
    const Drama3Config& cfg,
    std::string_view text,
    const std::vector<ReferenceTurn>& references,
    const std::vector<HistoryTurn>& history
) {
    const int num_cb = cfg.tower.num_codebooks;
    const int cols = 1 + num_cb;
    PromptFrames out;
    out.cols = cols;

    auto add_seg = [&](std::string_view s) {
        append_text_segment(tokenizer, s, cols, out.data, out.rows);
    };

    // 1. System turn (segment-exact tokenization matching drama3_prompt.py!)
    if (!references.empty()) {
        add_seg("<|im_start|>system\n");
        add_seg("convert the provided text to speech reference to the following:\n\n");
        for (size_t idx = 0; idx < references.size(); ++idx) {
            const auto& ref = references[idx];
            validate_text_controls(ref.text, true, false, true, "reference.transcript");
            add_seg("[Reference " + std::to_string(idx + 1) + "]\n");
            add_seg("Text: ");
            add_seg(ref.text);
            add_seg("\nSpeech: ");
            append_audio_codes(ref, cfg.semantic_start_token_id, num_cb, out.data, out.rows);
            if (idx + 1 < references.size()) {
                add_seg("\n\n");
            }
        }
        add_seg("<|im_end|>\n");
        out.sys_prefix_len = out.rows;
    } else {
        add_seg("<|im_start|>system\n");
        add_seg("convert the provided text to speech");
        add_seg("<|im_end|>\n");
        out.sys_prefix_len = 0;
    }

    // 2. Optional multi-turn history
    for (const auto& turn : history) {
        validate_text_controls(turn.text, true, true, true, "history.text");
        add_seg("<|im_start|>user\n");
        add_seg(turn.text);
        add_seg("<|im_end|>\n");
        add_seg("<|im_start|>assistant\n<|voice|>");
        if (turn.rows > 0) {
            if (turn.frames.size() != static_cast<size_t>(turn.rows) * static_cast<size_t>(cols)) {
                throw std::runtime_error("HistoryTurn frames shape mismatch");
            }
            out.data.insert(out.data.end(), turn.frames.begin(), turn.frames.end());
            out.rows += turn.rows;
        }
        add_seg("<|im_end|>\n");
    }

    // 3. Current user turn + open assistant voice generation
    validate_text_controls(text, true, true, true, "user.text");
    add_seg("<|im_start|>user\n");
    add_seg(text);
    add_seg("<|im_end|>\n");
    add_seg("<|im_start|>assistant\n<|voice|>");

    return out;
}

namespace {

std::string_view trim_ws_view(std::string_view sv) noexcept {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\n' || sv[b] == '\r')) ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\n' || sv[e - 1] == '\r')) --e;
    return sv.substr(b, e - b);
}

// Match single-line `[...]` acting/style bracket span starting at text[pos]. Returns closing index or npos.
size_t match_bracket_span(std::string_view text, size_t pos) noexcept {
    if (pos >= text.size() || text[pos] != '[') return std::string_view::npos;
    const size_t close = text.find(']', pos + 1);
    if (close == std::string_view::npos) return std::string_view::npos;
    if (text.substr(pos + 1, close - (pos + 1)).find('\n') != std::string_view::npos) {
        return std::string_view::npos;
    }
    return close;
}

// Match `<|...|>` starting at text[pos]. Sets out_end = close + 2, out_is_sep, out_sid.
bool match_pipe_control(
    std::string_view text,
    size_t pos,
    size_t& out_end,
    bool& out_is_sep,
    int& out_sid
) noexcept {
    out_end = pos;
    out_is_sep = false;
    out_sid = -1;
    if (pos + 4 > text.size() || text[pos] != '<' || text[pos + 1] != '|') return false;
    const size_t close = text.find("|>", pos + 2);
    if (close == std::string_view::npos) return false;
    std::string_view body = text.substr(pos + 2, close - (pos + 2));
    if (body == "audio_separator") {
        out_end = close + 2;
        out_is_sep = true;
        return true;
    }
    int sid = -1;
    if (parse_speaker_body(body, sid) && sid >= 0 && sid <= kMaxSpeakerId) {
        out_end = close + 2;
        out_sid = sid;
        return true;
    }
    return false;
}

} // namespace

int extract_speaker_id(std::string_view text, int default_sid) noexcept {
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const size_t br_end = match_bracket_span(text, i);
        if (br_end != std::string_view::npos) {
            i = br_end + 1;
            continue;
        }
        size_t ctrl_end = i;
        bool is_sep = false;
        int sid = -1;
        if (match_pipe_control(text, i, ctrl_end, is_sep, sid)) {
            if (!is_sep && sid >= 0) return sid;
            i = ctrl_end;
            continue;
        }
        ++i;
    }
    return default_sid;
}

std::string format_ref_text_as_speaker_0(std::string_view text) {
    // Strip ALL <|speaker:N|> control tags outside [...] brackets and emit exactly one canonical <|speaker:0|> prefix.
    std::string_view sv = trim_ws_view(text);
    std::string body;
    body.reserve(sv.size());
    const size_t n = sv.size();
    size_t i = 0;
    size_t ctrl_end = 0;
    bool is_sep = false;
    int sid = -1;
    while (i < n) {
        const size_t br_end = match_bracket_span(sv, i);
        if (br_end != std::string_view::npos) {
            body.append(sv.data() + i, br_end + 1 - i);
            i = br_end + 1;
            continue;
        }
        if (match_pipe_control(sv, i, ctrl_end, is_sep, sid) && !is_sep && sid >= 0) {
            i = ctrl_end;
            // Collapse redundant spaces left behind by removed speaker tags.
            while (i < n && (sv[i] == ' ' || sv[i] == '\t')) {
                if (!body.empty() && body.back() != ' ' && body.back() != '\t' && body.back() != '\n') {
                    body.push_back(' ');
                }
                ++i;
            }
            continue;
        }
        body.push_back(sv[i]);
        ++i;
    }
    std::string_view trimmed = trim_ws_view(body);
    if (trimmed.empty()) {
        return "<|speaker:0|>";
    }
    std::string out;
    out.reserve(trimmed.size() + 14);
    out += "<|speaker:0|> ";
    out.append(trimmed.data(), trimmed.size());
    return out;
}

// UTF-8 safe, [...] bracket-preserving byte-budget splitter (C++ port of drama3/script.py).
std::vector<std::string> split_body_to_byte_budget(std::string_view body, size_t avail_bytes) {
    struct Unit {
        size_t start;
        size_t len;
        bool is_bracket;
    };
    std::vector<Unit> units;
    const size_t n = body.size();
    size_t i = 0;
    while (i < n) {
        const size_t br_end = match_bracket_span(body, i);
        if (br_end != std::string_view::npos) {
            units.push_back(Unit{i, br_end + 1 - i, true});
            i = br_end + 1;
            continue;
        }
        const unsigned char b = static_cast<unsigned char>(body[i]);
        size_t clen = 1;
        if ((b & 0x80u) == 0) clen = 1;
        else if ((b & 0xE0u) == 0xC0u && i + 1 < n) clen = 2;
        else if ((b & 0xF0u) == 0xE0u && i + 2 < n) clen = 3;
        else if ((b & 0xF8u) == 0xF0u && i + 3 < n) clen = 4;
        units.push_back(Unit{i, clen, false});
        i += clen;
    }

    auto is_ws_unit = [&](const Unit& u) -> bool {
        if (u.is_bracket || u.len != 1) return false;
        const char c = body[u.start];
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    auto is_cjk_punct = [&](const Unit& u) -> bool {
        if (u.is_bracket || u.len != 3) return false;
        std::string_view sv = body.substr(u.start, 3);
        return sv == "\xE3\x80\x82" || sv == "\xEF\xBC\x81" || sv == "\xEF\xBC\x9F"; // 。！？
    };
    auto is_latin_punct = [&](const Unit& u) -> bool {
        if (u.is_bracket || u.len != 1) return false;
        const char c = body[u.start];
        return c == '.' || c == '!' || c == '?';
    };

    size_t u_begin = 0;
    size_t u_end = units.size();
    while (u_begin < u_end && is_ws_unit(units[u_begin])) ++u_begin;
    while (u_end > u_begin && is_ws_unit(units[u_end - 1])) --u_end;

    std::vector<std::string> pieces;
    size_t pos = u_begin;
    while (pos < u_end) {
        while (pos < u_end && is_ws_unit(units[pos])) ++pos;
        if (pos >= u_end) break;

        size_t cur_bytes = 0;
        size_t end = pos;
        size_t best_para = 0, best_line = 0, best_sent = 0, best_space = 0;

        while (end < u_end) {
            const Unit& u = units[end];
            if (cur_bytes + u.len > avail_bytes) break;
            cur_bytes += u.len;
            ++end;

            if (!u.is_bracket && end < u_end) {
                if (u.len == 1 && body[u.start] == '\n') {
                    if (end >= pos + 2 && !units[end - 2].is_bracket &&
                        units[end - 2].len == 1 && body[units[end - 2].start] == '\n') {
                        best_para = end;
                    } else {
                        best_line = end;
                    }
                } else if (is_cjk_punct(u)) {
                    best_sent = end;
                } else if (is_latin_punct(u) && is_ws_unit(units[end])) {
                    best_sent = end;
                } else if (is_ws_unit(u)) {
                    best_space = end;
                }
            }
        }

        if (end == pos) {
            throw std::invalid_argument(
                "unsplittable bracket span exceeds maximum chunk byte budget (" +
                std::to_string(units[pos].len) + " > " + std::to_string(avail_bytes) + " bytes)");
        }

        size_t cut = end;
        if (end < u_end) {
            if (best_para > pos) cut = best_para;
            else if (best_line > pos) cut = best_line;
            else if (best_sent > pos) cut = best_sent;
            else if (best_space > pos) cut = best_space;
        }

        const size_t b0 = units[pos].start;
        const size_t b1 = units[cut - 1].start + units[cut - 1].len;
        std::string_view piece = trim_ws_view(body.substr(b0, b1 - b0));
        if (!piece.empty()) pieces.emplace_back(piece);
        pos = cut;
    }
    return pieces;
}

ScriptPlan plan_dialogue_takes(std::string_view text, size_t max_take_bytes, size_t max_takes) {
    validate_text_controls(text, true, true, true, "user.text");
    if (max_take_bytes < 64) max_take_bytes = 64;

    if (trim_ws_view(text).empty()) {
        throw std::invalid_argument("text must not be blank");
    }

    // Normalize \r\n and \r to \n so line splitting is OS-independent.
    std::string norm;
    norm.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r') {
            if (i + 1 < text.size() && text[i + 1] == '\n') ++i;
            norm.push_back('\n');
        } else {
            norm.push_back(text[i]);
        }
    }

    // Pass 1: Detect explicit speaker/separator structure outside [...] spans.
    bool has_structure = false;
    {
        const size_t n = norm.size();
        size_t i = 0;
        while (i < n) {
            const size_t br_end = match_bracket_span(norm, i);
            if (br_end != std::string_view::npos) {
                i = br_end + 1;
                continue;
            }
            size_t ctrl_end = i;
            bool is_sep = false;
            int sid = -1;
            if (match_pipe_control(norm, i, ctrl_end, is_sep, sid)) {
                has_structure = true;
                break;
            }
            ++i;
        }
    }

    ScriptPlan plan;
    if (!has_structure) {
        plan.is_structured = false;
        if (norm.size() <= max_take_bytes) {
            plan.takes.push_back(DialogueTake{0, std::move(norm)});
        } else {
            auto chunks = split_body_to_byte_budget(norm, max_take_bytes);
            if (chunks.empty()) throw std::invalid_argument("text must not be blank");
            for (auto& c : chunks) {
                plan.takes.push_back(DialogueTake{0, std::move(c)});
            }
        }
        if (max_takes > 0 && plan.takes.size() > max_takes) {
            throw std::invalid_argument(
                "script exceeds maximum takes per request (" + std::to_string(max_takes) + ")");
        }
        return plan;
    }

    // Pass 2: Extract logical (speaker_id, body) lines matching drama3/script.py semantics.
    plan.is_structured = true;
    std::vector<std::pair<int, std::string>> logical_lines;
    int cur_spk = 0;
    std::string cur_body;

    auto commit_line = [&]() {
        std::string_view trimmed = trim_ws_view(cur_body);
        if (!trimmed.empty()) {
            logical_lines.emplace_back(cur_spk, std::string(trimmed));
        }
        cur_body.clear();
    };

    const size_t n = norm.size();
    size_t i = 0;
    while (i < n) {
        const size_t br_end = match_bracket_span(norm, i);
        if (br_end != std::string_view::npos) {
            cur_body.append(norm.data() + i, br_end + 1 - i);
            i = br_end + 1;
            continue;
        }
        size_t ctrl_end = i;
        bool is_sep = false;
        int sid = -1;
        if (match_pipe_control(norm, i, ctrl_end, is_sep, sid)) {
            commit_line();
            if (!is_sep && sid >= 0) {
                cur_spk = sid;
            }
            i = ctrl_end;
            continue;
        }
        if (norm[i] == '\n') {
            commit_line();
            ++i;
            continue;
        }
        cur_body.push_back(norm[i]);
        ++i;
    }
    commit_line();

    if (logical_lines.empty()) {
        throw std::invalid_argument("dialogue script contains no speakable text");
    }

    // Expand any single oversized line at safe UTF-8/bracket boundaries before packing (P1-08).
    constexpr std::string_view kSpk0Prefix = "<|speaker:0|> ";
    const size_t body_budget = (max_take_bytes > kSpk0Prefix.size() + 32)
                                   ? (max_take_bytes - kSpk0Prefix.size())
                                   : 32u;
    std::vector<std::pair<int, std::string>> expanded_lines;
    for (const auto& [spk, body] : logical_lines) {
        if (body.size() <= body_budget) {
            expanded_lines.emplace_back(spk, body);
        } else {
            auto parts = split_body_to_byte_budget(body, body_budget);
            for (auto& pt : parts) {
                expanded_lines.emplace_back(spk, std::move(pt));
            }
        }
    }

    // Pass 3: Pack adjacent lines of the SAME speaker up to max_take_bytes; split on speaker change.
    int pack_spk = -1;
    std::string pack_body;

    auto flush_pack = [&]() {
        if (pack_body.empty()) return;
        DialogueTake tk;
        tk.speaker_id = pack_spk;
        tk.text.reserve(kSpk0Prefix.size() + pack_body.size());
        tk.text.append(kSpk0Prefix);
        tk.text.append(pack_body);
        plan.takes.push_back(std::move(tk));
        pack_body.clear();
        pack_spk = -1;
    };

    for (const auto& [spk, body] : expanded_lines) {
        if (!pack_body.empty() && spk == pack_spk &&
            (kSpk0Prefix.size() + pack_body.size() + 1 + body.size() <= max_take_bytes)) {
            pack_body.push_back('\n');
            pack_body.append(body);
        } else {
            flush_pack();
            pack_spk = spk;
            pack_body = body;
        }
    }
    flush_pack();

    if (max_takes > 0 && plan.takes.size() > max_takes) {
        throw std::invalid_argument(
            "dialogue script exceeds maximum takes per request (" + std::to_string(max_takes) + ")");
    }
    return plan;
}

std::vector<ReferenceTurn> select_refs_for_speaker(
    const std::vector<ReferenceTurn>& all_refs,
    int speaker_id,
    bool is_structured
) {
    if (!is_structured) {
        // Always bind single-speaker references to <|speaker:0|> to match Drama 3 voice-cloning format.
        std::vector<ReferenceTurn> normalized;
        normalized.reserve(all_refs.size());
        for (const auto& ref : all_refs) {
            ReferenceTurn copy = ref;
            copy.speaker_id = 0;
            copy.text = format_ref_text_as_speaker_0(ref.text);
            normalized.push_back(std::move(copy));
        }
        return normalized;
    }
    std::vector<ReferenceTurn> filtered;
    for (const auto& ref : all_refs) {
        const int owner = (ref.speaker_id >= 0) ? ref.speaker_id : extract_speaker_id(ref.text, 0);
        if (owner != speaker_id) continue;
        ReferenceTurn copy = ref;
        copy.speaker_id = 0;
        copy.text = format_ref_text_as_speaker_0(ref.text);
        filtered.push_back(std::move(copy));
    }
    return filtered;
}

} // namespace say_a::fitq2
