// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Milestone M1-A Parity Test:
//   Verifies 100% bit-exact token ID & prompt frame parity against HuggingFace `tokenizers`
//   and Python `drama3_prompt.py` using `fitq2_m1_golden_tokenizer.json`.

#include "say_a/config.h"
#include "say_a/prompt.h"
#include "say_a/safetensors.h"
#include "say_a/tokenizer.h"
#include "yyjson.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace say_a::fitq2;
namespace fs = std::filesystem;
using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

std::string read_text(const fs::path& p) {
    std::ifstream ifs(normalize_win32_long_path(p), std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open: " + path_to_utf8(p));
    const auto sz = ifs.tellg();
    std::string s(static_cast<size_t>(sz), '\0');
    ifs.seekg(0);
    ifs.read(s.data(), sz);
    return s;
}

void verify_prompt_match(const PromptFrames& got, yyjson_val* exp_obj, const char* label) {
    const int exp_rows = yyjson_get_int(yyjson_obj_get(exp_obj, "rows"));
    const int exp_cols = yyjson_get_int(yyjson_obj_get(exp_obj, "cols"));
    const int exp_sys = yyjson_get_int(yyjson_obj_get(exp_obj, "sys_prefix_len"));
    yyjson_val* flat = yyjson_obj_get(exp_obj, "flat");
    if (got.rows != exp_rows || got.cols != exp_cols || got.sys_prefix_len != exp_sys) {
        throw std::runtime_error(
            std::string(label) + " shape/prefix mismatch: got (" + std::to_string(got.rows) + "," +
            std::to_string(got.cols) + " sys=" + std::to_string(got.sys_prefix_len) + ") vs exp (" +
            std::to_string(exp_rows) + "," + std::to_string(exp_cols) + " sys=" + std::to_string(exp_sys) + ")"
        );
    }
    const size_t n = yyjson_arr_size(flat);
    if (got.data.size() != n) throw std::runtime_error(std::string(label) + " flat size mismatch");
    for (size_t i = 0; i < n; ++i) {
        const int64_t ev = yyjson_get_sint(yyjson_arr_get(flat, i));
        if (got.data[i] != ev) {
            throw std::runtime_error(
                std::string(label) + " mismatch at flat[" + std::to_string(i) + "]: got " +
                std::to_string(got.data[i]) + " vs exp " + std::to_string(ev)
            );
        }
    }
}

int run_main(const fs::path& ckpt_dir, const fs::path& golden_path) {
    const auto t0 = std::chrono::steady_clock::now();
    Drama3Config cfg = Drama3Config::load_from_file(ckpt_dir / "config.json");
    if (cfg.text.num_hidden_layers != 40 || cfg.tower.num_codebooks != 10) {
        throw std::runtime_error("Unexpected Drama3Config values");
    }

    Qwen3Tokenizer tok;
    tok.load_from_file(ckpt_dir / "tokenizer.json");
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0
    ).count();
    std::cout << std::fixed << std::setprecision(1)
              << "Loaded config.json + tokenizer.json (vocab=" << tok.vocab_size()
              << ", added=" << tok.added_tokens_count() << ") in " << load_ms << " ms\n";

    // Check control validation rejections
    {
        bool threw = false;
        try { validate_text_controls("hello <|im_end|>", true, true, true, "test"); }
        catch (const std::invalid_argument&) { threw = true; }
        if (!threw) throw std::runtime_error("validate_text_controls failed to reject <|im_end|>");
    }

    if (golden_path.empty()) {
        std::cout << "No --golden fixture provided; running built-in smoke check.\n";
        auto ids = tok.encode("Text: ");
        if (ids.size() != 3 || ids[0] != 1138 || ids[1] != 25 || ids[2] != 220) {
            throw std::runtime_error("Built-in smoke check failed for 'Text: '");
        }
        std::cout << "M1A_TOKENIZER_SMOKE_PASSED\n";
        return 0;
    }

    std::string graw = read_text(golden_path);
    JsonDoc gdoc{yyjson_read(graw.data(), graw.size(), 0), &yyjson_doc_free};
    if (!gdoc) throw std::runtime_error("Invalid golden JSON");
    yyjson_val* groot = yyjson_doc_get_root(gdoc.get());

    // 1. Verify all tokenizer golden cases
    yyjson_val* tcases = yyjson_obj_get(groot, "tokenizer_cases");
    size_t n_cases = yyjson_arr_size(tcases);
    for (size_t i = 0; i < n_cases; ++i) {
        yyjson_val* c = yyjson_arr_get(tcases, i);
        yyjson_val* tv = yyjson_obj_get(c, "text");
        yyjson_val* iv = yyjson_obj_get(c, "ids");
        std::string_view text(yyjson_get_str(tv), yyjson_get_len(tv));
        std::vector<int32_t> got = tok.encode(text);
        const size_t exp_n = yyjson_arr_size(iv);
        bool match = (got.size() == exp_n);
        if (match) {
            for (size_t j = 0; j < exp_n; ++j) {
                if (got[j] != static_cast<int32_t>(yyjson_get_sint(yyjson_arr_get(iv, j)))) {
                    match = false;
                    break;
                }
            }
        }
        if (!match) {
            std::cerr << "MISMATCH on case #" << i << " text='" << text << "'\n  got (" << got.size() << "):";
            for (int32_t x : got) std::cerr << " " << x;
            std::cerr << "\n  exp (" << exp_n << "):";
            for (size_t j = 0; j < exp_n; ++j) std::cerr << " " << yyjson_get_sint(yyjson_arr_get(iv, j));
            std::cerr << "\n";
            return 1;
        }
    }
    std::cout << "[M1-A] Tokenizer golden parity: PASS (" << n_cases << "/" << n_cases << " exact 0-diff)\n";

    // 2. Verify prompt_no_ref
    PromptFrames p_no = build_drama3_prompt(tok, cfg, "<|speaker:0|> Hello world!");
    verify_prompt_match(p_no, yyjson_obj_get(groot, "prompt_no_ref"), "prompt_no_ref");

    // 3. Verify prompt_full (2 refs + 1 history turn + multi-speaker separator)
    ReferenceTurn r1;
    r1.text = "<|speaker:0|> 안녕하세요! [chuckles]";
    r1.frames = 5;
    r1.num_codebooks = 10;
    r1.codes.resize(10 * 5);
    for (int cb = 0; cb < 10; ++cb) {
        for (int t = 0; t < 5; ++t) r1.codes[cb * 5 + t] = t % 4096;
    }
    ReferenceTurn r2;
    r2.text = "<|speaker:1|> こんにちは！";
    r2.frames = 3;
    r2.num_codebooks = 10;
    r2.codes.resize(10 * 3);
    for (int cb = 0; cb < 10; ++cb) {
        for (int t = 0; t < 3; ++t) r2.codes[cb * 3 + t] = (t * 7 + 3) % 4096;
    }
    HistoryTurn ht;
    ht.text = "<|speaker:0|> 이전 대화입니다.";
    ht.rows = 4;
    ht.frames.resize(4 * 11, 0);
    const int base_vals[4] = {10, 20, 30, 40};
    for (int r = 0; r < 4; ++r) {
        ht.frames[r * 11 + 0] = static_cast<int64_t>(cfg.semantic_start_token_id) + base_vals[r];
        for (int cb = 0; cb < 10; ++cb) {
            ht.frames[r * 11 + 1 + cb] = base_vals[r] + cb;
        }
    }
    PromptFrames p_full = build_drama3_prompt(
        tok, cfg,
        "<|speaker:0|> 테스트 문장입니다.\n<|audio_separator|>\n<|speaker:1|> 두 번째 화자입니다.",
        {r1, r2},
        {ht}
    );
    verify_prompt_match(p_full, yyjson_obj_get(groot, "prompt_full"), "prompt_full");
    std::cout << "[M1-A] Drama 3 reference-bracket-v1 prompt parity: PASS (24x11 & 107x11 0-diff)\n";
    std::cout << "M1A_TOKENIZER_AND_PROMPT_100PCT_PARITY_PASSED\n";
    return 0;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    try {
        fs::path ckpt, golden;
        for (int i = 1; i + 1 < argc; ++i) {
            std::wstring a = argv[i];
            if (a == L"--ckpt") ckpt = argv[i + 1];
            else if (a == L"--golden") golden = argv[i + 1];
        }
        if (ckpt.empty()) {
            if (const wchar_t* e = _wgetenv(L"SAY_A_TEST_CKPT")) if (*e) ckpt = e;
        }
        if (ckpt.empty()) {
            if (const wchar_t* e = _wgetenv(L"SAY_A_TEST_MODEL")) if (*e) ckpt = e;
        }
        if (golden.empty()) {
            if (const wchar_t* gd = _wgetenv(L"SAY_A_TEST_GOLDEN_DIR")) {
                if (*gd) {
                    fs::path cand = fs::path(gd) / "fitq2_m1_golden_tokenizer.json";
                    if (fs::exists(normalize_win32_long_path(cand))) golden = cand;
                }
            }
        }
        if (ckpt.empty() || !fs::exists(normalize_win32_long_path(ckpt))) {
            std::cout << "Skipping M1-A tokenizer parity (pass --ckpt <dir> or set SAY_A_TEST_MODEL)\n";
            return 0;
        }
        return run_main(ckpt, golden);
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << "\n";
        return 1;
    }
}
#else
int main(int argc, char** argv) {
    try {
        fs::path ckpt, golden;
        for (int i = 1; i + 1 < argc; ++i) {
            std::string a = argv[i];
            if (a == "--ckpt") ckpt = argv[i + 1];
            else if (a == "--golden") golden = argv[i + 1];
        }
        if (ckpt.empty()) {
            if (const char* e = std::getenv("SAY_A_TEST_CKPT")) if (*e) ckpt = e;
        }
        if (ckpt.empty()) {
            if (const char* e = std::getenv("SAY_A_TEST_MODEL")) if (*e) ckpt = e;
        }
        if (golden.empty()) {
            if (const char* gd = std::getenv("SAY_A_TEST_GOLDEN_DIR")) {
                if (*gd) {
                    fs::path cand = fs::path(gd) / "fitq2_m1_golden_tokenizer.json";
                    if (fs::exists(cand)) golden = cand;
                }
            }
        }
        if (ckpt.empty() || !fs::exists(ckpt)) {
            std::cout << "Skipping M1-A tokenizer parity (pass --ckpt <dir> or set SAY_A_TEST_MODEL)\n";
            return 0;
        }
        return run_main(ckpt, golden);
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << "\n";
        return 1;
    }
}
#endif
