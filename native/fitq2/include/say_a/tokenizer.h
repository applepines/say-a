// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace say_a::fitq2 {

// Pure C++20 Qwen3-Next BPE tokenizer with 100% HuggingFace tokenizer.json parity:
//   raw added_tokens longest-match trie -> Unicode NFC (utf8proc) -> Qwen3.5 regex -> ByteLevel BPE.
class Qwen3Tokenizer {
public:
    Qwen3Tokenizer();
    ~Qwen3Tokenizer();

    Qwen3Tokenizer(Qwen3Tokenizer&&) noexcept;
    Qwen3Tokenizer& operator=(Qwen3Tokenizer&&) noexcept;
    Qwen3Tokenizer(const Qwen3Tokenizer&) = delete;
    Qwen3Tokenizer& operator=(const Qwen3Tokenizer&) = delete;

    void load_from_file(const std::filesystem::path& tokenizer_json_path);

    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;

    size_t vocab_size() const noexcept;
    size_t added_tokens_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace say_a::fitq2
