// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/tokenizer.h"
#include "say_a/safetensors.h"
#include "bpe-core.h"
#include "utf8proc.h"
#include "yyjson.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace say_a::fitq2 {
namespace {

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

// Compact byte-level trie for O(len(text)) longest-match added_tokens scanning.
struct AddedTokenTrie {
    struct Node {
        int32_t token_id = -1;
        std::vector<std::pair<uint8_t, int32_t>> next;

        int32_t find_child(uint8_t b) const noexcept {
            for (const auto& [k, idx] : next) {
                if (k == b) return idx;
            }
            return -1;
        }
    };

    std::vector<Node> nodes{1};
    // Quick 256-entry lookup table for root byte transitions
    std::array<int32_t, 256> root_next{};

    AddedTokenTrie() {
        root_next.fill(-1);
    }

    void insert(std::string_view token, int32_t id) {
        if (token.empty()) return;
        int32_t cur = 0;
        for (size_t i = 0; i < token.size(); ++i) {
            const uint8_t b = static_cast<uint8_t>(token[i]);
            int32_t nxt = (cur == 0) ? root_next[b] : nodes[static_cast<size_t>(cur)].find_child(b);
            if (nxt < 0) {
                nxt = static_cast<int32_t>(nodes.size());
                nodes.emplace_back();
                if (cur == 0) {
                    root_next[b] = nxt;
                } else {
                    nodes[static_cast<size_t>(cur)].next.emplace_back(b, nxt);
                }
            }
            cur = nxt;
        }
        nodes[static_cast<size_t>(cur)].token_id = id;
    }

    // Returns (matched_len, token_id) starting at text[pos]; matched_len == 0 if no match.
    std::pair<size_t, int32_t> longest_match(std::string_view text, size_t pos) const noexcept {
        if (pos >= text.size()) return {0, -1};
        int32_t cur = root_next[static_cast<uint8_t>(text[pos])];
        if (cur < 0) return {0, -1};

        size_t best_len = 0;
        int32_t best_id = -1;
        size_t i = pos;
        while (cur >= 0) {
            ++i;
            const Node& nd = nodes[static_cast<size_t>(cur)];
            if (nd.token_id >= 0) {
                best_len = i - pos;
                best_id = nd.token_id;
            }
            if (i >= text.size()) break;
            cur = nd.find_child(static_cast<uint8_t>(text[i]));
        }
        return {best_len, best_id};
    }
};

std::string normalize_nfc(std::string_view s) {
    if (s.empty()) return {};
    // Fast path: pure ASCII is already in NFC form!
    bool ascii = true;
    for (unsigned char c : s) {
        if (c >= 0x80) {
            ascii = false;
            break;
        }
    }
    if (ascii) return std::string(s);

    utf8proc_uint8_t* out = nullptr;
    const utf8proc_ssize_t len = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(s.data()),
        static_cast<utf8proc_ssize_t>(s.size()),
        &out,
        static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE)
    );
    if (len < 0 || !out) {
        if (out) std::free(out);
        throw std::runtime_error("Invalid UTF-8 sequence in tokenizer input");
    }
    std::string res(reinterpret_cast<const char*>(out), static_cast<size_t>(len));
    std::free(out);
    return res;
}

} // namespace

struct Qwen3Tokenizer::Impl {
    llama_tokenizer_vendor::BpeVocabulary vocab;
    AddedTokenTrie added_trie;
    size_t added_count = 0;
    bool use_nfc = false;
};

Qwen3Tokenizer::Qwen3Tokenizer() : impl_(std::make_unique<Impl>()) {}
Qwen3Tokenizer::~Qwen3Tokenizer() = default;
Qwen3Tokenizer::Qwen3Tokenizer(Qwen3Tokenizer&&) noexcept = default;
Qwen3Tokenizer& Qwen3Tokenizer::operator=(Qwen3Tokenizer&&) noexcept = default;

void Qwen3Tokenizer::load_from_file(const std::filesystem::path& tokenizer_json_path) {
    const std::filesystem::path norm = normalize_win32_long_path(tokenizer_json_path);
    std::ifstream ifs(norm, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open tokenizer.json: " + path_to_utf8(tokenizer_json_path));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || sz > 128 * 1024 * 1024) {
        throw std::runtime_error("Invalid tokenizer.json size");
    }
    std::string raw(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(raw.data(), sz)) {
        throw std::runtime_error("Failed reading tokenizer.json");
    }

    JsonDoc doc{yyjson_read(raw.data(), raw.size(), 0), &yyjson_doc_free};
    if (!doc) throw std::runtime_error("Invalid JSON in tokenizer.json");
    yyjson_val* root = yyjson_doc_get_root(doc.get());
    if (!yyjson_is_obj(root)) throw std::runtime_error("tokenizer.json root must be an object");

    auto next = std::make_unique<Impl>();
    next->vocab.pre_type = llama_tokenizer_vendor::PreTokenizerType::Qwen35;

    // Check normalizer (expect NFC or null)
    yyjson_val* norm_val = yyjson_obj_get(root, "normalizer");
    if (yyjson_is_obj(norm_val)) {
        yyjson_val* nt = yyjson_obj_get(norm_val, "type");
        if (yyjson_is_str(nt)) {
            std::string ntype(yyjson_get_str(nt), yyjson_get_len(nt));
            if (ntype == "NFC") {
                next->use_nfc = true;
            } else {
                throw std::runtime_error("Unsupported tokenizer normalizer type: " + ntype);
            }
        }
    }

    // Load model.vocab and model.merges
    yyjson_val* model = yyjson_obj_get(root, "model");
    if (!yyjson_is_obj(model)) throw std::runtime_error("tokenizer.json missing model object");
    yyjson_val* mtype = yyjson_obj_get(model, "type");
    if (!yyjson_is_str(mtype) || std::strcmp(yyjson_get_str(mtype), "BPE") != 0) {
        throw std::runtime_error("tokenizer.json expected model.type == BPE");
    }
    yyjson_val* igm = yyjson_obj_get(model, "ignore_merges");
    if (yyjson_is_bool(igm)) next->vocab.ignore_merges = yyjson_get_bool(igm);

    yyjson_val* vocab_val = yyjson_obj_get(model, "vocab");
    if (!yyjson_is_obj(vocab_val)) throw std::runtime_error("tokenizer.json missing model.vocab");
    const size_t nv = yyjson_obj_size(vocab_val);
    next->vocab.token_to_id.reserve(nv + 8192);
    next->vocab.id_to_token.reserve(nv + 8192);

    yyjson_obj_iter vit = yyjson_obj_iter_with(vocab_val);
    while (yyjson_obj_iter_has_next(&vit)) {
        yyjson_val* k = yyjson_obj_iter_next(&vit);
        yyjson_val* v = yyjson_obj_iter_get_val(k);
        if (!yyjson_is_str(k) || !yyjson_is_uint(v)) continue;
        std::string tok(yyjson_get_str(k), yyjson_get_len(k));
        const int32_t id = static_cast<int32_t>(yyjson_get_uint(v));
        next->vocab.token_to_id[tok] = id;
        next->vocab.id_to_token[id] = llama_tokenizer_vendor::TokenData{std::move(tok), 0u};
    }

    yyjson_val* merges_val = yyjson_obj_get(model, "merges");
    if (!yyjson_is_arr(merges_val)) throw std::runtime_error("tokenizer.json missing model.merges");
    const size_t nm = yyjson_arr_size(merges_val);
    next->vocab.bpe_ranks.reserve(nm);
    int32_t rank = 0;
    yyjson_arr_iter mit = yyjson_arr_iter_with(merges_val);
    while (yyjson_arr_iter_has_next(&mit)) {
        yyjson_val* m = yyjson_arr_iter_next(&mit);
        std::string key;
        if (yyjson_is_arr(m) && yyjson_arr_size(m) == 2) {
            yyjson_val* a = yyjson_arr_get(m, 0);
            yyjson_val* b = yyjson_arr_get(m, 1);
            if (!yyjson_is_str(a) || !yyjson_is_str(b)) {
                throw std::runtime_error("Malformed BPE merge pair");
            }
            key.reserve(yyjson_get_len(a) + 1 + yyjson_get_len(b));
            key.append(yyjson_get_str(a), yyjson_get_len(a));
            key.push_back('\0');
            key.append(yyjson_get_str(b), yyjson_get_len(b));
        } else if (yyjson_is_str(m)) {
            std::string_view sv(yyjson_get_str(m), yyjson_get_len(m));
            const size_t sp = sv.find(' ');
            if (sp == std::string_view::npos) throw std::runtime_error("Malformed BPE merge string");
            key.reserve(sv.size());
            key.append(sv.data(), sp);
            key.push_back('\0');
            key.append(sv.data() + sp + 1, sv.size() - sp - 1);
        } else {
            throw std::runtime_error("Unsupported BPE merge entry type");
        }
        next->vocab.bpe_ranks.emplace(std::move(key), rank++);
    }

    // Load added_tokens (raw longest-match trie; HF Drama 3 has lstrip=rstrip=single_word=normalized=false)
    yyjson_val* added_val = yyjson_obj_get(root, "added_tokens");
    if (yyjson_is_arr(added_val)) {
        yyjson_arr_iter ait = yyjson_arr_iter_with(added_val);
        while (yyjson_arr_iter_has_next(&ait)) {
            yyjson_val* item = yyjson_arr_iter_next(&ait);
            if (!yyjson_is_obj(item)) continue;
            yyjson_val* idv = yyjson_obj_get(item, "id");
            yyjson_val* cv = yyjson_obj_get(item, "content");
            if (!yyjson_is_uint(idv) || !yyjson_is_str(cv)) continue;
            const int32_t id = static_cast<int32_t>(yyjson_get_uint(idv));
            std::string content(yyjson_get_str(cv), yyjson_get_len(cv));
            const bool is_special = yyjson_is_bool(yyjson_obj_get(item, "special")) &&
                                    yyjson_get_bool(yyjson_obj_get(item, "special"));
            const uint32_t attr = is_special
                ? llama_tokenizer_vendor::TOKEN_ATTR_CONTROL
                : llama_tokenizer_vendor::TOKEN_ATTR_USER_DEFINED;
            next->added_trie.insert(content, id);
            next->vocab.token_to_id[content] = id;
            next->vocab.id_to_token[id] = llama_tokenizer_vendor::TokenData{std::move(content), attr};
            ++next->added_count;
        }
    }

    impl_ = std::move(next);
}

std::vector<int32_t> Qwen3Tokenizer::encode(std::string_view text) const {
    if (!impl_ || text.empty()) return {};

    // P2-04: Strictly validate UTF-8 input regardless of whether NFC normalization is enabled
    {
        const auto* ptr = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
        utf8proc_ssize_t left = static_cast<utf8proc_ssize_t>(text.size());
        utf8proc_int32_t cp = 0;
        while (left > 0) {
            utf8proc_ssize_t step = utf8proc_iterate(ptr, left, &cp);
            if (step < 0 || cp < 0) {
                throw std::runtime_error("Invalid UTF-8 byte sequence in tokenizer input");
            }
            ptr += step;
            left -= step;
        }
    }

    std::vector<int32_t> out;
    size_t span_start = 0;
    size_t pos = 0;

    auto flush_span = [&](size_t end) {
        if (end <= span_start) return;
        std::string_view raw_span = text.substr(span_start, end - span_start);
        std::string norm_span = impl_->use_nfc ? normalize_nfc(raw_span) : std::string(raw_span);
        // parse_special=false because added_tokens were already matched raw before NFC!
        auto piece_ids = llama_tokenizer_vendor::tokenize_bpe(impl_->vocab, norm_span, false);
        out.insert(out.end(), piece_ids.begin(), piece_ids.end());
    };

    while (pos < text.size()) {
        const auto [mlen, mid] = impl_->added_trie.longest_match(text, pos);
        if (mlen > 0) {
            flush_span(pos);
            out.push_back(mid);
            pos += mlen;
            span_start = pos;
        } else {
            ++pos;
        }
    }
    flush_span(text.size());
    return out;
}

std::string Qwen3Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    if (!impl_) return {};
    return llama_tokenizer_vendor::decode_bpe(impl_->vocab, ids, skip_special);
}

size_t Qwen3Tokenizer::vocab_size() const noexcept {
    return impl_ ? impl_->vocab.id_to_token.size() : 0;
}

size_t Qwen3Tokenizer::added_tokens_count() const noexcept {
    return impl_ ? impl_->added_count : 0;
}

} // namespace say_a::fitq2
