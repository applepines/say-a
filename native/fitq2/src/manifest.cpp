// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/manifest.h"
#include "say_a/fitq2_kernels.h"
#include "yyjson.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace say_a::fitq2 {
namespace {

constexpr uint64_t kMaxManifestBytes = 128ull * 1024ull * 1024ull; // 128 MiB
constexpr size_t kMaxShards = 4096;
constexpr size_t kMaxTensors = 1000000;
constexpr size_t kMaxRank = 32;
constexpr size_t kMaxStringBytes = 64u * 1024u;

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max() / a)) {
        throw std::overflow_error(std::string("Integer overflow in ") + what);
    }
    return a * b;
}

uint64_t ceil_div8(uint64_t n) noexcept {
    return (n / 8u) + ((n % 8u) != 0u ? 1u : 0u);
}

std::string require_str(yyjson_val* v, const char* field) {
    if (!yyjson_is_str(v)) {
        throw std::runtime_error(std::string("Expected string for field: ") + field);
    }
    const char* p = yyjson_get_str(v);
    const size_t len = yyjson_get_len(v);
    if (!p || len > kMaxStringBytes || std::memchr(p, '\0', len) != nullptr) {
        throw std::runtime_error(std::string("Invalid string value for field: ") + field);
    }
    return std::string(p, len);
}

std::string optional_str(yyjson_val* v, const char* field) {
    if (!v || yyjson_is_null(v)) return {};
    return require_str(v, field);
}

uint64_t require_uint(yyjson_val* v, uint64_t max_val, const char* field) {
    if (!yyjson_is_uint(v)) {
        throw std::runtime_error(std::string("Expected unsigned integer for field: ") + field);
    }
    const uint64_t val = yyjson_get_uint(v);
    if (val > max_val) {
        throw std::runtime_error(std::string("Integer out of range for field: ") + field);
    }
    return val;
}

bool is_windows_reserved_stem(std::string upper) {
    static constexpr const char* kReserved[] = {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    };
    for (const char* r : kReserved) {
        if (upper == r) return true;
    }
    return false;
}

void validate_simple_shard_filename(const std::string& fname) {
    if (fname.empty() || fname == "." || fname == "..") {
        throw std::runtime_error("Invalid empty/dot shard filename");
    }
    if (fname.back() == '.' || fname.back() == ' ') {
        throw std::runtime_error("Shard filename has ambiguous trailing dot/space: " + fname);
    }
    for (unsigned char ch : fname) {
        if (ch < 0x20 || ch == '/' || ch == '\\' || ch == ':' ||
            ch == '*' || ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|') {
            throw std::runtime_error("Shard filename contains illegal path characters: " + fname);
        }
    }
    const size_t dot = fname.find('.');
    std::string stem = (dot == std::string::npos) ? fname : fname.substr(0, dot);
    std::transform(stem.begin(), stem.end(), stem.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    if (is_windows_reserved_stem(stem)) {
        throw std::runtime_error("Shard filename uses reserved Windows device name: " + fname);
    }
    constexpr const char* kExt = ".safetensors";
    const size_t ext_len = std::strlen(kExt);
    if (fname.size() <= ext_len ||
        fname.compare(fname.size() - ext_len, ext_len, kExt) != 0) {
        throw std::runtime_error("Shard filename must end with .safetensors: " + fname);
    }
}

std::filesystem::path utf8_filename_to_path(const std::string& utf8) {
#ifdef _WIN32
    int need = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0
    );
    if (need <= 0) {
        throw std::runtime_error("Invalid UTF-8 shard filename: " + utf8);
    }
    std::wstring w(static_cast<size_t>(need), L'\0');
    MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), static_cast<int>(utf8.size()), w.data(), need
    );
    return std::filesystem::path(w);
#else
    return std::filesystem::path(utf8);
#endif
}

std::string read_bounded_file(const std::filesystem::path& path, uint64_t max_bytes) {
    const std::filesystem::path norm_p = normalize_win32_long_path(path);
    const std::string disp = path_to_utf8(path);
    std::ifstream ifs(norm_p, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open manifest file: " + disp);
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("Manifest file is empty or unreadable: " + disp);
    }
    if (static_cast<uint64_t>(sz) > max_bytes) {
        throw std::runtime_error("Manifest file exceeds maximum allowed size: " + disp);
    }
    std::string buf(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(buf.data(), sz)) {
        throw std::runtime_error("Failed reading manifest file: " + disp);
    }
    return buf;
}

bool valid_kind(const std::string& k) noexcept {
    return k == "exact" || k == "packed" || k == "plain8" ||
           k == "int8row" || k == "int8row_sym" || k == "signs";
}

} // namespace

struct Fitq2Checkpoint::State {
    struct ShardSlot {
        std::string filename;
        uint64_t expected_bytes = 0; // 0 if absent in manifest
        mutable std::mutex mtx;
        mutable std::shared_ptr<SafetensorsFile> file;
    };

    std::filesystem::path dir;
    int version = 0;
    int a8_block_size = 128;
    bool has_slim_audio_heads = false;
    std::vector<std::unique_ptr<ShardSlot>> shards;
    std::vector<ManifestTensor> tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    std::shared_ptr<SafetensorsFile> open_shard(int shard_idx) const {
        if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards.size()) {
            throw std::out_of_range("Shard index out of range");
        }
        const ShardSlot& slot = *shards[static_cast<size_t>(shard_idx)];
        std::lock_guard<std::mutex> lock(slot.mtx);
        if (!slot.file) {
            auto sf = std::make_shared<SafetensorsFile>();
            sf->open(dir / utf8_filename_to_path(slot.filename), dir);
            if (slot.expected_bytes > 0 && sf->file_size() != slot.expected_bytes) {
                throw std::runtime_error(
                    "Shard byte size mismatch for " + slot.filename +
                    " (expected " + std::to_string(slot.expected_bytes) +
                    ", got " + std::to_string(sf->file_size()) + ")"
                );
            }
            slot.file = std::move(sf);
        }
        return slot.file;
    }

    void release_shard(int shard_idx) const {
        if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards.size()) return;
        const ShardSlot& slot = *shards[static_cast<size_t>(shard_idx)];
        std::lock_guard<std::mutex> lock(slot.mtx);
        slot.file.reset();
    }
};

void Fitq2Checkpoint::open(const std::filesystem::path& directory) {
    auto next = std::make_shared<State>();
    next->dir = directory;

    const std::filesystem::path manifest_path = directory / "fitq_manifest.json";
    std::string json_text = read_bounded_file(manifest_path, kMaxManifestBytes);

    JsonDoc doc{yyjson_read(json_text.data(), json_text.size(), 0), &yyjson_doc_free};
    if (!doc) {
        throw std::runtime_error("Failed to parse fitq_manifest.json");
    }

    yyjson_val* root = yyjson_doc_get_root(doc.get());
    if (!yyjson_is_obj(root)) {
        throw std::runtime_error("fitq_manifest.json root is not a JSON object");
    }

    const std::string fmt = require_str(yyjson_obj_get(root, "format"), "format");
    const uint64_t ver = require_uint(yyjson_obj_get(root, "version"), 1000, "version");
    const std::string order = require_str(yyjson_obj_get(root, "tile_order"), "tile_order");
    if (fmt != "FITQ" || ver != 2 || order != "input_major") {
        throw std::runtime_error(
            "Unsupported FITQ manifest (expected format=FITQ, version=2, tile_order=input_major)"
        );
    }
    next->version = static_cast<int>(ver);

    yyjson_val* meta = yyjson_obj_get(root, "meta");
    if (!yyjson_is_obj(meta)) {
        throw std::runtime_error("fitq_manifest.json missing meta object");
    }
    yyjson_val* a8_bs_val = yyjson_obj_get(meta, "a8_block_size");
    next->a8_block_size = a8_bs_val ? static_cast<int>(require_uint(a8_bs_val, 4096, "meta.a8_block_size")) : 128;
    if (next->a8_block_size != 128) {
        throw std::runtime_error("Unsupported meta.a8_block_size (expected 128)");
    }

    yyjson_val* shards_val = yyjson_obj_get(meta, "shards");
    if (!yyjson_is_arr(shards_val)) {
        throw std::runtime_error("fitq_manifest.json missing meta.shards array");
    }
    const size_t n_shards = yyjson_arr_size(shards_val);
    if (n_shards == 0 || n_shards > kMaxShards) {
        throw std::runtime_error("Invalid shard count in fitq_manifest.json");
    }
    next->shards.reserve(n_shards);
    yyjson_arr_iter sh_it = yyjson_arr_iter_with(shards_val);
    while (yyjson_arr_iter_has_next(&sh_it)) {
        yyjson_val* item = yyjson_arr_iter_next(&sh_it);
        auto slot = std::make_unique<State::ShardSlot>();
        if (yyjson_is_obj(item)) {
            slot->filename = require_str(yyjson_obj_get(item, "file"), "meta.shards[].file");
            yyjson_val* bval = yyjson_obj_get(item, "bytes");
            if (bval && !yyjson_is_null(bval)) {
                slot->expected_bytes = require_uint(bval, std::numeric_limits<uint64_t>::max(), "meta.shards[].bytes");
            }
        } else {
            slot->filename = require_str(item, "meta.shards[]");
        }
        validate_simple_shard_filename(slot->filename);
        next->shards.push_back(std::move(slot));
    }

    yyjson_val* tensors_val = yyjson_obj_get(root, "tensors");
    if (!yyjson_is_obj(tensors_val)) {
        throw std::runtime_error("fitq_manifest.json missing tensors object");
    }
    const size_t n_tensors = yyjson_obj_size(tensors_val);
    if (n_tensors == 0 || n_tensors > kMaxTensors) {
        throw std::runtime_error("Invalid tensor count in fitq_manifest.json");
    }

    next->tensors.reserve(n_tensors);
    next->tensor_index.reserve(n_tensors);

    yyjson_obj_iter tit = yyjson_obj_iter_with(tensors_val);
    while (yyjson_obj_iter_has_next(&tit)) {
        yyjson_val* k = yyjson_obj_iter_next(&tit);
        yyjson_val* v = yyjson_obj_iter_get_val(k);
        std::string tname = require_str(k, "tensors.<key>");
        if (!yyjson_is_obj(v)) {
            throw std::runtime_error("Malformed tensor entry (not an object): " + tname);
        }

        ManifestTensor t;
        t.name = tname;
        t.kind = require_str(yyjson_obj_get(v, "kind"), "tensor.kind");
        if (!valid_kind(t.kind)) {
            throw std::runtime_error("Unsupported tensor kind '" + t.kind + "' for: " + t.name);
        }
        t.shard_idx = static_cast<int>(require_uint(
            yyjson_obj_get(v, "shard"), static_cast<uint64_t>(n_shards - 1), "tensor.shard"
        ));
        t.dtype = optional_str(yyjson_obj_get(v, "dtype"), "tensor.dtype");
        t.code = optional_str(yyjson_obj_get(v, "code"), "tensor.code");
        t.scale_dtype = optional_str(yyjson_obj_get(v, "scale_dtype"), "tensor.scale_dtype");
        t.sign_in = optional_str(yyjson_obj_get(v, "sign_in"), "tensor.sign_in");

        if (t.kind == "packed") {
            if (fitq2_code_from_name(t.code.c_str()) < 0) {
                throw std::runtime_error("Unsupported FITQ2 code '" + t.code + "' for: " + t.name);
            }
            yyjson_val* uv = yyjson_obj_get(v, "unit");
            if (!yyjson_is_num(uv)) {
                throw std::runtime_error("Missing numeric unit for packed tensor: " + t.name);
            }
            t.unit = yyjson_get_num(uv);
            if (!std::isfinite(t.unit) || t.unit <= 0.0) {
                throw std::runtime_error("Non-finite or non-positive unit for packed tensor: " + t.name);
            }
        }

        yyjson_val* rin = yyjson_obj_get(v, "rot_in");
        yyjson_val* rout = yyjson_obj_get(v, "rot_out");
        t.rot_in = (rin && !yyjson_is_null(rin)) ? static_cast<int>(require_uint(rin, 4096, "tensor.rot_in")) : 1;
        t.rot_out = (rout && !yyjson_is_null(rout)) ? static_cast<int>(require_uint(rout, 4096, "tensor.rot_out")) : 1;
        if ((t.kind == "packed" || t.kind == "plain8") &&
            !((t.rot_in == 1 || t.rot_in == 128) && (t.rot_out == 1 || t.rot_out == 128))) {
            throw std::runtime_error("Unsupported rot_in/rot_out for tensor: " + t.name);
        }

        yyjson_val* nv = yyjson_obj_get(v, "n");
        if (t.kind == "signs") {
            t.n = require_uint(nv, std::numeric_limits<uint32_t>::max(), "signs.n");
            if (t.n == 0) {
                throw std::runtime_error("Zero-length sign vector: " + t.name);
            }
        } else if (nv && !yyjson_is_null(nv)) {
            t.n = require_uint(nv, std::numeric_limits<uint32_t>::max(), "tensor.n");
        }

        yyjson_val* shape_val = yyjson_obj_get(v, "shape");
        if (shape_val && !yyjson_is_null(shape_val)) {
            if (!yyjson_is_arr(shape_val) || yyjson_arr_size(shape_val) > kMaxRank) {
                throw std::runtime_error("Invalid tensor.shape for: " + t.name);
            }
            t.shape.reserve(yyjson_arr_size(shape_val));
            yyjson_arr_iter sit = yyjson_arr_iter_with(shape_val);
            while (yyjson_arr_iter_has_next(&sit)) {
                const uint64_t d = require_uint(
                    yyjson_arr_iter_next(&sit),
                    static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                    "tensor.shape[]"
                );
                t.shape.push_back(static_cast<int64_t>(d));
            }
        }

        yyjson_val* parts_val = yyjson_obj_get(v, "parts");
        if (!yyjson_is_obj(parts_val) || yyjson_obj_size(parts_val) == 0) {
            throw std::runtime_error("Missing tensor.parts object for: " + t.name);
        }
        t.parts.reserve(yyjson_obj_size(parts_val));
        yyjson_obj_iter pit = yyjson_obj_iter_with(parts_val);
        while (yyjson_obj_iter_has_next(&pit)) {
            yyjson_val* pk = yyjson_obj_iter_next(&pit);
            yyjson_val* pv = yyjson_obj_iter_get_val(pk);
            std::string pkey = require_str(pk, "tensor.parts.<key>");
            std::string pval = require_str(pv, "tensor.parts.<val>");
            if (!t.parts.emplace(std::move(pkey), std::move(pval)).second) {
                throw std::runtime_error("Duplicate part key in tensor: " + t.name);
            }
        }

        const size_t idx = next->tensors.size();
        if (!next->tensor_index.emplace(t.name, idx).second) {
            throw std::runtime_error("Duplicate tensor key in manifest: " + t.name);
        }
        next->tensors.push_back(std::move(t));
    }

    next->has_slim_audio_heads =
        (next->tensor_index.find("audio_head.weight") != next->tensor_index.end()) &&
        (next->tensor_index.find("line_head.weight") != next->tensor_index.end());

    // Atomic generation publish (previous state stays intact if anything threw above!)
    state_ = std::move(next);
}

int Fitq2Checkpoint::version() const noexcept {
    return state_ ? state_->version : 0;
}

int Fitq2Checkpoint::a8_block_size() const noexcept {
    return state_ ? state_->a8_block_size : 0;
}

bool Fitq2Checkpoint::has_slim_audio_heads() const noexcept {
    return state_ ? state_->has_slim_audio_heads : false;
}

size_t Fitq2Checkpoint::num_shards() const noexcept {
    return state_ ? state_->shards.size() : 0;
}

const std::vector<ManifestTensor>& Fitq2Checkpoint::tensors() const {
    static const std::vector<ManifestTensor> kEmpty;
    return state_ ? state_->tensors : kEmpty;
}

const ManifestTensor* Fitq2Checkpoint::find_tensor(const std::string& name) const noexcept {
    auto s = state_;
    if (!s) return nullptr;
    auto it = s->tensor_index.find(name);
    if (it == s->tensor_index.end()) return nullptr;
    return &s->tensors[it->second];
}

const ManifestTensor& Fitq2Checkpoint::entry(const std::string& name) const {
    const ManifestTensor* t = find_tensor(name);
    if (!t) {
        throw std::out_of_range("FITQ2 manifest tensor not found: " + name);
    }
    return *t;
}

TensorView Fitq2Checkpoint::part_view(const std::string& tensor_name, const std::string& part_name) const {
    auto s = state_;
    if (!s) throw std::runtime_error("Fitq2Checkpoint not opened");
    auto tit = s->tensor_index.find(tensor_name);
    if (tit == s->tensor_index.end()) {
        throw std::out_of_range("FITQ2 manifest tensor not found: " + tensor_name);
    }
    const ManifestTensor& t = s->tensors[tit->second];
    auto pit = t.parts.find(part_name);
    if (pit == t.parts.end()) {
        throw std::out_of_range("Manifest part '" + part_name + "' missing for tensor: " + tensor_name);
    }
    return s->open_shard(t.shard_idx)->tensor(pit->second);
}

void Fitq2Checkpoint::unpack_signs_i8(
    const std::string& tensor_name,
    const std::string& part_name,
    size_t n,
    std::vector<int8_t>& out
) const {
    const TensorView view = part_view(tensor_name, part_name);
    const uint64_t need_bytes = ceil_div8(static_cast<uint64_t>(n));
    if (view.nbytes < need_bytes) {
        throw std::runtime_error("Packed sign bitset shorter than required for: " + tensor_name);
    }
    out.resize(n);
    // FITQ 2.0 LSB-first bitset: bit 1 => -1, bit 0 => +1.
    for (size_t i = 0; i < n; ++i) {
        const uint8_t bit = (view.data[i >> 3] >> (i & 7u)) & 1u;
        out[i] = bit ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
    }
}

void Fitq2Checkpoint::unpack_sign_vector_i8(const std::string& sign_key, std::vector<int8_t>& out) const {
    const ManifestTensor& t = entry(sign_key);
    if (t.kind != "signs") {
        throw std::runtime_error("Expected kind='signs' for sign key: " + sign_key);
    }
    unpack_signs_i8(sign_key, "bits", static_cast<size_t>(t.n), out);
}

void Fitq2Checkpoint::validate_all_headers() const {
    auto s = state_;
    if (!s) throw std::runtime_error("Fitq2Checkpoint not opened");

    for (size_t i = 0; i < s->shards.size(); ++i) {
        (void)s->open_shard(static_cast<int>(i));
    }

    for (const auto& t : s->tensors) {
        if (t.kind == "packed") {
            if (t.shape.size() != 2) {
                throw std::runtime_error("Packed tensor must be 2D: " + t.name);
            }
            const uint64_t N = static_cast<uint64_t>(t.shape[0]);
            const uint64_t K = static_cast<uint64_t>(t.shape[1]);
            if (N == 0 || K == 0 || (N % 16u) != 0 || (K % 16u) != 0) {
                throw std::runtime_error("Packed tensor shape not multiple of 16: " + t.name);
            }
            const int cid = fitq2_code_from_name(t.code.c_str());
            const uint64_t W = static_cast<uint64_t>(fitq2_code_words(cid));
            const uint64_t exp_st_bytes = checked_mul_u64(
                checked_mul_u64(K / 16u, N / 16u, "packed tiles"),
                checked_mul_u64(W, sizeof(uint32_t), "packed words"),
                "packed stream bytes"
            );
            const TensorView st = part_view(t.name, "streams");
            if (st.nbytes != exp_st_bytes) {
                throw std::runtime_error("Packed streams byte mismatch for: " + t.name);
            }
            const TensorView sr = part_view(t.name, "s_row");
            if (sr.dtype != "F32" || sr.nbytes != checked_mul_u64(N, sizeof(float), "s_row bytes")) {
                throw std::runtime_error("Packed s_row dtype/size mismatch for: " + t.name);
            }
            if (t.rot_out == 128) {
                const TensorView so = part_view(t.name, "out_signs");
                if (so.nbytes < ceil_div8(N)) {
                    throw std::runtime_error("Packed out_signs too short for: " + t.name);
                }
            }
        } else if (t.kind == "plain8") {
            if (t.shape.size() != 2) throw std::runtime_error("plain8 tensor must be 2D: " + t.name);
            const uint64_t N = static_cast<uint64_t>(t.shape[0]);
            const uint64_t K = static_cast<uint64_t>(t.shape[1]);
            const TensorView u8 = part_view(t.name, "u8");
            const TensorView sr = part_view(t.name, "s_row");
            if (u8.dtype != "U8" || u8.nbytes != checked_mul_u64(N, K, "plain8 u8 bytes")) {
                throw std::runtime_error("plain8 u8 mismatch for: " + t.name);
            }
            if (sr.dtype != "F32" || sr.nbytes != checked_mul_u64(N, sizeof(float), "plain8 s_row")) {
                throw std::runtime_error("plain8 s_row mismatch for: " + t.name);
            }
        } else if (t.kind == "int8row_sym") {
            if (t.shape.size() != 2) throw std::runtime_error("int8row_sym tensor must be 2D: " + t.name);
            const uint64_t N = static_cast<uint64_t>(t.shape[0]);
            const uint64_t K = static_cast<uint64_t>(t.shape[1]);
            const TensorView q = part_view(t.name, "q");
            const TensorView sc = part_view(t.name, "scale");
            const size_t sc_w = safetensors_dtype_size(sc.dtype);
            if (q.dtype != "I8" || q.nbytes != checked_mul_u64(N, K, "int8row_sym q bytes")) {
                throw std::runtime_error("int8row_sym q mismatch for: " + t.name);
            }
            if ((sc.dtype != "F16" && sc.dtype != "F32") || sc.nbytes != checked_mul_u64(N, sc_w, "int8row_sym scale")) {
                throw std::runtime_error("int8row_sym scale mismatch for: " + t.name);
            }
        } else if (t.kind == "int8row") {
            if (t.shape.size() != 2) throw std::runtime_error("int8row tensor must be 2D: " + t.name);
            const uint64_t R = static_cast<uint64_t>(t.shape[0]);
            const uint64_t D = static_cast<uint64_t>(t.shape[1]);
            const TensorView u8 = part_view(t.name, "u8");
            const TensorView sc = part_view(t.name, "scale");
            if (u8.dtype != "U8" || u8.nbytes != checked_mul_u64(R, D, "int8row u8")) {
                throw std::runtime_error("int8row u8 mismatch for: " + t.name);
            }
            if (sc.dtype != "F16" || sc.nbytes != checked_mul_u64(R, 2u, "int8row scale")) {
                throw std::runtime_error("int8row scale mismatch for: " + t.name);
            }
        } else if (t.kind == "signs") {
            const TensorView bits = part_view(t.name, "bits");
            if (bits.nbytes < ceil_div8(t.n)) {
                throw std::runtime_error("signs bits too short for: " + t.name);
            }
        } else if (t.kind == "exact") {
            const TensorView data = part_view(t.name, "data");
            const size_t w = safetensors_dtype_size(t.dtype);
            if (w == 0 || data.dtype != t.dtype) {
                throw std::runtime_error("exact dtype mismatch for: " + t.name);
            }
            uint64_t nelems = 1;
            for (int64_t d : t.shape) nelems = checked_mul_u64(nelems, static_cast<uint64_t>(d), "exact elems");
            if (data.nbytes != checked_mul_u64(nelems, w, "exact bytes")) {
                throw std::runtime_error("exact byte size mismatch for: " + t.name);
            }
        }
    }
}

void Fitq2Checkpoint::release_shard(int shard_idx) const {
    auto s = state_;
    if (!s) return;
    s->release_shard(shard_idx);
}

uint64_t Fitq2Checkpoint::total_shard_bytes() const {
    auto s = state_;
    if (!s) return 0;
    uint64_t total = 0;
    for (size_t i = 0; i < s->shards.size(); ++i) {
        total += s->open_shard(static_cast<int>(i))->file_size();
    }
    return total;
}

std::string Fitq2Checkpoint::summary(bool include_shard_sizes) const {
    auto s = state_;
    if (!s) return "FITQ checkpoint not opened";
    std::map<std::string, size_t> kinds;
    std::map<std::string, size_t> codes;
    for (const auto& t : s->tensors) {
        ++kinds[t.kind];
        if (!t.code.empty()) {
            ++codes[t.code];
        }
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "FITQ v" << s->version
        << " | heads=" << (s->has_slim_audio_heads ? "audio_head+line_head" : "lm_head")
        << " | a8_block=" << s->a8_block_size
        << " | tensors=" << s->tensors.size()
        << " | shards=" << s->shards.size();
    if (include_shard_sizes) {
        const double disk_gib = static_cast<double>(total_shard_bytes()) / (1024.0 * 1024.0 * 1024.0);
        oss << " | disk=" << disk_gib << " GiB";
    }
    oss << "\nKinds:";
    for (const auto& [k, c] : kinds) oss << " " << k << "=" << c;
    oss << "\nCodes:";
    for (const auto& [k, c] : codes) oss << " " << k << "=" << c;
    return oss.str();
}

} // namespace say_a::fitq2
