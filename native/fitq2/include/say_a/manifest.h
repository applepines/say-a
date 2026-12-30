// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include "say_a/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace say_a::fitq2 {

struct ManifestTensor {
    std::string name;
    std::string kind;        // exact | packed | plain8 | int8row | int8row_sym | signs
    int shard_idx = 0;
    std::string dtype;       // BF16 | F16 | F32 | ...
    std::string code;        // fq0p5 .. fq6 (for kind == packed)
    std::string scale_dtype; // F16 | F32 (for int8row_sym)
    std::vector<int64_t> shape;
    double unit = 0.0;
    int rot_in = 1;
    int rot_out = 1;
    std::string sign_in;
    uint64_t n = 0;          // sign vector length (for kind == signs)
    std::unordered_map<std::string, std::string> parts; // logical part -> safetensors key
};

class Fitq2Checkpoint {
public:
    Fitq2Checkpoint() = default;
    ~Fitq2Checkpoint() = default;

    // Atomically loads & validates a FITQ 2.0 checkpoint. On failure, previous state remains intact.
    void open(const std::filesystem::path& directory);

    bool is_open() const noexcept { return state_ != nullptr; }
    int version() const noexcept;
    int a8_block_size() const noexcept;
    bool has_slim_audio_heads() const noexcept;
    size_t num_shards() const noexcept;
    const std::vector<ManifestTensor>& tensors() const;

    const ManifestTensor* find_tensor(const std::string& name) const noexcept;
    const ManifestTensor& entry(const std::string& name) const;

    // Thread-safe lazy shard mapping returning an owning TensorView.
    TensorView part_view(const std::string& tensor_name, const std::string& part_name) const;

    void unpack_signs_i8(
        const std::string& tensor_name,
        const std::string& part_name,
        size_t n,
        std::vector<int8_t>& out
    ) const;
    void unpack_sign_vector_i8(const std::string& sign_key, std::vector<int8_t>& out) const;

    // Opens every shard and verifies all manifest entries match physical safetensors byte sizes.
    void validate_all_headers() const;

    // Releases the OS file mapping for a shard once no longer needed (re-opens lazily if accessed again).
    void release_shard(int shard_idx) const;

    uint64_t total_shard_bytes() const;
    std::string summary(bool include_shard_sizes = true) const;

private:
    struct State;
    std::shared_ptr<const State> state_;
};

} // namespace say_a::fitq2
