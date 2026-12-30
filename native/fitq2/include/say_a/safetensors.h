// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace say_a::fitq2 {

// Opaque immutable owner keeping the read-only file mapping alive while TensorViews exist.
struct MappedRegion;

struct TensorView {
    std::shared_ptr<const MappedRegion> owner;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

// Returns element byte width for supported safetensors dtypes (0 if unsupported).
size_t safetensors_dtype_size(const std::string& dtype) noexcept;

// Normalizes a path to Win32 extended-length spelling (\\?\ or \\?\UNC\) when needed.
std::filesystem::path normalize_win32_long_path(const std::filesystem::path& path);

// Formats a filesystem path to UTF-8 safely on Windows and POSIX without ACP failures.
std::string path_to_utf8(const std::filesystem::path& path);

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile() = default;

    SafetensorsFile(SafetensorsFile&&) noexcept = default;
    SafetensorsFile& operator=(SafetensorsFile&&) noexcept = default;
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    // Opens and strictly validates header schema, shape * dtype byte sizes, and non-overlapping offsets.
    // If `confined_dir` is non-empty, verifies the opened OS handle resolves inside `confined_dir`.
    void open(const std::filesystem::path& path, const std::filesystem::path& confined_dir = {});

    bool has_tensor(const std::string& name) const noexcept;
    TensorView tensor(const std::string& name) const;
    size_t num_tensors() const noexcept;
    uint64_t file_size() const noexcept;
    uint64_t data_offset() const noexcept;
    const std::filesystem::path& path() const noexcept;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace say_a::fitq2
