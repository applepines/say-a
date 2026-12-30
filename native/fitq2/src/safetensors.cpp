// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/safetensors.h"
#include "yyjson.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace say_a::fitq2 {

struct MappedRegion {
    const uint8_t* data = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE map_handle = nullptr;
#else
    int fd = -1;
#endif
    ~MappedRegion() {
#ifdef _WIN32
        if (data) UnmapViewOfFile(data);
        if (map_handle) CloseHandle(map_handle);
        if (file_handle != INVALID_HANDLE_VALUE) CloseHandle(file_handle);
#else
        if (data) munmap(const_cast<uint8_t*>(data), static_cast<size_t>(size));
        if (fd >= 0) ::close(fd);
#endif
    }
};

namespace {

constexpr uint64_t kMaxSafetensorsHeaderBytes = 100ull * 1000ull * 1000ull; // 100 MB
constexpr size_t kMaxTensorRank = 32;
constexpr size_t kMaxMetadataStringBytes = 64u * 1024u;

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max() / a)) {
        throw std::overflow_error(std::string("Integer overflow in ") + what);
    }
    return a * b;
}

#ifdef _WIN32
std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int need = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (need <= 0) return {};
    std::string out(static_cast<size_t>(need), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), need, nullptr, nullptr);
    return out;
}

std::wstring query_final_handle_path(HANDLE h) {
    DWORD need = GetFinalPathNameByHandleW(h, nullptr, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0) return {};
    std::wstring buf(static_cast<size_t>(need), L'\0');
    DWORD got = GetFinalPathNameByHandleW(h, buf.data(), need, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (got == 0 || got >= need) return {};
    buf.resize(static_cast<size_t>(got));
    return buf;
}

std::wstring lowercase_win32(std::wstring s) {
    CharLowerBuffW(s.data(), static_cast<DWORD>(s.size()));
    return s;
}

HANDLE open_read_with_retry(const std::wstring& wpath, DWORD& out_err) {
    static constexpr int kDelaysMs[] = {25, 50, 100, 200, 400};
    out_err = ERROR_SUCCESS;
    for (int attempt = 0; attempt <= 5; ++attempt) {
        HANDLE h = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        if (h != INVALID_HANDLE_VALUE) {
            return h;
        }
        out_err = GetLastError();
        const bool transient = (out_err == ERROR_SHARING_VIOLATION || out_err == ERROR_LOCK_VIOLATION);
        if (!transient || attempt == 5) {
            return INVALID_HANDLE_VALUE;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kDelaysMs[attempt]));
    }
    return INVALID_HANDLE_VALUE;
}
#endif

} // namespace

size_t safetensors_dtype_size(const std::string& dtype) noexcept {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" ||
        dtype == "F8_E4M3" || dtype == "F8_E5M2") {
        return 1;
    }
    if (dtype == "U16" || dtype == "I16" || dtype == "F16" || dtype == "BF16") {
        return 2;
    }
    if (dtype == "U32" || dtype == "I32" || dtype == "F32") {
        return 4;
    }
    if (dtype == "U64" || dtype == "I64" || dtype == "F64") {
        return 8;
    }
    return 0;
}

std::filesystem::path normalize_win32_long_path(const std::filesystem::path& path) {
#ifdef _WIN32
    std::error_code ec;
    std::filesystem::path abs_p = std::filesystem::weakly_canonical(path, ec);
    if (ec || abs_p.empty()) {
        abs_p = std::filesystem::absolute(path, ec).lexically_normal();
    }
    std::wstring ws = abs_p.native();
    if (ws.rfind(L"\\\\?\\", 0) == 0 || ws.rfind(L"\\\\.\\", 0) == 0) {
        return std::filesystem::path(ws);
    }
    if (ws.size() >= 2 && ws[0] == L'\\' && ws[1] == L'\\') {
        // UNC path \\server\share -> \\?\UNC\server\share
        return std::filesystem::path(L"\\\\?\\UNC\\" + ws.substr(2));
    }
    if (ws.size() >= 2 && ws[1] == L':') {
        return std::filesystem::path(L"\\\\?\\" + ws);
    }
    return abs_p;
#else
    return path;
#endif
}

std::string path_to_utf8(const std::filesystem::path& path) {
#ifdef _WIN32
    return wide_to_utf8(path.wstring());
#else
    return path.string();
#endif
}

struct SafetensorsFile::Impl {
    std::filesystem::path path;
    std::shared_ptr<MappedRegion> region;
    uint64_t data_start = 0;

    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t start = 0;
        uint64_t end = 0;
    };
    std::unordered_map<std::string, Entry> entries;
};

void SafetensorsFile::open(const std::filesystem::path& path, const std::filesystem::path& confined_dir) {
    auto next = std::make_shared<Impl>();
    next->path = path;
    next->region = std::make_shared<MappedRegion>();

    const std::string display_path = path_to_utf8(path);

#ifdef _WIN32
    const std::filesystem::path norm_p = normalize_win32_long_path(path);
    DWORD open_err = ERROR_SUCCESS;
    next->region->file_handle = open_read_with_retry(norm_p.wstring(), open_err);
    if (next->region->file_handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(
            "Failed to open safetensors file (Win32 error " + std::to_string(open_err) + "): " + display_path
        );
    }

    if (!confined_dir.empty()) {
        const std::filesystem::path norm_dir = normalize_win32_long_path(confined_dir);
        HANDLE dh = CreateFileW(
            norm_dir.wstring().c_str(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            nullptr
        );
        if (dh == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Failed to verify checkpoint directory handle: " + path_to_utf8(confined_dir));
        }
        std::wstring dir_final = lowercase_win32(query_final_handle_path(dh));
        CloseHandle(dh);
        std::wstring file_final = lowercase_win32(query_final_handle_path(next->region->file_handle));
        if (dir_final.empty() || file_final.empty()) {
            throw std::runtime_error("Failed to resolve canonical handle path for: " + display_path);
        }
        if (dir_final.back() != L'\\') dir_final.push_back(L'\\');
        if (file_final.size() <= dir_final.size() || file_final.compare(0, dir_final.size(), dir_final) != 0) {
            throw std::runtime_error("Shard resolves outside checkpoint directory: " + display_path);
        }
    }

    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(next->region->file_handle, &sz) || sz.QuadPart < 8) {
        throw std::runtime_error("Invalid safetensors file size: " + display_path);
    }
    next->region->size = static_cast<uint64_t>(sz.QuadPart);
    next->region->map_handle = CreateFileMappingW(next->region->file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!next->region->map_handle) {
        throw std::runtime_error("CreateFileMappingW failed for: " + display_path);
    }
    next->region->data = static_cast<const uint8_t*>(
        MapViewOfFile(next->region->map_handle, FILE_MAP_READ, 0, 0, 0)
    );
    if (!next->region->data) {
        throw std::runtime_error("MapViewOfFile failed for: " + display_path);
    }
#else
    if (!confined_dir.empty()) {
        int dirfd = ::open(confined_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd < 0) {
            throw std::runtime_error("Failed to open checkpoint directory: " + path_to_utf8(confined_dir));
        }
        const std::string base = path.filename().string();
        if (base.empty() || base == "." || base == ".." || base.find('/') != std::string::npos) {
            ::close(dirfd);
            throw std::runtime_error("Invalid confined shard filename: " + display_path);
        }
        // P1-F: O_NONBLOCK prevents blocking indefinitely on a FIFO before fstat/S_ISREG rejects it!
        next->region->fd = ::openat(dirfd, base.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        ::close(dirfd);
    } else {
        next->region->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    }
    if (next->region->fd < 0) {
        throw std::runtime_error("Failed to open safetensors file (or refused symlink): " + display_path);
    }
    struct stat st{};
    if (fstat(next->region->fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) {
        throw std::runtime_error("Invalid or non-regular safetensors file: " + display_path);
    }
    next->region->size = static_cast<uint64_t>(st.st_size);
    void* ptr = mmap(nullptr, static_cast<size_t>(next->region->size), PROT_READ, MAP_PRIVATE, next->region->fd, 0);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error("mmap failed for: " + display_path);
    }
#ifdef MADV_SEQUENTIAL
    (void)madvise(ptr, static_cast<size_t>(next->region->size), MADV_SEQUENTIAL);
#endif
    next->region->data = static_cast<const uint8_t*>(ptr);
#endif

    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) {
        hdr_len |= static_cast<uint64_t>(next->region->data[i]) << (8 * i);
    }
    if (hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > next->region->size - 8) {
        throw std::runtime_error("Corrupt or oversized safetensors header length in: " + display_path);
    }
    next->data_start = 8 + hdr_len;
    const uint64_t payload_bytes = next->region->size - next->data_start;

    JsonDoc doc{
        yyjson_read(reinterpret_cast<const char*>(next->region->data + 8), static_cast<size_t>(hdr_len), 0),
        &yyjson_doc_free
    };
    if (!doc) {
        throw std::runtime_error("Invalid safetensors JSON header in: " + display_path);
    }

    yyjson_val* root = yyjson_doc_get_root(doc.get());
    if (!yyjson_is_obj(root)) {
        throw std::runtime_error("Safetensors header root is not a JSON object: " + display_path);
    }

    const size_t obj_sz = yyjson_obj_size(root);
    next->entries.reserve(obj_sz);

    struct Interval { uint64_t a; uint64_t b; };
    std::vector<Interval> intervals;
    intervals.reserve(obj_sz);

    yyjson_obj_iter it = yyjson_obj_iter_with(root);
    while (yyjson_obj_iter_has_next(&it)) {
        yyjson_val* key = yyjson_obj_iter_next(&it);
        yyjson_val* val = yyjson_obj_iter_get_val(key);
        const char* key_ptr = yyjson_get_str(key);
        const size_t key_len = yyjson_get_len(key);
        if (!key_ptr || key_len == 0 || key_len > kMaxMetadataStringBytes ||
            std::memchr(key_ptr, '\0', key_len) != nullptr) {
            throw std::runtime_error("Invalid safetensors tensor key in: " + display_path);
        }
        std::string name(key_ptr, key_len);
        if (name == "__metadata__") continue;

        if (!yyjson_is_obj(val)) {
            throw std::runtime_error("Malformed safetensors entry (not an object): " + name);
        }
        yyjson_val* dt = yyjson_obj_get(val, "dtype");
        yyjson_val* sh = yyjson_obj_get(val, "shape");
        yyjson_val* offs = yyjson_obj_get(val, "data_offsets");
        if (!yyjson_is_str(dt) || !yyjson_is_arr(sh) || !yyjson_is_arr(offs) || yyjson_arr_size(offs) != 2) {
            throw std::runtime_error("Malformed safetensors entry metadata: " + name);
        }

        Impl::Entry e;
        e.dtype.assign(yyjson_get_str(dt), yyjson_get_len(dt));
        const size_t elem_size = safetensors_dtype_size(e.dtype);
        if (elem_size == 0) {
            throw std::runtime_error("Unsupported safetensors dtype '" + e.dtype + "' for: " + name);
        }

        const size_t rank = yyjson_arr_size(sh);
        if (rank > kMaxTensorRank) {
            throw std::runtime_error("Excessive tensor rank for: " + name);
        }
        e.shape.reserve(rank);
        uint64_t nelems = 1;
        yyjson_arr_iter sit = yyjson_arr_iter_with(sh);
        while (yyjson_arr_iter_has_next(&sit)) {
            yyjson_val* dv = yyjson_arr_iter_next(&sit);
            if (!yyjson_is_uint(dv)) {
                throw std::runtime_error("Non-integer or negative shape dimension for: " + name);
            }
            const uint64_t dim = yyjson_get_uint(dv);
            if (dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("Shape dimension overflow for: " + name);
            }
            e.shape.push_back(static_cast<int64_t>(dim));
            nelems = checked_mul_u64(nelems, dim, "tensor shape elements");
        }
        const uint64_t expected_bytes = checked_mul_u64(nelems, static_cast<uint64_t>(elem_size), "tensor byte size");

        yyjson_val* o0 = yyjson_arr_get(offs, 0);
        yyjson_val* o1 = yyjson_arr_get(offs, 1);
        if (!yyjson_is_uint(o0) || !yyjson_is_uint(o1)) {
            throw std::runtime_error("Invalid data_offsets type for: " + name);
        }
        e.start = yyjson_get_uint(o0);
        e.end = yyjson_get_uint(o1);
        if (e.start > e.end || e.end > payload_bytes || (e.end - e.start) != expected_bytes) {
            throw std::runtime_error("Safetensors data_offsets mismatch/out-of-bounds for: " + name);
        }

        if (e.end > e.start) {
            intervals.push_back({e.start, e.end});
        }
        if (!next->entries.emplace(std::move(name), std::move(e)).second) {
            throw std::runtime_error("Duplicate safetensors tensor key in: " + display_path);
        }
    }

    // Verify non-overlapping offsets across all tensors
    std::sort(intervals.begin(), intervals.end(), [](const Interval& x, const Interval& y) {
        return (x.a != y.a) ? (x.a < y.a) : (x.b < y.b);
    });
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].a < intervals[i - 1].b) {
            throw std::runtime_error("Overlapping safetensors tensor data_offsets in: " + display_path);
        }
    }

    impl_ = std::move(next);
}

bool SafetensorsFile::has_tensor(const std::string& name) const noexcept {
    return impl_ && impl_->entries.find(name) != impl_->entries.end();
}

TensorView SafetensorsFile::tensor(const std::string& name) const {
    auto cur = impl_;
    if (!cur) throw std::runtime_error("SafetensorsFile not opened");
    auto it = cur->entries.find(name);
    if (it == cur->entries.end()) {
        throw std::out_of_range("Safetensors tensor not found: " + name);
    }
    const auto& e = it->second;
    TensorView view;
    view.owner = cur->region;
    view.data = cur->region->data + cur->data_start + e.start;
    view.nbytes = static_cast<size_t>(e.end - e.start);
    view.dtype = e.dtype;
    view.shape = e.shape;
    return view;
}

size_t SafetensorsFile::num_tensors() const noexcept {
    return impl_ ? impl_->entries.size() : 0;
}

uint64_t SafetensorsFile::file_size() const noexcept {
    return (impl_ && impl_->region) ? impl_->region->size : 0;
}

uint64_t SafetensorsFile::data_offset() const noexcept {
    return impl_ ? impl_->data_start : 0;
}

const std::filesystem::path& SafetensorsFile::path() const noexcept {
    static const std::filesystem::path kEmpty;
    return impl_ ? impl_->path : kEmpty;
}

} // namespace say_a::fitq2
