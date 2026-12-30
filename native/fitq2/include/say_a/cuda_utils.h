// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include "say_a/gpu_compat.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace say_a::fitq2 {

// RAII device switcher restoring prior CUDA device on scope exit.
class CudaDeviceGuard {
public:
    explicit CudaDeviceGuard(int device_idx);
    ~CudaDeviceGuard();

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

    cudaError_t status() const noexcept { return status_; }

private:
    int prev_device_ = -1;
    bool switched_ = false;
    cudaError_t status_ = cudaSuccess;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes, int device_idx = -1);
    ~DeviceBuffer();

    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Allocates a fresh buffer before freeing previous storage when possible.
    cudaError_t allocate(size_t bytes, int device_idx = -1);
    void reset() noexcept;

    void* data() const noexcept { return ptr_; }
    template <typename T>
    T* as() const noexcept { return static_cast<T*>(ptr_); }
    size_t size() const noexcept { return size_; }
    int device() const noexcept { return device_; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
    int device_ = -1;
};

class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t bytes);
    ~PinnedBuffer();

    PinnedBuffer(PinnedBuffer&& other) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    cudaError_t allocate(size_t bytes);
    void reset() noexcept;

    void* data() const noexcept { return ptr_; }
    template <typename T>
    T* as() const noexcept { return static_cast<T*>(ptr_); }
    size_t size() const noexcept { return size_; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

class CudaStream {
public:
    explicit CudaStream(int device_idx = -1);
    ~CudaStream();

    CudaStream(CudaStream&& other) noexcept;
    CudaStream& operator=(CudaStream&& other) noexcept;
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const noexcept { return stream_; }
    int device() const noexcept { return device_; }
    cudaError_t synchronize() const noexcept;

private:
    cudaStream_t stream_ = nullptr;
    int device_ = -1;
};

enum class ProbeStatus {
    Ready,
    NoDevice,
    InsufficientDriver,
    DeviceUnavailable,
    Error,
};

struct GpuInfo {
    int index = 0;
    std::string name;
    std::string arch_name; // e.g. "sm_86" (CUDA) or "gfx1100" (HIP)
    int major = 0;
    int minor = 0;
    int sms = 0;
    int wave_size = 32;
    int max_grid[3] = {0, 0, 0};
    bool is_hip = false;
    bool integrated = false;
    bool tcc_driver = false;
    bool cuda_mem_valid = false;
    bool nvml_mem_valid = false;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    size_t process_vram_bytes = 0; // Live driver-reported VRAM used by THIS say-a process on this GPU (0 if untouched)
    bool dxgi_valid = false;
    size_t dxgi_local_budget = 0;
    size_t dxgi_local_usage = 0;
    size_t dxgi_nonlocal_budget = 0;
    size_t dxgi_nonlocal_usage = 0;
    cudaError_t last_error = cudaSuccess;

    bool is_supported() const noexcept;
    bool supports_bf16() const noexcept;

    uint64_t used_vram_bytes() const noexcept {
        return (cuda_mem_valid && total_bytes >= free_bytes)
                   ? static_cast<uint64_t>(total_bytes - free_bytes)
                   : 0u;
    }

    // True when another process appears to occupy >= 1.5 GiB on this dedicated GPU.
    bool has_competing_workload(uint64_t own_used_bytes = 0) const noexcept {
        if (integrated || !cuda_mem_valid) return false;
        const uint64_t u = used_vram_bytes();
        const uint64_t own = std::max<uint64_t>(own_used_bytes, static_cast<uint64_t>(process_vram_bytes));
        const uint64_t other = (u > own) ? (u - own) : 0u;
        return other >= (1536ull << 20);
    }

    // Conservative saturating headroom combining GPU free and WDDM DXGI budget.
    uint64_t safe_available_vram(uint64_t pending_bytes = 0) const noexcept;
};

struct GpuProbeResult {
    ProbeStatus status = ProbeStatus::Error;
    cudaError_t cuda_error = cudaSuccess;
    int driver_api_version = 0;   // e.g. 12080 for CUDA 12.8
    int runtime_api_version = 0;  // e.g. 12080 for CUDA 12.8
    std::string diagnostic;
    std::vector<GpuInfo> gpus;
};

struct HostMemoryInfo {
    bool valid = false;
    uint64_t total_phys_bytes = 0;
    uint64_t avail_phys_bytes = 0;
    uint64_t avail_commit_bytes = 0;
    uint64_t process_rss_bytes = 0;

    // Bounded pinned staging ceiling safe on 16 GiB desktops under memory pressure.
    uint64_t recommended_pinned_cap_bytes() const noexcept;

    // Larger safe pinned ceiling for direct zero-memcpy CPU-offloaded Tower/Core weights.
    uint64_t recommended_pinned_offload_bytes() const noexcept;
};

GpuProbeResult probe_all_gpus(bool allow_cuda_ctx_init = true);
GpuInfo probe_gpu_memory(int device_idx, bool allow_cuda_ctx_init = true);
HostMemoryInfo query_host_memory();
// Returns freed heap arena pages back to the OS (prevents multi-GB zombie RSS after GPU/model swaps on glibc).
void release_unused_host_memory() noexcept;

// Convenience wrapper returning GPUs on Ready or empty vector on NoDevice.
std::vector<GpuInfo> enumerate_gpus();

// Single-source-of-truth capability-driven GPU selector (sm_61+ on CUDA 12.x / sm_75+ on CUDA 13+, highest safe headroom when requested < 0).
int select_best_gpu(const GpuProbeResult& probe, int requested_idx = -1);

// Live OS/WDDM VRAM budget change watcher (Win32 IDXGIAdapter3 notification event on Windows,
// lightweight cudaMemGetInfo probe on Linux). Zero-overhead check during inference!
class VramBudgetWatcher {
public:
    explicit VramBudgetWatcher(int device_idx);
    ~VramBudgetWatcher();

    VramBudgetWatcher(const VramBudgetWatcher&) = delete;
    VramBudgetWatcher& operator=(const VramBudgetWatcher&) = delete;

    // Non-blocking check: returns true if WDDM/OS signaled a budget change or VRAM is over budget.
    bool poll_budget_changed() noexcept;

    // Queries current live GPU memory usage/budget for this device.
    GpuInfo query_now() const;

    bool active() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace say_a::fitq2
