// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "say_a/cuda_utils.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#include <wrl/client.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace say_a::fitq2 {
namespace {

inline uint64_t sat_sub(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0u;
}

#if !defined(SAY_A_USE_HIP)
// Zero-dependency runtime NVML loader: queries live per-GPU VRAM usage AND per-process VRAM
// WITHOUT initializing a CUDA primary context (~350-450 MiB) on untouched GPUs.
class NvmlMemProbe {
public:
    static bool query_by_pci_bus_id(
        int pci_domain,
        int pci_bus,
        int pci_device,
        size_t& out_free,
        size_t& out_total,
        size_t& out_self_used
    ) noexcept {
        out_self_used = 0;
        static NvmlMemProbe inst;
        if (!inst.ready_) return false;
        char bus_id[32]{};
        std::snprintf(bus_id, sizeof(bus_id), "%04x:%02x:%02x.0", pci_domain, pci_bus, pci_device);
        void* dev = nullptr;
        if (inst.get_handle_by_pci_(bus_id, &dev) != 0 || !dev) return false;
        NvmlMemory mem{};
        if (inst.get_mem_info_(dev, &mem) != 0 || mem.total == 0) return false;
        out_free = static_cast<size_t>(mem.free);
        out_total = static_cast<size_t>(mem.total);

        const unsigned int self_pid = current_pid();
        out_self_used = inst.query_pid_mem(dev, self_pid);
        return true;
    }

private:
    struct NvmlMemory {
        unsigned long long total;
        unsigned long long free;
        unsigned long long used;
    };
    struct NvmlProcessInfoV2 {
        unsigned int pid;
        unsigned long long usedGpuMemory;
        unsigned int gpuInstanceId;
        unsigned int computeInstanceId;
    };
    struct NvmlProcessInfoV1 {
        unsigned int pid;
        unsigned long long usedGpuMemory;
    };
    static constexpr unsigned long long kNvmlValueNotAvailable = ~0ULL;

    using FnInit = int (*)();
    using FnGetByPci = int (*)(const char*, void**);
    using FnGetMem = int (*)(void*, NvmlMemory*);
    using FnGetProcsV2 = int (*)(void*, unsigned int*, NvmlProcessInfoV2*);
    using FnGetProcsV1 = int (*)(void*, unsigned int*, NvmlProcessInfoV1*);

    bool ready_ = false;
    FnGetByPci get_handle_by_pci_ = nullptr;
    FnGetMem get_mem_info_ = nullptr;
    FnGetProcsV2 get_compute_procs_v2_ = nullptr;
    FnGetProcsV1 get_compute_procs_v1_ = nullptr;

    static unsigned int current_pid() noexcept {
#ifdef _WIN32
        return static_cast<unsigned int>(GetCurrentProcessId());
#else
        return static_cast<unsigned int>(::getpid());
#endif
    }

    size_t query_pid_mem(void* dev, unsigned int pid) const noexcept {
        if (get_compute_procs_v2_) {
            NvmlProcessInfoV2 buf[64]{};
            unsigned int count = 64;
            int rc = get_compute_procs_v2_(dev, &count, buf);
            if (rc == 0 || rc == 7 /* NVML_ERROR_INSUFFICIENT_SIZE */) {
                const unsigned int n = std::min<unsigned int>(count, 64u);
                for (unsigned int i = 0; i < n; ++i) {
                    if (buf[i].pid == pid && buf[i].usedGpuMemory != kNvmlValueNotAvailable) {
                        return static_cast<size_t>(buf[i].usedGpuMemory);
                    }
                }
            }
        } else if (get_compute_procs_v1_) {
            NvmlProcessInfoV1 buf[64]{};
            unsigned int count = 64;
            int rc = get_compute_procs_v1_(dev, &count, buf);
            if (rc == 0 || rc == 7) {
                const unsigned int n = std::min<unsigned int>(count, 64u);
                for (unsigned int i = 0; i < n; ++i) {
                    if (buf[i].pid == pid && buf[i].usedGpuMemory != kNvmlValueNotAvailable) {
                        return static_cast<size_t>(buf[i].usedGpuMemory);
                    }
                }
            }
        }
        return 0;
    }

    NvmlMemProbe() noexcept {
#ifdef _WIN32
        HMODULE mod = LoadLibraryW(L"nvml.dll");
        if (!mod) {
            // Fallback to System32\nvml.dll if not on PATH
            wchar_t sys_dir[MAX_PATH]{};
            UINT n = GetSystemDirectoryW(sys_dir, MAX_PATH);
            if (n > 0 && n < MAX_PATH - 16) {
                std::wstring full = std::wstring(sys_dir, n) + L"\\nvml.dll";
                mod = LoadLibraryW(full.c_str());
            }
        }
        if (!mod) return;
        auto sym = [&](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(mod, name));
        };
#else
        void* mod = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!mod) mod = ::dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        if (!mod) return;
        auto sym = [&](const char* name) -> void* {
            return ::dlsym(mod, name);
        };
#endif
        auto fn_init = reinterpret_cast<FnInit>(sym("nvmlInit_v2"));
        if (!fn_init) fn_init = reinterpret_cast<FnInit>(sym("nvmlInit"));
        get_handle_by_pci_ = reinterpret_cast<FnGetByPci>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
        if (!get_handle_by_pci_) {
            get_handle_by_pci_ = reinterpret_cast<FnGetByPci>(sym("nvmlDeviceGetHandleByPciBusId"));
        }
        get_mem_info_ = reinterpret_cast<FnGetMem>(sym("nvmlDeviceGetMemoryInfo"));
        get_compute_procs_v2_ = reinterpret_cast<FnGetProcsV2>(sym("nvmlDeviceGetComputeRunningProcesses_v3"));
        if (!get_compute_procs_v2_) {
            get_compute_procs_v2_ = reinterpret_cast<FnGetProcsV2>(sym("nvmlDeviceGetComputeRunningProcesses_v2"));
        }
        if (!get_compute_procs_v2_) {
            get_compute_procs_v1_ = reinterpret_cast<FnGetProcsV1>(sym("nvmlDeviceGetComputeRunningProcesses"));
        }
        if (fn_init && get_handle_by_pci_ && get_mem_info_ && fn_init() == 0) {
            ready_ = true;
        }
    }
};
#endif

std::string format_cuda_ver(int v) {
    if (v <= 0) return "none";
#if defined(SAY_A_USE_HIP)
    // HIP version encoding: major*10000000 + minor*100000 + patch
    if (v >= 10000000) {
        int maj = v / 10000000;
        int min = (v / 100000) % 100;
        return std::to_string(maj) + "." + std::to_string(min);
    }
#endif
    return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

bool hip_arch_is_supported(const std::string& arch) noexcept {
    if (arch.rfind("gfx11", 0) == 0) return true; // RDNA3 / Strix Halo (gfx1100..1151)
    if (arch.rfind("gfx12", 0) == 0) return true; // RDNA4 (gfx1200..1201)
    if (arch.rfind("gfx103", 0) == 0) return true; // RDNA2 (gfx1030..1036)
    if (arch == "gfx90a" || arch == "gfx942") return true; // CDNA2 / CDNA3
    return false;
}

bool hip_arch_supports_bf16(const std::string& arch) noexcept {
    if (arch.rfind("gfx11", 0) == 0) return true;
    if (arch.rfind("gfx12", 0) == 0) return true;
    if (arch == "gfx90a" || arch == "gfx942") return true;
    return false;
}

} // namespace

CudaDeviceGuard::CudaDeviceGuard(int device_idx) {
    if (device_idx < 0) return;
    int cur = -1;
    cudaError_t err = cudaGetDevice(&cur);
    if (err == cudaSuccess) {
        prev_device_ = cur;
        if (cur == device_idx) return;
    }
    status_ = cudaSetDevice(device_idx);
    if (status_ == cudaSuccess) {
        switched_ = true;
    }
}

CudaDeviceGuard::~CudaDeviceGuard() {
    if (switched_ && prev_device_ >= 0) {
        (void)cudaSetDevice(prev_device_);
    }
}

DeviceBuffer::DeviceBuffer(size_t bytes, int device_idx) {
    cudaError_t err = allocate(bytes, device_idx);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
    }
}

DeviceBuffer::~DeviceBuffer() {
    reset();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      device_(std::exchange(other.device_, -1)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = std::exchange(other.ptr_, nullptr);
        size_ = std::exchange(other.size_, 0);
        device_ = std::exchange(other.device_, -1);
    }
    return *this;
}

cudaError_t DeviceBuffer::allocate(size_t bytes, int device_idx) {
    int target_dev = device_idx;
    if (target_dev < 0) {
        cudaError_t gerr = cudaGetDevice(&target_dev);
        if (gerr != cudaSuccess) return gerr;
    }
    if (bytes == 0) {
        reset();
        device_ = target_dev;
        return cudaSuccess;
    }
    CudaDeviceGuard guard(target_dev);
    if (guard.status() != cudaSuccess) return guard.status();

    void* next_ptr = nullptr;
    cudaError_t err = cudaMalloc(&next_ptr, bytes);
    if (err != cudaSuccess) {
        return err; // Leave existing allocation intact on failure!
    }
    reset();
    ptr_ = next_ptr;
    size_ = bytes;
    device_ = target_dev;
    return cudaSuccess;
}

void DeviceBuffer::reset() noexcept {
    if (ptr_) {
        CudaDeviceGuard guard(device_);
        (void)cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
        device_ = -1;
    }
}

PinnedBuffer::PinnedBuffer(size_t bytes) {
    cudaError_t err = allocate(bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err));
    }
}

PinnedBuffer::~PinnedBuffer() {
    reset();
}

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = std::exchange(other.ptr_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

cudaError_t PinnedBuffer::allocate(size_t bytes) {
    if (bytes == 0) {
        reset();
        return cudaSuccess;
    }
    void* next_ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&next_ptr, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) return err;
    reset();
    ptr_ = next_ptr;
    size_ = bytes;
    return cudaSuccess;
}

void PinnedBuffer::reset() noexcept {
    if (ptr_) {
        (void)cudaFreeHost(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
}

CudaStream::CudaStream(int device_idx) {
    int target_dev = device_idx;
    if (target_dev < 0) {
        cudaError_t gerr = cudaGetDevice(&target_dev);
        if (gerr != cudaSuccess) {
            throw std::runtime_error(std::string("cudaGetDevice failed: ") + cudaGetErrorString(gerr));
        }
    }
    CudaDeviceGuard guard(target_dev);
    if (guard.status() != cudaSuccess) {
        throw std::runtime_error(std::string("cudaSetDevice failed: ") + cudaGetErrorString(guard.status()));
    }
    cudaError_t err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(err));
    }
    device_ = target_dev;
}

CudaStream::~CudaStream() {
    if (stream_) {
        CudaDeviceGuard guard(device_);
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
        device_ = -1;
    }
}

CudaStream::CudaStream(CudaStream&& other) noexcept
    : stream_(std::exchange(other.stream_, nullptr)),
      device_(std::exchange(other.device_, -1)) {}

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
    if (this != &other) {
        if (stream_) {
            CudaDeviceGuard guard(device_);
            (void)cudaStreamDestroy(stream_);
        }
        stream_ = std::exchange(other.stream_, nullptr);
        device_ = std::exchange(other.device_, -1);
    }
    return *this;
}

cudaError_t CudaStream::synchronize() const noexcept {
    if (!stream_) return cudaErrorInvalidResourceHandle;
    CudaDeviceGuard guard(device_);
    if (guard.status() != cudaSuccess) return guard.status();
    return cudaStreamSynchronize(stream_);
}

bool GpuInfo::is_supported() const noexcept {
    if (is_hip) {
        return hip_arch_is_supported(arch_name) && (wave_size == 32 || wave_size == 64);
    }
#if defined(SAY_A_USE_HIP)
    return false;
#else
#ifndef SAY_A_CUDA_MIN_CC
#define SAY_A_CUDA_MIN_CC 61
#endif
    const int cc = major * 10 + minor;
    if (cc < SAY_A_CUDA_MIN_CC) return false;
#if defined(SAY_A_CUDA_REAL) && defined(SAY_A_CUDA_PTX)
    // WMMA dispatch checks physical CC; require a matching compiled image (real cubin or PTX).
    const int floor = (cc >= 80) ? 80 : ((cc >= 75) ? 75 : SAY_A_CUDA_MIN_CC);
    constexpr int kReal[] = {SAY_A_CUDA_REAL};
    for (int sm : kReal) {
        if (sm > 0 && sm >= floor && (sm / 10) == major && sm <= cc) return true;
    }
    constexpr int kPtx[] = {SAY_A_CUDA_PTX};
    for (int sm : kPtx) {
        if (sm > 0 && sm >= floor && sm <= cc) return true;
    }
    return false;
#else
    return true;
#endif
#endif
}

bool GpuInfo::supports_bf16() const noexcept {
    if (is_hip) {
        return hip_arch_supports_bf16(arch_name);
    }
    return (major * 10 + minor) >= 80;
}

uint64_t GpuInfo::safe_available_vram(uint64_t pending_bytes) const noexcept {
    if (!cuda_mem_valid) return 0u;
    uint64_t cap = static_cast<uint64_t>(free_bytes);
    uint64_t reserve = 512ull * 1024ull * 1024ull;
    if (dxgi_valid) {
        const uint64_t dxgi_headroom = sat_sub(
            static_cast<uint64_t>(dxgi_local_budget),
            static_cast<uint64_t>(dxgi_local_usage)
        );
        cap = std::min(cap, dxgi_headroom);
        reserve = std::max(reserve, static_cast<uint64_t>(dxgi_local_budget) / 10u);
    }
    cap = sat_sub(cap, pending_bytes);
    return sat_sub(cap, reserve);
}

uint64_t HostMemoryInfo::recommended_pinned_cap_bytes() const noexcept {
    if (!valid || avail_phys_bytes < (512ull * 1024ull * 1024ull)) return 0u;
    uint64_t cap = 128ull * 1024ull * 1024ull;
    cap = std::min(cap, total_phys_bytes / 128u);
    cap = std::min(cap, avail_phys_bytes / 16u);
    if (avail_commit_bytes > 0) {
        cap = std::min(cap, avail_commit_bytes / 32u);
    }
    return cap;
}

uint64_t HostMemoryInfo::recommended_pinned_offload_bytes() const noexcept {
    // Allow direct pinned storage of CPU-offloaded Tower/Core weights (eliminates CPU memcpy & sync stalls)
    // while strictly leaving >= 2.5 GiB of unpinned available RAM so laptops never hit OS OOM.
    constexpr uint64_t kMinHeadroom = 2560ull << 20;
    if (!valid || avail_phys_bytes <= kMinHeadroom + (128ull << 20)) return 0u;
    uint64_t cap = 3072ull << 20; // up to 3.0 GiB (covers full 2.03 GiB BF16 Audio Tower + headroom)
    cap = std::min(cap, total_phys_bytes / 4u);
    cap = std::min(cap, avail_phys_bytes / 3u);
    cap = std::min(cap, sat_sub(avail_phys_bytes, kMinHeadroom));
    if (avail_commit_bytes > 0) {
        cap = std::min(cap, avail_commit_bytes / 4u);
    }
    return cap;
}

HostMemoryInfo query_host_memory() {
    HostMemoryInfo out;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out.valid = true;
        out.total_phys_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        out.avail_phys_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }
    PERFORMANCE_INFORMATION pi{};
    pi.cb = sizeof(pi);
    if (GetPerformanceInfo(&pi, sizeof(pi))) {
        const uint64_t page_sz = static_cast<uint64_t>(pi.PageSize);
        const uint64_t avail_pages = sat_sub(
            static_cast<uint64_t>(pi.CommitLimit),
            static_cast<uint64_t>(pi.CommitTotal)
        );
        out.avail_commit_bytes = avail_pages * page_sz;
    }
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        out.process_rss_bytes = static_cast<uint64_t>(pmc.PrivateUsage);
    }
#elif defined(__linux__)
    std::ifstream mi("/proc/meminfo");
    if (mi) {
        std::string key, unit;
        uint64_t val = 0;
        uint64_t commit_limit = 0, committed_as = 0;
        while (mi >> key >> val) {
            std::getline(mi, unit);
            if (key == "MemTotal:") out.total_phys_bytes = val * 1024ull;
            else if (key == "MemAvailable:") out.avail_phys_bytes = val * 1024ull;
            else if (key == "CommitLimit:") commit_limit = val * 1024ull;
            else if (key == "Committed_AS:") committed_as = val * 1024ull;
        }
        out.valid = (out.total_phys_bytes > 0);
        if (commit_limit > 0) {
            out.avail_commit_bytes = sat_sub(commit_limit, committed_as);
        }
    }
    std::ifstream ps("/proc/self/status");
    if (ps) {
        std::string key, unit;
        uint64_t val = 0;
        uint64_t rss_anon = 0, vm_rss = 0;
        while (ps >> key) {
            if (key == "RssAnon:" && (ps >> val)) {
                rss_anon = val * 1024ull;
            } else if (key == "VmRSS:" && (ps >> val)) {
                vm_rss = val * 1024ull;
            }
            std::getline(ps, unit);
        }
        out.process_rss_bytes = (rss_anon > 0) ? rss_anon : vm_rss;
    }
#endif
    return out;
}

void release_unused_host_memory() noexcept {
#if defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

GpuInfo probe_gpu_memory(int device_idx, bool allow_cuda_ctx_init) {
    GpuInfo info;
    info.index = device_idx;

    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, device_idx);
    if (err != cudaSuccess) {
        info.last_error = err;
        return info;
    }
    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.sms = prop.multiProcessorCount;
    info.wave_size = (prop.warpSize > 0) ? prop.warpSize : 32;
    info.max_grid[0] = prop.maxGridSize[0];
    info.max_grid[1] = prop.maxGridSize[1];
    info.max_grid[2] = prop.maxGridSize[2];
    info.integrated = (prop.integrated != 0);
    info.total_bytes = prop.totalGlobalMem;
#if defined(SAY_A_USE_HIP)
    info.is_hip = true;
    info.tcc_driver = false;
    {
        std::string full_arch = prop.gcnArchName;
        const auto colon = full_arch.find(':');
        info.arch_name = (colon == std::string::npos) ? full_arch : full_arch.substr(0, colon);
        if (info.arch_name.empty()) {
            info.arch_name = "gfx" + std::to_string(prop.major) + std::to_string(prop.minor);
        }
    }
#else
    info.is_hip = false;
    info.tcc_driver = (prop.tccDriver != 0);
    info.arch_name = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#endif

#if !defined(SAY_A_USE_HIP)
    // Prefer zero-context NVML memory query so untouched sibling GPUs consume 0 MiB CUDA context VRAM.
    if (NvmlMemProbe::query_by_pci_bus_id(
            prop.pciDomainID, prop.pciBusID, prop.pciDeviceID,
            info.free_bytes, info.total_bytes, info.process_vram_bytes)) {
        info.cuda_mem_valid = true;
        info.nvml_mem_valid = true;
    }
#endif
    if (!info.cuda_mem_valid && allow_cuda_ctx_init) {
        CudaDeviceGuard guard(device_idx);
        if (guard.status() == cudaSuccess) {
            cudaError_t merr = cudaMemGetInfo(&info.free_bytes, &info.total_bytes);
            if (merr == cudaSuccess) {
                info.cuda_mem_valid = true;
            } else {
                info.last_error = merr;
            }
        } else {
            info.last_error = guard.status();
        }
    }

#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
    // On WDDM adapters, match exact DXGI adapter by LUID and physical node index.
    // On TCC adapters, luidDeviceNodeMask is undefined per CUDA headers -> skip DXGI.
    const unsigned node_mask = static_cast<unsigned>(prop.luidDeviceNodeMask);
    if (!info.tcc_driver && node_mask != 0u && std::has_single_bit(node_mask)) {
        const UINT node_index = static_cast<UINT>(std::countr_zero(node_mask));
        using Microsoft::WRL::ComPtr;
        ComPtr<IDXGIFactory4> factory;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
            LUID target_luid{};
            static_assert(sizeof(target_luid) == 8, "Unexpected LUID size");
            std::memcpy(&target_luid, prop.luid, sizeof(target_luid));

            ComPtr<IDXGIAdapter1> adapter;
            if (SUCCEEDED(factory->EnumAdapterByLuid(target_luid, IID_PPV_ARGS(&adapter)))) {
                ComPtr<IDXGIAdapter3> adapter3;
                if (SUCCEEDED(adapter.As(&adapter3))) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO local_mem{};
                    if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(
                            node_index, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_mem))) {
                        info.dxgi_valid = true;
                        info.dxgi_local_budget = static_cast<size_t>(local_mem.Budget);
                        info.dxgi_local_usage = static_cast<size_t>(local_mem.CurrentUsage);
                    }
                    DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_mem{};
                    if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(
                            node_index, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal_mem))) {
                        info.dxgi_nonlocal_budget = static_cast<size_t>(nonlocal_mem.Budget);
                        info.dxgi_nonlocal_usage = static_cast<size_t>(nonlocal_mem.CurrentUsage);
                    }
                }
            }
        }
    }
#endif

    return info;
}

GpuProbeResult probe_all_gpus(bool allow_cuda_ctx_init) {
    GpuProbeResult res;
    (void)cudaRuntimeGetVersion(&res.runtime_api_version);
    (void)cudaDriverGetVersion(&res.driver_api_version);

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    res.cuda_error = err;

#if defined(SAY_A_USE_HIP)
    if (err == cudaErrorInsufficientDriver) {
        res.status = ProbeStatus::InsufficientDriver;
        std::ostringstream oss;
        oss << "AMD ROCm / HIP runtime or driver is incompatible "
            << "(HIP runtime " << format_cuda_ver(res.runtime_api_version)
            << ", driver " << format_cuda_ver(res.driver_api_version) << ").";
        res.diagnostic = oss.str();
        return res;
    }
    if (err == cudaErrorNoDevice || (err == cudaSuccess && count == 0)) {
        res.status = ProbeStatus::NoDevice;
        res.diagnostic = "No HIP-capable AMD GPU detected.";
        return res;
    }
#else
    if (err == cudaErrorInsufficientDriver || err == cudaErrorSystemDriverMismatch) {
        res.status = ProbeStatus::InsufficientDriver;
        std::ostringstream oss;
        oss << "NVIDIA display driver is too old for this engine build "
            << "(runtime CUDA " << format_cuda_ver(res.runtime_api_version)
            << ", driver CUDA " << format_cuda_ver(res.driver_api_version) << "). "
            << "Update the NVIDIA display driver (minimum 528.33, recommended 572.61+); "
            << "installing the CUDA Toolkit is not required.";
        res.diagnostic = oss.str();
        return res;
    }
    if (err == cudaErrorNoDevice || (err == cudaSuccess && count == 0)) {
        res.status = ProbeStatus::NoDevice;
        res.diagnostic = "No CUDA-capable NVIDIA GPU detected.";
        return res;
    }
#endif
    if (err == cudaErrorDevicesUnavailable) {
        res.status = ProbeStatus::DeviceUnavailable;
        res.diagnostic = std::string("All ") + gpu_backend_name() + " devices are currently busy or unavailable.";
        return res;
    }
    if (err != cudaSuccess) {
        res.status = ProbeStatus::Error;
        res.diagnostic = std::string("GetDeviceCount failed: ") + cudaGetErrorString(err);
        return res;
    }

    res.gpus.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        res.gpus.push_back(probe_gpu_memory(i, allow_cuda_ctx_init));
    }
    res.status = ProbeStatus::Ready;
    return res;
}

std::vector<GpuInfo> enumerate_gpus() {
    GpuProbeResult res = probe_all_gpus();
    if (res.status == ProbeStatus::Ready) {
        return res.gpus;
    }
    if (res.status == ProbeStatus::NoDevice) {
        return {};
    }
    throw std::runtime_error(res.diagnostic);
}

int select_best_gpu(const GpuProbeResult& probe, int requested_idx) {
    if (probe.status != ProbeStatus::Ready || probe.gpus.empty()) {
        throw std::runtime_error(std::string("No ready ") + gpu_backend_name() + " GPU available: " + probe.diagnostic);
    }
    if (requested_idx >= 0) {
        if (static_cast<size_t>(requested_idx) >= probe.gpus.size()) {
            throw std::runtime_error(std::string("Requested ") + gpu_backend_name() + " device index out of range: " + std::to_string(requested_idx));
        }
        const auto& g = probe.gpus[static_cast<size_t>(requested_idx)];
        if (!g.is_supported()) {
            throw std::runtime_error("Requested GPU " + g.name + " (" + g.arch_name + ") is not supported by FITQ 2.0.");
        }
        return requested_idx;
    }
    int best_idx = -1;
    uint64_t best_avail = 0;
    for (const auto& g : probe.gpus) {
        if (!g.is_supported()) continue;
        const uint64_t av = g.safe_available_vram();
        if (best_idx < 0 || av > best_avail) {
            best_avail = av;
            best_idx = g.index;
        }
    }
    if (best_idx < 0) {
#if defined(SAY_A_USE_HIP)
        throw std::runtime_error("No supported AMD HIP GPU found (requires RDNA2/3/4 gfx103x/11xx/12xx or CDNA gfx90a/942).");
#else
        throw std::runtime_error("No CUDA GPU compatible with this Say-A build was found.");
#endif
    }
    return best_idx;
}

struct VramBudgetWatcher::Impl {
    int device_idx = 0;
    bool dxgi_event_active = false;
#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;
    HANDLE event_handle = nullptr;
    DWORD cookie = 0;
#endif
};

VramBudgetWatcher::VramBudgetWatcher(int device_idx) : impl_(new Impl()) {
    impl_->device_idx = device_idx;
#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_idx) != cudaSuccess) return;
    const unsigned node_mask = static_cast<unsigned>(prop.luidDeviceNodeMask);
    if (prop.tccDriver != 0 || node_mask == 0u || !std::has_single_bit(node_mask)) return;

    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return;

    LUID target_luid{};
    std::memcpy(&target_luid, prop.luid, sizeof(target_luid));
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapterByLuid(target_luid, IID_PPV_ARGS(&adapter)))) return;
    if (FAILED(adapter.As(&impl_->adapter3))) return;

    impl_->event_handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!impl_->event_handle) return;

    if (SUCCEEDED(impl_->adapter3->RegisterVideoMemoryBudgetChangeNotificationEvent(
            impl_->event_handle, &impl_->cookie))) {
        impl_->dxgi_event_active = true;
        // Consume immediate initial registration signal so poll_budget_changed() reports subsequent drops only.
        (void)WaitForSingleObject(impl_->event_handle, 0);
    } else {
        CloseHandle(impl_->event_handle);
        impl_->event_handle = nullptr;
        impl_->adapter3.Reset();
    }
#endif
}

VramBudgetWatcher::~VramBudgetWatcher() {
    if (!impl_) return;
#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
    if (impl_->dxgi_event_active && impl_->adapter3) {
        impl_->adapter3->UnregisterVideoMemoryBudgetChangeNotification(impl_->cookie);
    }
    if (impl_->event_handle) {
        CloseHandle(impl_->event_handle);
    }
#endif
    delete impl_;
    impl_ = nullptr;
}

bool VramBudgetWatcher::poll_budget_changed() noexcept {
    if (!impl_) return false;
#if defined(_WIN32) && !defined(SAY_A_USE_HIP)
    if (impl_->dxgi_event_active && impl_->event_handle) {
        return WaitForSingleObject(impl_->event_handle, 0) == WAIT_OBJECT_0;
    }
#endif
    return false;
}

GpuInfo VramBudgetWatcher::query_now() const {
    return probe_gpu_memory(impl_ ? impl_->device_idx : 0);
}

bool VramBudgetWatcher::active() const noexcept {
    return impl_ && impl_->dxgi_event_active;
}

} // namespace say_a::fitq2
