// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Single-source GPU runtime compatibility layer for NVIDIA CUDA and AMD ROCm HIP.
// Default build (SAY_A_BACKEND=CUDA) includes native CUDA headers with zero overhead.
// HIP build (SAY_A_BACKEND=HIP, -DSAY_A_USE_HIP=1) maps runtime types & APIs cleanly to HIP
// without external BLAS/cuDNN/rocBLAS/MIOpen dependencies.
#pragma once

#if defined(SAY_A_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// Type aliases for single-source CUDA/HIP host and device code
using cudaError_t      = hipError_t;
using cudaStream_t     = hipStream_t;
using cudaEvent_t      = hipEvent_t;
using cudaGraph_t      = hipGraph_t;
using cudaGraphExec_t  = hipGraphExec_t;
using cudaDeviceProp   = hipDeviceProp_t;
using cudaMemcpyKind   = hipMemcpyKind;
using __nv_bfloat16    = __hip_bfloat16;
using __nv_bfloat162   = __hip_bfloat162;

// Status codes
inline constexpr hipError_t cudaSuccess                     = hipSuccess;
inline constexpr hipError_t cudaErrorInvalidValue           = hipErrorInvalidValue;
inline constexpr hipError_t cudaErrorInvalidConfiguration   = hipErrorInvalidConfiguration;
inline constexpr hipError_t cudaErrorInvalidResourceHandle  = hipErrorInvalidHandle;
inline constexpr hipError_t cudaErrorMemoryAllocation       = hipErrorOutOfMemory;
inline constexpr hipError_t cudaErrorNoDevice               = hipErrorNoDevice;
inline constexpr hipError_t cudaErrorInsufficientDriver     = hipErrorInsufficientDriver;
inline constexpr hipError_t cudaErrorDevicesUnavailable     = hipErrorOperatingSystem;

// Flags & enums
inline constexpr unsigned int cudaHostAllocDefault          = hipHostMallocDefault;
inline constexpr unsigned int cudaStreamNonBlocking         = hipStreamNonBlocking;
inline constexpr unsigned int cudaEventDisableTiming        = hipEventDisableTiming;
inline constexpr hipStreamCaptureMode cudaStreamCaptureModeThreadLocal = hipStreamCaptureModeThreadLocal;
inline constexpr hipStreamCaptureMode cudaStreamCaptureModeRelaxed     = hipStreamCaptureModeRelaxed;
inline constexpr hipMemcpyKind cudaMemcpyHostToDevice       = hipMemcpyHostToDevice;
inline constexpr hipMemcpyKind cudaMemcpyDeviceToHost       = hipMemcpyDeviceToHost;
inline constexpr hipMemcpyKind cudaMemcpyDeviceToDevice     = hipMemcpyDeviceToDevice;

// Runtime API inline wrappers
inline hipError_t cudaGetDevice(int* dev) { return hipGetDevice(dev); }
inline hipError_t cudaSetDevice(int dev) { return hipSetDevice(dev); }
inline hipError_t cudaGetDeviceCount(int* count) { return hipGetDeviceCount(count); }
inline hipError_t cudaGetDeviceProperties(hipDeviceProp_t* prop, int dev) { return hipGetDeviceProperties(prop, dev); }
inline hipError_t cudaDeviceSynchronize() { return hipDeviceSynchronize(); }
inline hipError_t cudaDriverGetVersion(int* ver) { return hipDriverGetVersion(ver); }
inline hipError_t cudaRuntimeGetVersion(int* ver) { return hipRuntimeGetVersion(ver); }
inline hipError_t cudaGetLastError() { return hipGetLastError(); }
inline const char* cudaGetErrorString(hipError_t err) { return hipGetErrorString(err); }

inline hipError_t cudaMalloc(void** ptr, size_t size) { return hipMalloc(ptr, size); }
inline hipError_t cudaFree(void* ptr) { return hipFree(ptr); }
inline hipError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) { return hipHostMalloc(ptr, size, flags); }
inline hipError_t cudaFreeHost(void* ptr) { return hipHostFree(ptr); }
inline hipError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) { return hipMemGetInfo(free_b, total_b); }
inline hipError_t cudaMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind) { return hipMemcpy(dst, src, count, kind); }
inline hipError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, hipMemcpyKind kind, hipStream_t s = nullptr) {
    return hipMemcpyAsync(dst, src, count, kind, s);
}
inline hipError_t cudaMemcpy2DAsync(
    void* dst, size_t dpitch, const void* src, size_t spitch,
    size_t width, size_t height, hipMemcpyKind kind, hipStream_t s = nullptr
) {
    return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, s);
}
inline hipError_t cudaMemset(void* devPtr, int value, size_t count) { return hipMemset(devPtr, value, count); }
inline hipError_t cudaMemsetAsync(void* devPtr, int value, size_t count, hipStream_t s = nullptr) {
    return hipMemsetAsync(devPtr, value, count, s);
}

inline hipError_t cudaStreamCreateWithFlags(hipStream_t* s, unsigned int flags) { return hipStreamCreateWithFlags(s, flags); }
inline hipError_t cudaStreamDestroy(hipStream_t s) { return hipStreamDestroy(s); }
inline hipError_t cudaStreamSynchronize(hipStream_t s) { return hipStreamSynchronize(s); }
inline hipError_t cudaStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned int flags = 0) { return hipStreamWaitEvent(s, e, flags); }
inline hipError_t cudaStreamBeginCapture(hipStream_t s, hipStreamCaptureMode mode) { return hipStreamBeginCapture(s, mode); }
inline hipError_t cudaStreamEndCapture(hipStream_t s, hipGraph_t* g) { return hipStreamEndCapture(s, g); }

inline hipError_t cudaEventCreateWithFlags(hipEvent_t* e, unsigned int flags) { return hipEventCreateWithFlags(e, flags); }
inline hipError_t cudaEventDestroy(hipEvent_t e) { return hipEventDestroy(e); }
inline hipError_t cudaEventRecord(hipEvent_t e, hipStream_t s = nullptr) { return hipEventRecord(e, s); }
inline hipError_t cudaEventSynchronize(hipEvent_t e) { return hipEventSynchronize(e); }

inline hipError_t cudaGraphInstantiate(
    hipGraphExec_t* exec, hipGraph_t graph, void* /*err_node*/, char* /*log_buf*/, size_t /*buf_sz*/
) {
    return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
}
inline hipError_t cudaGraphLaunch(hipGraphExec_t exec, hipStream_t s) { return hipGraphLaunch(exec, s); }
inline hipError_t cudaGraphDestroy(hipGraph_t g) { return hipGraphDestroy(g); }
inline hipError_t cudaGraphExecDestroy(hipGraphExec_t exec) { return hipGraphExecDestroy(exec); }

#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif

namespace say_a::fitq2 {

#if defined(__CUDACC__) || defined(__HIPCC__)
template <typename T>
__device__ __forceinline__ T gpu_shfl_xor_32(T v, int offset) {
#if defined(SAY_A_USE_HIP)
    return __shfl_xor(v, offset, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}

template <typename T>
__device__ __forceinline__ T gpu_shfl_xor_8(T v, int offset) {
#if defined(SAY_A_USE_HIP)
    return __shfl_xor(v, offset, 8);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset);
#endif
}
#endif

inline constexpr const char* gpu_backend_name() noexcept {
#if defined(SAY_A_USE_HIP)
    return "HIP";
#else
    return "CUDA";
#endif
}

} // namespace say_a::fitq2
