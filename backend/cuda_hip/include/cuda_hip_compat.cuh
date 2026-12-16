#pragma once

// =============================================================================
// Unified CUDA / AMD HIP compatibility layer for gpubio STAR 2.7.11b backend.
// Single source compiles with either `nvcc` (NVIDIA CUDA) or `hipcc` (AMD ROCm).
// Zero raw CUDA-only APIs and zero hardcoded warpSize==32 assumptions.
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    #include <hip/hip_runtime.h>
    #define GPUBIO_BACKEND_HIP 1
    #define GPUBIO_BACKEND_CUDA 0

    using gpuError_t       = hipError_t;
    using gpuStream_t      = hipStream_t;
    using gpuEvent_t       = hipEvent_t;
    using gpuDeviceProp_t  = hipDeviceProp_t;

    #define gpuSuccess                 hipSuccess
    #define gpuGetErrorString          hipGetErrorString
    #define gpuGetDeviceCount          hipGetDeviceCount
    #define gpuGetDeviceProperties     hipGetDeviceProperties
    #define gpuSetDevice               hipSetDevice
    #define gpuMemGetInfo              hipMemGetInfo
    #define gpuMalloc                  hipMalloc
    #define gpuFree                    hipFree
    #define gpuHostMalloc              hipHostMalloc
    #define gpuHostMallocDefault       hipHostMallocDefault
    #define gpuHostMallocMapped        hipHostMallocMapped
    #define gpuHostMallocWriteCombined hipHostMallocWriteCombined
    #define gpuHostGetDevicePointer    hipHostGetDevicePointer
    #define gpuHostFree                hipHostFree
    #define gpuHostRegister            hipHostRegister
    #define gpuHostRegisterDefault     hipHostRegisterDefault
    #define gpuHostUnregister          hipHostUnregister
    #define gpuMemcpy                  hipMemcpy
    #define gpuMemcpyAsync             hipMemcpyAsync
    #define gpuMemsetAsync             hipMemsetAsync
    #define gpuMemcpyHostToDevice      hipMemcpyHostToDevice
    #define gpuMemcpyDeviceToHost      hipMemcpyDeviceToHost
    #define gpuMemcpyDeviceToDevice    hipMemcpyDeviceToDevice
    #define gpuStreamCreateWithFlags   hipStreamCreateWithFlags
    #define gpuStreamNonBlocking       hipStreamNonBlocking
    #define gpuStreamDestroy           hipStreamDestroy
    #define gpuStreamSynchronize       hipStreamSynchronize
    #define gpuEventCreate             hipEventCreate
    #define gpuEventDestroy            hipEventDestroy
    #define gpuEventRecord             hipEventRecord
    #define gpuStreamWaitEvent         hipStreamWaitEvent
    #define gpuEventSynchronize        hipEventSynchronize
    #define gpuEventElapsedTime        hipEventElapsedTime
    #define gpuDeviceSynchronize       hipDeviceSynchronize
    #define gpuGetLastError            hipGetLastError
    using gpuIpcMemHandle_t = hipIpcMemHandle_t;
    #define gpuIpcGetMemHandle         hipIpcGetMemHandle
    #define gpuIpcOpenMemHandle        hipIpcOpenMemHandle
    #define gpuIpcCloseMemHandle       hipIpcCloseMemHandle
    #define gpuIpcMemLazyEnablePeerAccess hipIpcMemLazyEnablePeerAccess

    // AMD CDNA uses 64-lane wavefronts; RDNA uses 32-lane wavefronts.
    using gpuWarpMask_t = uint64_t;
    #define GPUBIO_HOST_DEVICE __host__ __device__
    #define GPUBIO_DEVICE      __device__
    #define GPUBIO_GLOBAL      __global__
    #define GPUBIO_FORCEINLINE __forceinline__
    #define GPUBIO_NOINLINE    __attribute__((noinline))
    #define GPUBIO_HIP_NOINLINE __attribute__((noinline))
    #define GPUBIO_LAUNCH_BOUNDS(max_t, min_b) __launch_bounds__(max_t, min_b)

    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_ballot32(int pred) {
        return static_cast<uint32_t>(__ballot(pred));
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_ctz32(uint32_t x) {
        return (x == 0u) ? 32u : static_cast<uint32_t>(__ffs(static_cast<int>(x)) - 1);
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_ctz64(uint64_t x) {
        return (x == 0ULL) ? 64u : static_cast<uint32_t>(__ffsll(static_cast<unsigned long long>(x)) - 1);
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_popcount32(uint32_t x) {
        return static_cast<uint32_t>(__popc(x));
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_popcount64(uint64_t x) {
        return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(x)));
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_atomic_add_u32(uint32_t* addr, uint32_t val) {
        return atomicAdd(addr, val);
    }
#elif defined(__CUDACC__) || defined(GPUBIO_ENABLE_CUDA)
    #include <cuda_runtime.h>
    #define GPUBIO_BACKEND_HIP 0
    #define GPUBIO_BACKEND_CUDA 1

    using gpuError_t       = cudaError_t;
    using gpuStream_t      = cudaStream_t;
    using gpuEvent_t       = cudaEvent_t;
    using gpuDeviceProp_t  = cudaDeviceProp;

    #define gpuSuccess                 cudaSuccess
    #define gpuGetErrorString          cudaGetErrorString
    #define gpuGetDeviceCount          cudaGetDeviceCount
    #define gpuGetDeviceProperties     cudaGetDeviceProperties
    #define gpuSetDevice               cudaSetDevice
    #define gpuMemGetInfo              cudaMemGetInfo
    #define gpuMalloc                  cudaMalloc
    #define gpuFree                    cudaFree
    #define gpuHostMalloc              cudaHostAlloc
    #define gpuHostMallocDefault       cudaHostAllocDefault
    #define gpuHostMallocMapped        cudaHostAllocMapped
    #define gpuHostMallocWriteCombined cudaHostAllocWriteCombined
    #define gpuHostGetDevicePointer    cudaHostGetDevicePointer
    #define gpuHostFree                cudaFreeHost
    #define gpuHostRegister            cudaHostRegister
    #define gpuHostRegisterDefault     cudaHostRegisterDefault
    #define gpuHostUnregister          cudaHostUnregister
    #define gpuMemcpy                  cudaMemcpy
    #define gpuMemcpyAsync             cudaMemcpyAsync
    #define gpuMemsetAsync             cudaMemsetAsync
    #define gpuMemcpyHostToDevice      cudaMemcpyHostToDevice
    #define gpuMemcpyDeviceToHost      cudaMemcpyDeviceToHost
    #define gpuMemcpyDeviceToDevice    cudaMemcpyDeviceToDevice
    #define gpuStreamCreateWithFlags   cudaStreamCreateWithFlags
    #define gpuStreamNonBlocking       cudaStreamNonBlocking
    #define gpuStreamDestroy           cudaStreamDestroy
    #define gpuStreamSynchronize       cudaStreamSynchronize
    #define gpuEventCreate             cudaEventCreate
    #define gpuEventDestroy            cudaEventDestroy
    #define gpuEventRecord             cudaEventRecord
    #define gpuStreamWaitEvent         cudaStreamWaitEvent
    #define gpuEventSynchronize        cudaEventSynchronize
    #define gpuEventElapsedTime        cudaEventElapsedTime
    #define gpuDeviceSynchronize       cudaDeviceSynchronize
    #define gpuGetLastError            cudaGetLastError
    using gpuIpcMemHandle_t = cudaIpcMemHandle_t;
    #define gpuIpcGetMemHandle         cudaIpcGetMemHandle
    #define gpuIpcOpenMemHandle        cudaIpcOpenMemHandle
    #define gpuIpcCloseMemHandle       cudaIpcCloseMemHandle
    #define gpuIpcMemLazyEnablePeerAccess cudaIpcMemLazyEnablePeerAccess

    using gpuWarpMask_t = uint32_t;
    #define GPUBIO_HOST_DEVICE __host__ __device__
    #define GPUBIO_DEVICE      __device__
    #define GPUBIO_GLOBAL      __global__
    #define GPUBIO_FORCEINLINE __forceinline__
    #define GPUBIO_NOINLINE    __noinline__
    #define GPUBIO_HIP_NOINLINE __forceinline__
    #define GPUBIO_LAUNCH_BOUNDS(max_t, min_b) __launch_bounds__(max_t, min_b)

    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_ballot32(int pred) {
        return __ballot_sync(0xFFFFFFFFu, pred);
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_ctz32(uint32_t x) {
        return (x == 0u) ? 32u : static_cast<uint32_t>(__ffs(static_cast<int>(x)) - 1);
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_ctz64(uint64_t x) {
        return (x == 0ULL) ? 64u : static_cast<uint32_t>(__ffsll(static_cast<long long>(x)) - 1);
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_popcount32(uint32_t x) {
        return static_cast<uint32_t>(__popc(x));
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_popcount64(uint64_t x) {
        return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(x)));
    }
    GPUBIO_DEVICE GPUBIO_FORCEINLINE uint32_t gpubio_atomic_add_u32(uint32_t* addr, uint32_t val) {
        return atomicAdd(addr, val);
    }
#else
    #define GPUBIO_BACKEND_HIP 0
    #define GPUBIO_BACKEND_CUDA 0
    #define GPUBIO_HOST_DEVICE
    #define GPUBIO_DEVICE
    #define GPUBIO_GLOBAL
    #define GPUBIO_FORCEINLINE inline
    #define GPUBIO_NOINLINE inline
    #define GPUBIO_HIP_NOINLINE inline
    #define GPUBIO_LAUNCH_BOUNDS(max_t, min_b)
#endif

#define GPUBIO_GPU_CHECK(call)                                                     \
    do {                                                                           \
        gpuError_t _err = (call);                                                  \
        if (_err != gpuSuccess) {                                                  \
            std::fprintf(stderr, "[gpubio][cuda_hip] %s failed at %s:%d: %s\n",    \
                         #call, __FILE__, __LINE__, gpuGetErrorString(_err));      \
            return Status::DeviceError;                                            \
        }                                                                          \
    } while (0)
