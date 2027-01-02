/*
 * Copyright (c) 2021-23 chipStar developers
 * Copyright (c) 2022 Henry Linjamäki / Parmance for Argonne National Laboratory
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/**
 * A header for replacing cuda_runtime.h. Purpose of the header is to
 * traslate CUDA API functions to corresponding ones in HIP.
 */

// Catch accidental inclusion of NVidia's cuda_runtime.h header.
#if defined(__CUDA_RUNTIME_H__) && !defined(__CHIP_CUDA_RUNTIME_H__)
#error                                                                         \
    "NVidia's cuda_runtime.h appears to be included (unsupported by chipStar)"
#endif

// Using same include guard name as in CUDA SDK's cuda_runtime.h so it
// gets excluded if it happens to be in the include search paths.
#ifndef __CUDA_RUNTIME_H__
#define __CUDA_RUNTIME_H__

#ifndef __CHIP_CUDA_RUNTIME_H__
#define __CHIP_CUDA_RUNTIME_H__
#endif

// Has to be defined before hip_runtime.h is included.
#ifndef __HIP_PLATFORM_SPIRV__
#define __HIP_PLATFORM_SPIRV__
#endif

// Having __NVCC__ defined makes HIP headers to define
// __HIP_PLATFORM_{NVCC/NVIDIA}__ which clash with other
// __HIP_PLATFORM_*__ defines (mutual exclusivity). Hide __NVCC__
// temporarily.
#pragma push_macro("__NVCC__")
#undef __NVCC__

#include <hip/hip_runtime.h>

#pragma pop_macro("__NVCC__")

// for memset
#ifdef __cplusplus
#include <cstring>
// Host float math overloads (e.g. modf(float, float *)), as CUDA's headers.
#include <math.h>
#else
#warning "cuda_runtime.h is not C compatible"
#endif

// Needed for some CUDA samples.
#ifndef __DRIVER_TYPES_H__
#define __DRIVER_TYPES_H__
#endif

// Pretend to be CUDA 8.0.
#ifndef __CUDART_VERSION__
#define __CUDART_VERSION__ 8000
#endif
#ifndef CUDART_VERSION
#define CUDART_VERSION 8000
#endif

// Pretend compute capability to be 2.0
#ifndef __CUDA_ARCH__
#define __CUDA_ARCH__ 200
#endif

#ifdef __HIP__
// "Defined when compiling CUDA source files." [nvcc v12.2 2.1.]
#define __CUDACC__
#endif

#ifndef __align__
#define __align__(X)  __attribute__((aligned(X)))
#endif

#undef DEPRECATED
#define DEPRECATED                                                             \
  __attribute__((deprecated("This API is marked as deprecated.")))
#undef UNAVAILABLE
#define UNAVAILABLE                                                            \
  __attribute__((unavailable("This CUDA API is not available in HIP")))

// Error codes
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorOutOfMemory hipErrorOutOfMemory
// Deprecated
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorNotInitialized hipErrorNotInitialized
// Deprecated
#define cudaErrorInitializationError hipErrorInitializationError
#define cudaErrorDeinitialized hipErrorDeinitialized
#define cudaErrorProfilerDisabled hipErrorProfilerDisabled
#define cudaErrorProfilerNotInitialized hipErrorProfilerNotInitialized
#define cudaErrorProfilerAlreadyStarted hipErrorProfilerAlreadyStarted
#define cudaErrorProfilerAlreadyStopped hipErrorProfilerAlreadyStopped
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorInvalidPitchValue hipErrorInvalidPitchValue
#define cudaErrorInvalidSymbol hipErrorInvalidSymbol
#define cudaErrorInvalidDevicePointer hipErrorInvalidDevicePointer
#define cudaErrorInvalidMemcpyDirection hipErrorInvalidMemcpyDirection
#define cudaErrorInsufficientDriver hipErrorInsufficientDriver
#define cudaErrorMissingConfiguration hipErrorMissingConfiguration
#define cudaErrorPriorLaunchFailure hipErrorPriorLaunchFailure
#define cudaErrorInvalidDeviceFunction hipErrorInvalidDeviceFunction
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorInvalidImage hipErrorInvalidImage
#define cudaErrorInvalidContext hipErrorInvalidContext
#define cudaErrorContextAlreadyCurrent hipErrorContextAlreadyCurrent
#define cudaErrorMapFailed hipErrorMapFailed
// Deprecated
#define cudaErrorMapBufferObjectFailed hipErrorMapBufferObjectFailed
#define cudaErrorUnmapFailed hipErrorUnmapFailed
#define cudaErrorArrayIsMapped hipErrorArrayIsMapped
#define cudaErrorAlreadyMapped hipErrorAlreadyMapped
#define cudaErrorNoBinaryForGpu hipErrorNoBinaryForGpu
#define cudaErrorAlreadyAcquired hipErrorAlreadyAcquired
#define cudaErrorNotMapped hipErrorNotMapped
#define cudaErrorNotMappedAsArray hipErrorNotMappedAsArray
#define cudaErrorNotMappedAsPointer hipErrorNotMappedAsPointer
#define cudaErrorECCNotCorrectable hipErrorECCNotCorrectable
#define cudaErrorUnsupportedLimit hipErrorUnsupportedLimit
#define cudaErrorContextAlreadyInUse hipErrorContextAlreadyInUse
#define cudaErrorPeerAccessUnsupported hipErrorPeerAccessUnsupported
#define cudaErrorInvalidKernelFile hipErrorInvalidKernelFile
#define cudaErrorInvalidGraphicsContext hipErrorInvalidGraphicsContext
#define cudaErrorInvalidSource hipErrorInvalidSource
#define cudaErrorFileNotFound hipErrorFileNotFound
#define cudaErrorSharedObjectSymbolNotFound hipErrorSharedObjectSymbolNotFound
#define cudaErrorSharedObjectInitFailed hipErrorSharedObjectInitFailed
#define cudaErrorOperatingSystem hipErrorOperatingSystem
#define cudaErrorInvalidHandle hipErrorInvalidHandle
// Deprecated
#define cudaErrorInvalidResourceHandle hipErrorInvalidResourceHandle
#define cudaErrorIllegalState hipErrorIllegalState
#define cudaErrorNotFound hipErrorNotFound
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorIllegalAddress hipErrorIllegalAddress
#define cudaErrorLaunchOutOfResources hipErrorLaunchOutOfResources
#define cudaErrorLaunchTimeOut hipErrorLaunchTimeOut
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorPeerAccessNotEnabled hipErrorPeerAccessNotEnabled
#define cudaErrorSetOnActiveProcess hipErrorSetOnActiveProcess
#define cudaErrorContextIsDestroyed hipErrorContextIsDestroyed
#define cudaErrorAssert hipErrorAssert
#define cudaErrorHostMemoryAlreadyRegistered hipErrorHostMemoryAlreadyRegistered
#define cudaErrorHostMemoryNotRegistered hipErrorHostMemoryNotRegistered
#define cudaErrorLaunchFailure hipErrorLaunchFailure
#define cudaErrorCooperativeLaunchTooLarge hipErrorCooperativeLaunchTooLarge
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaErrorStreamCaptureMerge hipErrorStreamCaptureMerge
#define cudaErrorStreamCaptureUnmatched hipErrorStreamCaptureUnmatched
#define cudaErrorStreamCaptureUnjoined hipErrorStreamCaptureUnjoined
#define cudaErrorStreamCaptureIsolation hipErrorStreamCaptureIsolation
#define cudaErrorStreamCaptureImplicit hipErrorStreamCaptureImplicit
#define cudaErrorCapturedEvent hipErrorCapturedEvent
#define cudaErrorStreamCaptureWrongThread hipErrorStreamCaptureWrongThread
#define cudaErrorGraphExecUpdateFailure hipErrorGraphExecUpdateFailure
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorRuntimeMemory hipErrorRuntimeMemory
#define cudaErrorRuntimeOther hipErrorRuntimeOther
#define cudaErrorTbd hipErrorTbd
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost

// device attributes
#define cudaDevAttrCudaCompatibleBegin hipDeviceAttributeCudaCompatibleBegin
#define cudaDevAttrEccEnabled hipDeviceAttributeEccEnabled
#define cudaDevAttrMaxAccessPolicyWindowSize                                   \
  hipDeviceAttributeAccessPolicyMaxWindowSize
#define cudaDevAttrAsyncEngineCount hipDeviceAttributeAsyncEngineCount
#define cudaDevAttrCanMapHostMemory hipDeviceAttributeCanMapHostMemory
#define cudaDevAttrCanUseHostPointerForRegisteredMem                           \
  hipDeviceAttributeCanUseHostPointerForRegisteredMem
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrComputeMode hipDeviceAttributeComputeMode
#define cudaDevAttrComputePreemptionSupported                                  \
  hipDeviceAttributeComputePreemptionSupported
#define cudaDevAttrConcurrentKernels hipDeviceAttributeConcurrentKernels
#define cudaDevAttrConcurrentManagedAccess                                     \
  hipDeviceAttributeConcurrentManagedAccess
#define cudaDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define cudaDevAttrCooperativeMultiDeviceLaunch                                \
  hipDeviceAttributeCooperativeMultiDeviceLaunch
#define cudaDevAttrDeviceOverlap hipDeviceAttributeDeviceOverlap
#define cudaDevAttrDirectManagedMemAccessFromHost                              \
  hipDeviceAttributeDirectManagedMemAccessFromHost
#define cudaDevAttrGlobalL1CacheSupported                                      \
  hipDeviceAttributeGlobalL1CacheSupported
#define cudaDevAttrHostNativeAtomicSupported                                   \
  hipDeviceAttributeHostNativeAtomicSupported
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrIsMultiGpuBoard hipDeviceAttributeIsMultiGpuBoard
#define cudaDevAttrKernelExecTimeout hipDeviceAttributeKernelExecTimeout
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrLocalL1CacheSupported hipDeviceAttributeLocalL1CacheSupported
#define cudaDevAttrLuid hipDeviceAttributeLuid
#define cudaDevAttrLuidDeviceNodeMask hipDeviceAttributeLuidDeviceNodeMask
#define cudaDevAttrComputeCapabilityMajor                                      \
  hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrManagedMemory hipDeviceAttributeManagedMemory
#define cudaDevAttrMaxBlocksPerMultiprocessor                                  \
  hipDeviceAttributeMaxBlocksPerMultiProcessor
#define cudaDevAttrMaxBlockDimX hipDeviceAttributeMaxBlockDimX
#define cudaDevAttrMaxBlockDimY hipDeviceAttributeMaxBlockDimY
#define cudaDevAttrMaxBlockDimZ hipDeviceAttributeMaxBlockDimZ
#define cudaDevAttrMaxGridDimX hipDeviceAttributeMaxGridDimX
#define cudaDevAttrMaxGridDimY hipDeviceAttributeMaxGridDimY
#define cudaDevAttrMaxGridDimZ hipDeviceAttributeMaxGridDimZ
#define cudaDevAttrMaxSurface1DWidth hipDeviceAttributeMaxSurface1D
#define cudaDevAttrMaxSurface1DLayeredWidth                                    \
  hipDeviceAttributeMaxSurface1DLayered
#define cudaDevAttrMaxSurface2DWidth hipDeviceAttributeMaxSurface2D
#define cudaDevAttrMaxSurface2DLayeredWidth                                    \
  hipDeviceAttributeMaxSurface2DLayered
#define cudaDevAttrMaxSurface3DWidth hipDeviceAttributeMaxSurface3D
#define cudaDevAttrMaxSurfaceCubemapWidth hipDeviceAttributeMaxSurfaceCubemap
#define cudaDevAttrMaxSurfaceCubemapLayeredWidth                               \
  hipDeviceAttributeMaxSurfaceCubemapLayered
#define cudaDevAttrMaxTexture1DWidth hipDeviceAttributeMaxTexture1DWidth
#define cudaDevAttrMaxTexture1DLayeredWidth                                    \
  hipDeviceAttributeMaxTexture1DLayered
#define cudaDevAttrMaxTexture1DLinearWidth hipDeviceAttributeMaxTexture1DLinear
#define cudaDevAttrMaxTexture1DMipmappedWidth                                  \
  hipDeviceAttributeMaxTexture1DMipmap
#define cudaDevAttrMaxTexture2DWidth hipDeviceAttributeMaxTexture2DWidth
#define cudaDevAttrMaxTexture2DHeight hipDeviceAttributeMaxTexture2DHeight
#define cudaDevAttrMaxTexture2DGatherWidth hipDeviceAttributeMaxTexture2DGather
#define cudaDevAttrMaxTexture2DLayeredWidth                                    \
  hipDeviceAttributeMaxTexture2DLayered
#define cudaDevAttrMaxTexture2DLinearWidth hipDeviceAttributeMaxTexture2DLinear
#define cudaDevAttrMaxTexture2DMipmappedWidth                                  \
  hipDeviceAttributeMaxTexture2DMipmap
#define cudaDevAttrMaxTexture3DWidth hipDeviceAttributeMaxTexture3DWidth
#define cudaDevAttrMaxTexture3DHeight hipDeviceAttributeMaxTexture3DHeight
#define cudaDevAttrMaxTexture3DDepth hipDeviceAttributeMaxTexture3DDepth
#define cudaDevAttrMaxTexture3DWidthAlt hipDeviceAttributeMaxTexture3DAlt
#define cudaDevAttrMaxTextureCubemapWidth hipDeviceAttributeMaxTextureCubemap
#define cudaDevAttrMaxTextureCubemapLayeredWidth                               \
  hipDeviceAttributeMaxTextureCubemapLayered
#define cudaDevAttrMaxThreadsDim hipDeviceAttributeMaxThreadsDim
#define cudaDevAttrMaxThreadsPerBlock hipDeviceAttributeMaxThreadsPerBlock
#define cudaDevAttrMaxThreadsPerMultiProcessor                                 \
  hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaDevAttrMaxPitch hipDeviceAttributeMaxPitch
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrComputeCapabilityMinor                                      \
  hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMultiGpuBoardGroupID hipDeviceAttributeMultiGpuBoardGroupID
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrName hipDeviceAttributeName
#define cudaDevAttrPageableMemoryAccess hipDeviceAttributePageableMemoryAccess
#define cudaDevAttrPageableMemoryAccessUsesHostPageTables                      \
  hipDeviceAttributePageableMemoryAccessUsesHostPageTables
#define cudaDevAttrPciBusId hipDeviceAttributePciBusId
#define cudaDevAttrPciDeviceId hipDeviceAttributePciDeviceId
#define cudaDevAttrPciDomainId hipDeviceAttributePciDomainId
#define cudaDevAttrMaxPersistingL2CacheSize                                    \
  hipDeviceAttributePersistingL2CacheMaxSize
#define cudaDevAttrMaxRegistersPerBlock hipDeviceAttributeMaxRegistersPerBlock
#define cudaDevAttrMaxRegistersPerMultiprocessor                               \
  hipDeviceAttributeMaxRegistersPerMultiprocessor
#define cudaDevAttrReservedSharedMemoryPerBlock                                \
  hipDeviceAttributeReservedSharedMemPerBlock
#define cudaDevAttrMaxSharedMemoryPerBlock                                     \
  hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrSharedMemPerBlockOptin                                      \
  hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrMaxSharedMemoryPerBlockOptin                                \
  hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrSharedMemPerMultiprocessor                                  \
  hipDeviceAttributeSharedMemPerMultiprocessor
#define cudaDevAttrSingleToDoublePrecisionPerfRatio                            \
  hipDeviceAttributeSingleToDoublePrecisionPerfRatio
#define cudaDevAttrStreamPrioritiesSupported                                   \
  hipDeviceAttributeStreamPrioritiesSupported
#define cudaDevAttrSurfaceAlignment hipDeviceAttributeSurfaceAlignment
#define cudaDevAttrTccDriver hipDeviceAttributeTccDriver
#define cudaDevAttrTextureAlignment hipDeviceAttributeTextureAlignment
#define cudaDevAttrTexturePitchAlignment hipDeviceAttributeTexturePitchAlignment
#define cudaDevAttrTotalConstantMemory hipDeviceAttributeTotalConstantMemory
#define cudaDevAttrTotalGlobalMem hipDeviceAttributeTotalGlobalMem
#define cudaDevAttrUnifiedAddressing hipDeviceAttributeUnifiedAddressing
#define cudaDevAttrUuid hipDeviceAttributeUuid
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
#define cudaDevAttrCudaCompatibleEnd hipDeviceAttributeCudaCompatibleEnd
#define cudaDevAttrAmdSpecificBegin hipDeviceAttributeAmdSpecificBegin
#define cudaDevAttrClockInstructionRate hipDeviceAttributeClockInstructionRate
#define cudaDevAttrAmdSpecificBegin hipDeviceAttributeAmdSpecificBegin
#define cudaDevAttrArch hipDeviceAttributeArch
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor                            \
  hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrGcnArch hipDeviceAttributeGcnArch
#define cudaDevAttrGcnArchName hipDeviceAttributeGcnArchName
#define cudaDevAttrHdpMemFlushCntl hipDeviceAttributeHdpMemFlushCntl
#define cudaDevAttrHdpRegFlushCntl hipDeviceAttributeHdpRegFlushCntl
#define cudaDevAttrCooperativeMultiDeviceUnmatchedFunc                         \
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc
#define cudaDevAttrCooperativeMultiDeviceUnmatchedGridDim                      \
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim
#define cudaDevAttrCooperativeMultiDeviceUnmatchedBlockDim                     \
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim
#define cudaDevAttrCooperativeMultiDeviceUnmatchedSharedMem                    \
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem
#define cudaDevAttrIsLargeBar hipDeviceAttributeIsLargeBar
#define cudaDevAttrAsicRevision hipDeviceAttributeAsicRevision
#define cudaDevAttrCanUseStreamWaitValue hipDeviceAttributeCanUseStreamWaitValue
#define cudaDevAttrImageSupport hipDeviceAttributeImageSupport
#define cudaDevAttrPhysicalMultiProcessorCount                                 \
  hipDeviceAttributePhysicalMultiProcessorCount
#define cudaDevAttrAmdSpecificEnd hipDeviceAttributeAmdSpecificEnd
#define cudaDevAttrVendorSpecificBegin hipDeviceAttributeVendorSpecificBegin
#define cudaDevAttrHostRegisterSupported hipDeviceAttributeHostRegisterSupported
#define cudaDevAttrMemoryPoolsSupported hipDeviceAttributeMemoryPoolsSupported
#define cudaDevAttrMemoryPoolSupportedHandleTypes                              \
  hipDeviceAttributeMemoryPoolSupportedHandleTypes
#define cudaMemAdviseSetReadMostly hipMemAdviseSetReadMostly
#define cudaDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold

// contains flags missing from hipDeviceProp_t but present in cuda's cudaDeviceProp
struct cudaDeviceProp : hipDeviceProp_t {
  int  deviceOverlap;
  int  asyncEngineCount;
  size_t  surfaceAlignment;
  int  unifiedAddressing;

  int  maxTexture1DLayered[2];
  int  maxTexture1DMipmap;

  int  maxTexture2DGather[2];
  int  maxTexture2DLayered[3];
  int  maxTexture2DLinear[3];
  int  maxTexture2DMipmap[2];

  int  maxTexture3DAlt[3];

  int  maxTextureCubemap;
  int  maxTextureCubemapLayered[2];

  int  maxSurface1D;
  int  maxSurface2D[2];
  int  maxSurface3D[3];
  int  maxSurface1DLayered[2];
  int  maxSurface2DLayered[3];

  int  maxSurfaceCubemap;
  int  maxSurfaceCubemapLayered[2];
};

// compute mode
#define cudaComputeModeDefault hipComputeModeDefault
#define cudaComputeModeExclusive hipComputeModeExclusive
#define cudaComputeModeProhibited hipComputeModeProhibited
#define cudaComputeModeExclusiveProcess hipComputeModeExclusiveProcess

// CUDA runtime API
using cudaArray = hipArray;
using cudaArray_t = hipArray_t;
using cudaArray_const_t = hipArray_const_t;
using cudaChannelFormatDesc = hipChannelFormatDesc;
using cudaComputeMode = hipComputeMode;
using cudaDeviceAttribute_t = hipDeviceAttribute_t;
using cudaDevice_t = hipDevice_t;
using cudaMemPool_t = hipMemPool_t;
using cudaError = hipError_t;
using cudaError_t = hipError_t;
// HIP has no equivalent; a constant, not a macro, so case labels do not warn.
static constexpr cudaError_t cudaErrorDevicesUnavailable =
    static_cast<cudaError_t>(46);
using cudaEvent_t = hipEvent_t;
using cudaFuncAttribute = hipFuncAttribute;
#define cudaFuncAttributeMaxDynamicSharedMemorySize                            \
  hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout                         \
  hipFuncAttributePreferredSharedMemoryCarveout
using cudaFuncAttributes = hipFuncAttributes;
using cudaFuncCache = hipFuncCache_t;
#define cudaFuncCachePreferNone hipFuncCachePreferNone
#define cudaFuncCachePreferShared hipFuncCachePreferShared
#define cudaFuncCachePreferL1 hipFuncCachePreferL1
#define cudaFuncCachePreferEqual hipFuncCachePreferEqual
using cudaLimit = hipLimit_t;
using cudaMemoryAdvise = hipMemoryAdvise;
using cudaMemcpyKind = hipMemcpyKind;
using cudaMemcpy3DParms = hipMemcpy3DParms;
using cudaMemRangeAttribute = hipMemRangeAttribute;
using cudaMipmappedArray_const_t = hipMipmappedArray_const_t;
using cudaMipmappedArray_t = hipMipmappedArray_t;
using cudaPitchedPtr = hipPitchedPtr;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaResourceDesc = hipResourceDesc;
using cudaResourceViewDesc = hipResourceViewDesc;
using cudaTextureDesc = hipTextureDesc;
using cudaTextureObject_t = hipTextureObject_t;

using cudaSharedMemConfig = hipSharedMemConfig;
#define cudaSharedMemBankSizeEightByte hipSharedMemConfig::hipSharedMemBankSizeEightByte
#define cudaSharedMemBankSizeFourByte hipSharedMemConfig::hipSharedMemBankSizeFourByte
#define cudaSharedMemBankSizeTwoByte hipSharedMemConfig::hipSharedMemBankSizeTwoByte


using cudaStream_t = hipStream_t;
using cudaStreamCallback_t = hipStreamCallback_t;
using cudaSurfaceObject_t = hipSurfaceObject_t;

// CUDA driver API
using CUdevice = hipDevice_t;
using CUdeviceptr = hipDeviceptr_t;
using CUarray_format = hipArray_Format;
using CUcontext = hipCtx_t;
using CUmodule = hipModule_t;
using CUfunction = hipFunction_t;
using CUjit_option = hipJitOption;
using CUstream = hipStream_t;
using CUtexObject = hipTextureObject_t;
#define CUDART_CB
#define CUDA_ARRAY_DESCRIPTOR HIP_ARRAY_DESCRIPTOR
#define CUDA_ARRAY3D_DESCRIPTOR HIP_ARRAY3D_DESCRIPTOR
#define CUDA_RESOURCE_DESC HIP_RESOURCE_DESC
#define CUDA_TEXTURE_DESC HIP_TEXTURE_DESC
#define CUDA_RESOURCE_VIEW_DESC HIP_RESOURCE_VIEW_DESC

#define cudaTextureType1D hipTextureType1D
#define cudaTextureType2D hipTextureType2D
#define cudaTextureType3D hipTextureType3D
#define cudaTextureTypeCubemap hipTextureTypeCubemap
#define cudaTextureType1DLayered hipTextureType1DLayered
#define cudaTextureType2DLayered hipTextureType2DLayered
#define cudaTextureTypeCubemapLayered hipTextureTypeCubemapLayered

// Flags that can be used with hipStreamCreateWithFlags.
/** Default stream creation flags. These are used with hipStreamCreate().*/
#define cudaStreamDefault hipStreamDefault

/** Stream does not implicitly synchronize with null stream.*/
#define cudaStreamNonBlocking hipStreamNonBlocking

// Flags that can be used with hipEventCreateWithFlags.
/** Default flags.*/
#define cudaEventDefault hipEventDefault

/** Waiting will yield CPU. Power-friendly and usage-friendly but may increase
 * latency.*/
#define cudaEventBlockingSync hipEventBlockingSync

/** Disable event's capability to record timing information. May improve
 * performance.*/
#define cudaEventDisableTiming hipEventDisableTiming

/** Event can support IPC. Warnig: It is not supported in HIP.*/
#define cudaEventInterprocess hipEventInterprocess

/** Use a device-scope release when recording this event. This flag is useful to
 * obtain more
 * precise timings of commands between events.  The flag is a no-op on CUDA
 * platforms.*/
#define cudaEventReleaseToDevice hipEventReleaseToDevice

/** Use a system-scope release when recording this event. This flag is useful to
 * make non-coherent host memory visible to the host. The flag is a no-op on
 * CUDA platforms.*/
#define cudaEventReleaseToSystem hipEventReleaseToSystem

// Flags that can be used with hipHostMalloc.
/** Default pinned memory allocation on the host.*/
#define cudaHostAllocDefault hipHostMallocDefault

/** Memory is considered allocated by all contexts.*/
#define cudaHostAllocPortable hipHostMallocPortable

/** Map the allocation into the address space for the current device. The device
 * pointer can be obtained with #hipHostGetDevicePointer.*/
#define cudaHostAllocMapped hipHostMallocMapped

/** Allocates the memory as write-combined. On some system configurations,
 * write-combined allocation may be transferred faster across the PCI Express
 * bus, however, could have low read efficiency by
 * most CPUs. It's a good option for data tranfer from host to device via mapped
 * pinned memory.*/
#define cudaHostAllocWriteCombined hipHostMallocWriteCombined

#define cudaMemoryTypeUnregistered hipMemoryTypeUnregistered
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaMemoryTypeManaged hipMemoryTypeManaged

/** Memory can be accessed by any stream on any device*/
#define cudaMemAttachGlobal hipMemAttachGlobal

/** Memory cannot be accessed by any stream on any device.*/
#define cudaMemAttachHost hipMemAttachHost

/** Memory can only be accessed by a single stream on the associated device.*/
#define cudaMemAttachSingle hipMemAttachSingle

#define cudaDeviceMallocDefault hipDeviceMallocDefault

/** Memory is allocated in fine grained region of device.*/
#define cudaDeviceMallocFinegrained hipDeviceMallocFinegrained

/** Memory represents a HSA signal.*/
#define cudaMallocSignalMemory hipMallocSignalMemory

// Flags that can be used with hipHostRegister.
/** Memory is Mapped and Portable.*/
#define cudaHostRegisterDefault hipHostRegisterDefault

/** Memory is considered registered by all contexts.*/
#define cudaHostRegisterPortable hipHostRegisterPortable

/** Map the allocation into the address space for the current device. The device
 * pointer can be obtained with #hipHostGetDevicePointer.*/
#define cudaHostRegisterMapped hipHostRegisterMapped

/** Not supported.*/
#define cudaHostRegisterIoMemory hipHostRegisterIoMemory

/** Coarse Grained host memory lock.*/
#define cudaExtHostRegisterCoarseGrained hipExtHostRegisterCoarseGrained

/** Automatically select between Spin and Yield.*/
#define cudaDeviceScheduleAuto hipDeviceScheduleAuto

/** Dedicate a CPU core to spin-wait. Provides lowest latency, but burns a CPU
 * core and may consume more power.*/
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin

/** Yield the CPU to the operating system when waiting. May increase latency,
 * but lowers power and is friendlier to other threads in the system.*/
#define cudaDeviceScheduleYield hipDeviceScheduleYield
#define cudaDeviceBlockingSync hipDeviceScheduleBlockingSync
#define cudaDeviceScheduleMask hipDeviceScheduleMask
#define cudaDeviceMapHost hipDeviceMapHost
#define cudaDeviceLmemResizeToMax hipDeviceLmemResizeToMax
/** Default HIP array allocation flag.*/
#define cudaArrayDefault hipArrayDefault
#define cudaArrayLayered hipArrayLayered
#define cudaArraySurfaceLoadStore hipArraySurfaceLoadStore
#define cudaArrayCubemap hipArrayCubemap
#define cudaArrayTextureGather hipArrayTextureGather
#define cudaOccupancyDefault hipOccupancyDefault
#define cudaCooperativeLaunchMultiDeviceNoPreSync                              \
  hipCooperativeLaunchMultiDeviceNoPreSync
#define cudaCooperativeLaunchMultiDeviceNoPostSync                             \
  hipCooperativeLaunchMultiDeviceNoPostSync
#define cudaCpuDeviceId hipCpuDeviceId
#define cudaInvalidDeviceId hipInvalidDeviceId
// Flags that can be used with hipExtLaunch Set of APIs.
/** AnyOrderLaunch of kernels.*/
#define cudaExtAnyOrderLaunch hipExtAnyOrderLaunch
// Flags to be used with hipStreamWaitValue32 and hipStreamWaitValue64.
#define cudaStreamWaitValueGte hipStreamWaitValueGte
#define cudaStreamWaitValueEq hipStreamWaitValueEq
#define cudaStreamWaitValueAnd hipStreamWaitValueAnd
#define cudaStreamWaitValueNor hipStreamWaitValueNor
// Stream per thread
/** Implicit stream per application thread.*/
#define cudaStreamPerThread hipStreamPerThread

// Textures
using cudaTextureReadMode = hipTextureReadMode;
#define cudaReadModeElementType hipReadModeElementType
#define cudaReadModeNormalizedFloat hipReadModeNormalizedFloat

using cudaSurfaceBoundaryMode = hipSurfaceBoundaryMode;
#define cudaBoundaryModeZero hipBoundaryModeZero
#define cudaBoundaryModeTrap hipBoundaryModeTrap
#define cudaBoundaryModeClamp hipBoundaryModeClamp

using cudaTextureAddressMode = hipTextureAddressMode;
#define cudaAddressModeWrap hipAddressModeWrap
#define cudaAddressModeClamp hipAddressModeClamp
#define cudaAddressModeMirror hipAddressModeMirror
#define cudaAddressModeBorder hipAddressModeBorder

using cudaTextureFilterMode = hipTextureFilterMode;
#define cudaFilterModeLinear hipFilterModeLinear
#define cudaFilterModePoint hipFilterModePoint

using cudaChannelFormatKind = hipChannelFormatKind;
#define cudaChannelFormatKindSigned hipChannelFormatKindSigned
#define cudaChannelFormatKindUnsigned hipChannelFormatKindUnsigned
#define cudaChannelFormatKindFloat hipChannelFormatKindFloat
#define cudaChannelFormatKindNone hipChannelFormatKindNone

#define cudaExtent hipExtent

//#################
static inline cudaError_t cudaGetDeviceCount(int *Count) {
  return hipGetDeviceCount(Count);
}

static inline cudaError_t cudaSetDevice(int DeviceId) {
  return hipSetDevice(DeviceId);
}
static inline cudaError_t cudaGetDevice(int *DeviceId) {
  return hipGetDevice(DeviceId);
}
static inline cudaError_t cudaDeviceSynchronize(void) {
  return hipDeviceSynchronize();
}
static inline cudaError_t cudaDeviceReset(void) { return hipDeviceReset(); }
static inline cudaError_t cudaDeviceGet(cudaDevice_t *Device, int Ordinal) {
  return hipDeviceGet(Device, Ordinal);
}
static inline cudaError_t cudaDeviceComputeCapability(int *Major, int *Minor,
                                                      cudaDevice_t Device) {
  return hipDeviceComputeCapability(Major, Minor, Device);
}
static inline cudaError_t
cudaDeviceGetAttribute(int *RetPtr, cudaDeviceAttribute_t Attr, int DeviceId) {
  return hipDeviceGetAttribute(RetPtr, Attr, DeviceId);
}
static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *Prop,
                                                  int DeviceId) {
  // TODO we should somehow fill the extra properties
  // for now memset to 0 at least not return garbage
  std::memset(Prop, 0, sizeof(cudaDeviceProp));
  return hipGetDeviceProperties(Prop, DeviceId);
}
static inline cudaError_t cudaDeviceGetLimit(size_t *PValue, cudaLimit Limit) {
  return hipDeviceGetLimit(PValue, Limit);
}
static inline cudaError_t cudaDeviceGetName(char *Name, int Len,
                                            cudaDevice_t Device) {
  return hipDeviceGetName(Name, Len, Device);
}
static inline cudaError_t cudaDeviceTotalMem(size_t *Bytes,
                                             cudaDevice_t Device) {
  return hipDeviceTotalMem(Bytes, Device);
}
static inline cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache CacheCfg) {
  return hipDeviceSetCacheConfig(CacheCfg);
}
static inline cudaError_t cudaDeviceGetCacheConfig(cudaFuncCache *CacheCfg) {
  return hipDeviceGetCacheConfig(CacheCfg);
}
// Deprecated aliases, still declared by CUDA 12.
DEPRECATED
static inline cudaError_t cudaThreadSynchronize(void) {
  return hipDeviceSynchronize();
}
DEPRECATED
static inline cudaError_t cudaThreadExit(void) { return hipDeviceReset(); }
DEPRECATED
static inline cudaError_t cudaThreadSetLimit(cudaLimit Limit, size_t Value) {
  return hipDeviceSetLimit(Limit, Value);
}
DEPRECATED
static inline cudaError_t cudaThreadGetLimit(size_t *PValue, cudaLimit Limit) {
  return hipDeviceGetLimit(PValue, Limit);
}
DEPRECATED
static inline cudaError_t cudaThreadSetCacheConfig(cudaFuncCache CacheCfg) {
  return hipDeviceSetCacheConfig(CacheCfg);
}
DEPRECATED
static inline cudaError_t cudaThreadGetCacheConfig(cudaFuncCache *CacheCfg) {
  return hipDeviceGetCacheConfig(CacheCfg);
}
static inline cudaError_t
cudaDeviceGetSharedMemConfig(cudaSharedMemConfig *Cfg) {
  return hipDeviceGetSharedMemConfig(Cfg);
}
static inline cudaError_t
cudaDeviceSetSharedMemConfig(cudaSharedMemConfig Cfg) {
  return hipDeviceSetSharedMemConfig(Cfg);
}
static inline cudaError_t cudaFuncSetCacheConfig(const void *Func,
                                                 cudaFuncCache Cfg) {
  return hipFuncSetCacheConfig(Func, Cfg);
}
template <class T>
static inline cudaError_t cudaFuncSetCacheConfig(T *Func, cudaFuncCache Cfg) {
  return hipFuncSetCacheConfig((const void *)Func, Cfg);
}
static inline cudaError_t cudaDeviceGetPCIBusId(char *PciBusId, int Len,
                                                int DeviceId) {
  return hipDeviceGetPCIBusId(PciBusId, Len, DeviceId);
}
static inline cudaError_t cudaDeviceGetByPCIBusId(int *DeviceId,
                                                  const char *PciBusId) {
  return hipDeviceGetByPCIBusId(DeviceId, PciBusId);
}
static inline cudaError_t cudaSetDeviceFlags(unsigned Flags) {
  return hipSetDeviceFlags(Flags);
}
static inline cudaError_t
cudaDeviceCanAccessPeer(int *CanAccessPeer, int DeviceId, int PeerDeviceId) {
  return hipDeviceCanAccessPeer(CanAccessPeer, DeviceId, PeerDeviceId);
}
static inline cudaError_t cudaDeviceEnablePeerAccess(int PeerDeviceId,
                                                     unsigned int Flags) {
  return hipDeviceEnablePeerAccess(PeerDeviceId, Flags);
}
static inline cudaError_t cudaDeviceDisablePeerAccess(int PeerDeviceId) {
  return hipDeviceDisablePeerAccess(PeerDeviceId);
}
static inline cudaError_t cudaChooseDevice(int *DeviceId,
                                           const cudaDeviceProp *Prop) {
  return hipChooseDevice(DeviceId, Prop);
}
static inline cudaError_t cudaGetDeviceFlags(unsigned int *Flags) {
  return hipGetDeviceFlags(Flags);
}

//####################
static inline cudaError_t cudaDriverGetVersion(int *DriverVersion) {
  return hipDriverGetVersion(DriverVersion);
}
static inline cudaError_t cudaRuntimeGetVersion(int *RuntimeVersion) {
  return hipRuntimeGetVersion(RuntimeVersion);
}
static inline cudaError_t cudaGetLastError(void) { return hipGetLastError(); }
static inline cudaError_t cudaPeekAtLastError(void) {
  return hipPeekAtLastError();
}
static inline const char *cudaGetErrorName(cudaError_t HipError) {
  return hipGetErrorName(HipError);
}
static inline const char *cudaGetErrorString(cudaError_t HipError) {
  return hipGetErrorString(HipError);
}

//##############
static inline cudaError_t cudaStreamCreate(cudaStream_t *Stream) {
  return hipStreamCreate(Stream);
}
static inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t *Stream,
                                                    unsigned int Flags) {
  return hipStreamCreateWithFlags(Stream, Flags);
}
static inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t *Stream,
                                                       unsigned int Flags,
                                                       int Priority) {
  return hipStreamCreateWithPriority(Stream, Flags, Priority);
}
static inline cudaError_t
cudaDeviceGetStreamPriorityRange(int *LeastPriority, int *GreatestPriority) {
  return hipDeviceGetStreamPriorityRange(LeastPriority, GreatestPriority);
}
static inline cudaError_t cudaStreamDestroy(cudaStream_t Stream) {
  return hipStreamDestroy(Stream);
}
static inline cudaError_t cudaStreamQuery(cudaStream_t Stream) {
  return hipStreamQuery(Stream);
}
static inline cudaError_t cudaStreamSynchronize(cudaStream_t Stream) {
  return hipStreamSynchronize(Stream);
}
static inline cudaError_t cudaStreamWaitEvent(cudaStream_t Stream,
                                              cudaEvent_t Event,
                                              unsigned int Flags = 0) {
  return hipStreamWaitEvent(Stream, Event, Flags);
}
static inline cudaError_t cudaStreamGetFlags(cudaStream_t Stream,
                                             unsigned int *Flags) {
  return hipStreamGetFlags(Stream, Flags);
}
static inline cudaError_t cudaStreamGetPriority(cudaStream_t Stream,
                                                int *Priority) {
  return hipStreamGetPriority(Stream, Priority);
}
static inline cudaError_t cudaStreamAddCallback(cudaStream_t Stream,
                                                cudaStreamCallback_t Callback,
                                                void *UserData,
                                                unsigned int Flags) {
  return hipStreamAddCallback(Stream, Callback, UserData, Flags);
}

//################

UNAVAILABLE
static inline cudaError_t
cuDevicePrimaryCtxGetState(CUdevice Device, unsigned int *Flags, int *Active);
UNAVAILABLE
static inline cudaError_t cuDevicePrimaryCtxRelease(CUdevice Device);
UNAVAILABLE
static inline cudaError_t cuDevicePrimaryCtxRetain(CUcontext *Context,
                                                   CUdevice Device);
UNAVAILABLE
static inline cudaError_t cuDevicePrimaryCtxReset(CUdevice Device);
UNAVAILABLE
static inline cudaError_t cuDevicePrimaryCtxSetFlags(CUdevice Device,
                                                     unsigned int Flags);

UNAVAILABLE
static inline cudaError_t cuMemGetAddressRange(CUdeviceptr *Base, size_t *Size,
                                               CUdeviceptr Ptr);

//#################
static inline cudaError_t cudaEventCreate(cudaEvent_t *Event) {
  return hipEventCreate(Event);
}
static inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t *Event,
                                                   unsigned Flags) {
  return hipEventCreateWithFlags(Event, Flags);
}
static inline cudaError_t cudaEventRecord(cudaEvent_t Event,
                                          cudaStream_t Stream = 0) {
  return hipEventRecord(Event, Stream);
}

static inline cudaError_t cudaEventDestroy(cudaEvent_t Event) {
  return hipEventDestroy(Event);
}
static inline cudaError_t cudaEventSynchronize(cudaEvent_t Event) {
  return hipEventSynchronize(Event);
}
static inline cudaError_t cudaEventElapsedTime(float *Ms, cudaEvent_t Start,
                                               cudaEvent_t Stop) {
  return hipEventElapsedTime(Ms, Start, Stop);
}
static inline cudaError_t cudaEventQuery(cudaEvent_t Event) {
  return hipEventQuery(Event);
}

//#################
template <typename T>
static inline cudaError_t cudaMalloc(T **ptr, size_t size) {
  return hipMalloc((void **)ptr, size);
}
template <typename T>
static inline cudaError_t cudaMallocManaged(T **DevPtr, size_t Size,
                                            unsigned int Flags = cudaMemAttachGlobal) {
  return hipMallocManaged((void**)DevPtr, Size, Flags);
}
static inline cudaError_t cudaMallocHost(void **ptr, size_t size) {
  return hipHostMalloc(ptr, size, 0);
}
template <typename T>
static inline cudaError_t cudaMallocHost(T **ptr, size_t size,
                                         unsigned int flags = 0) {
  return hipHostMalloc((void **)ptr, size, flags);
}
template <class T>
static inline cudaError_t cudaHostMalloc(T **ptr, size_t size,
                                         unsigned int flags) {
  return hipHostMalloc((void **)ptr, size, flags);
}
template <class T>
static inline cudaError_t cudaHostAlloc(T **Ptr, size_t Size,
                                        unsigned int Flags) {
  return hipHostMalloc((void **)Ptr, Size, Flags);
}
static inline cudaError_t cudaFree(void *Ptr) { return hipFree(Ptr); }
static inline cudaError_t cudaHostFree(void *Ptr) { return hipHostFree(Ptr); }
static inline cudaError_t cudaFreeHost(void *Ptr) { return hipHostFree(Ptr); }
static inline cudaError_t cudaMemPrefetchAsync(const void *Ptr, size_t Count,
                                               int DstDevId,
                                               cudaStream_t Stream __dparm(0)) {
  return hipMemPrefetchAsync(Ptr, Count, DstDevId, Stream);
}
static inline cudaError_t cudaFreeAsync(void *Ptr, cudaStream_t Stream __dparm(0)) {
  #warning "cudaFreeAsync is mapped to hipFree"
  return hipFree(Ptr);
}

static inline cudaError_t cudaMemAdvise(const void *Ptr, size_t Count,
                                        cudaMemoryAdvise Advice, int DstDevId) {
  return hipMemAdvise(Ptr, Count, Advice, DstDevId);
}
static inline cudaError_t cudaHostGetDevicePointer(void **DevPtr, void *HostPtr,
                                                   unsigned int Flags) {
  return hipHostGetDevicePointer(DevPtr, HostPtr, Flags);
}
template <typename T>
static inline cudaError_t cudaHostGetDevicePointer(T **DevPtr, void *HostPtr,
                                                   unsigned int Flags) {
  return hipHostGetDevicePointer((void **)DevPtr, HostPtr, Flags);
}
static inline cudaError_t cudaHostGetFlags(unsigned int *FlagsPtr,
                                           void *HostPtr) {
  return hipHostGetFlags(FlagsPtr, HostPtr);
}
static inline cudaError_t cudaHostRegister(void *HostPtr, size_t SizeBytes,
                                           unsigned int Flags) {
  return hipHostRegister(HostPtr, SizeBytes, Flags);
}
static inline cudaError_t cudaHostUnregister(void *HostPtr) {
  return hipHostUnregister(HostPtr);
}
static inline cudaError_t cudaMallocPitch(void **Ptr, size_t *Pitch,
                                          size_t Width, size_t Height) {
  return hipMallocPitch(Ptr, Pitch, Width, Height);
}
template <typename T>
static inline cudaError_t cudaMallocPitch(T **Ptr, size_t *Pitch, size_t Width,
                                          size_t Height) {
  return hipMallocPitch((void **)Ptr, Pitch, Width, Height);
}
static inline cudaError_t cudaMalloc3DArray(cudaArray_t *Array,
                                            const cudaChannelFormatDesc *Desc,
                                            cudaExtent Extent,
                                            unsigned int Flags = 0) {
  return hipMalloc3DArray(Array, Desc, Extent, Flags);
}

static inline cudaError_t cudaMallocArray(cudaArray_t *Array,
                                          const cudaChannelFormatDesc *Desc,
                                          size_t Width, size_t Height = 0,
                                          unsigned int Flags = 0) {
  return hipMallocArray(Array, Desc, Width, Height, Flags);
}
static inline cudaError_t cudaFreeArray(cudaArray_t Array) {
  return hipFreeArray(Array);
}

static inline cudaError_t cudaMalloc3D(cudaPitchedPtr *PitchedDevPtr,
                                       cudaExtent Extent) {
  return hipMalloc3D(PitchedDevPtr, Extent);
}

static inline cudaError_t cudaMallocAsync(void **Ptr, size_t Size,
                                          cudaStream_t Stream __dparm(0)) {
  #warning "cudaMallocAsync is mapped to hipMalloc"
  return hipMallocAsync(Ptr, Size, Stream);
}
template <typename T>
static inline cudaError_t cudaMallocAsync(T **Ptr, size_t Size,
                                          cudaStream_t Stream) {
  return cudaMallocAsync((void **)Ptr, Size, Stream);
}
// The pool is ignored: chipStar allocates as for the pool-less form.
static inline cudaError_t cudaMallocFromPoolAsync(void **Ptr, size_t Size,
                                                  cudaMemPool_t Pool,
                                                  cudaStream_t Stream) {
  return hipMallocFromPoolAsync(Ptr, Size, Pool, Stream);
}
template <typename T>
static inline cudaError_t cudaMallocFromPoolAsync(T **Ptr, size_t Size,
                                                  cudaMemPool_t Pool,
                                                  cudaStream_t Stream) {
  return hipMallocFromPoolAsync((void **)Ptr, Size, Pool, Stream);
}
static inline cudaError_t cudaMallocAsync(void **Ptr, size_t Size,
                                          cudaMemPool_t Pool,
                                          cudaStream_t Stream) {
  return hipMallocFromPoolAsync(Ptr, Size, Pool, Stream);
}
template <typename T>
static inline cudaError_t cudaMallocAsync(T **Ptr, size_t Size,
                                          cudaMemPool_t Pool,
                                          cudaStream_t Stream) {
  return hipMallocFromPoolAsync((void **)Ptr, Size, Pool, Stream);
}

static inline cudaError_t cudaMemGetInfo(size_t *Free, size_t *Total) {
  return hipMemGetInfo(Free, Total);
}
static inline cudaError_t cudaMemPtrGetInfo(void *Ptr, size_t *Size) {
  return hipMemPtrGetInfo(Ptr, Size);
}
static inline cudaError_t cudaMemcpyAsync(void *Dst, const void *Src,
                                          size_t SizeBytes, cudaMemcpyKind Kind,
                                          cudaStream_t Stream __dparm(0)) {
  return hipMemcpyAsync(Dst, Src, SizeBytes, Kind, Stream);
}
static inline cudaError_t
cudaPointerGetAttributes(cudaPointerAttributes *attributes, const void *ptr) {
  return hipPointerGetAttributes(attributes, ptr);
}

/*
static inline cudaError_t cuArrayCreate(cudaArray_t *Array,
                           const CUDA_ARRAY_DESCRIPTOR *AllocateArray) {
  return hipArrayCreate(Array, AllocateArray);
}
*/

//########################

static inline cudaError_t
cudaMemRangeGetAttribute(void *Data, size_t DataSize,
                         cudaMemRangeAttribute Attribute, const void *DevPtr,
                         size_t Count) {
  return hipMemRangeGetAttribute(Data, DataSize, Attribute, DevPtr, Count);
}
static inline cudaError_t cudaMemcpyPeer(void *Dst, int DstDeviceId,
                                         const void *Src, int SrcDeviceId,
                                         size_t SizeBytes) {
  return hipMemcpyPeer(Dst, DstDeviceId, Src, SrcDeviceId, SizeBytes);
}
static inline cudaError_t cudaMemcpyPeerAsync(void *Dst, int DstDeviceId,
                                              const void *Src, int SrcDevice,
                                              size_t SizeBytes,
                                              cudaStream_t Stream __dparm(0)) {
  return hipMemcpyPeerAsync(Dst, DstDeviceId, Src, SrcDevice, SizeBytes,
                            Stream);
}

static inline cudaError_t cudaMemcpy(void *Dst, const void *Src,
                                     size_t SizeBytes, cudaMemcpyKind Kind) {
  return hipMemcpy(Dst, Src, SizeBytes, Kind);
}


static inline cudaError_t cudaMemcpy2D(void *Dst, size_t DPitch,
                                       const void *Src, size_t SPitch,
                                       size_t Width, size_t Height,
                                       cudaMemcpyKind Kind) {
  return hipMemcpy2D(Dst, DPitch, Src, SPitch, Width, Height, Kind);
}
static inline cudaError_t cudaMemcpy2DAsync(void *Dst, size_t DPitch,
                                            const void *Src, size_t SPitch,
                                            size_t Width, size_t Height,
                                            cudaMemcpyKind Kind,
                                            cudaStream_t Stream __dparm(0)) {
  return hipMemcpy2DAsync(Dst, DPitch, Src, SPitch, Width, Height, Kind,
                          Stream);
}
static inline cudaError_t cudaMemcpy2DToArray(cudaArray *Dst, size_t WOffset,
                                              size_t HOffset, const void *Src,
                                              size_t SPitch, size_t Width,
                                              size_t Height,
                                              cudaMemcpyKind Kind) {
  return hipMemcpy2DToArray(Dst, WOffset, HOffset, Src, SPitch, Width, Height,
                            Kind);
}
static inline cudaError_t
cudaMemcpy2DToArrayAsync(cudaArray *Dst, size_t WOffset, size_t HOffset,
                         const void *Src, size_t SPitch, size_t Width,
                         size_t Height, cudaMemcpyKind Kind,
                         cudaStream_t Stream __dparm(0)) {
  return hipMemcpy2DToArrayAsync(Dst, WOffset, HOffset, Src, SPitch, Width,
                                 Height, Kind, Stream);
}
static inline cudaError_t cudaMemcpy2DFromArray(void *Dst, size_t DPitch,
                                                cudaArray_const_t Src,
                                                size_t WOffset, size_t HOffset,
                                                size_t Width, size_t Height,
                                                cudaMemcpyKind Kind) {
  return hipMemcpy2DFromArray(Dst, DPitch, Src, WOffset, HOffset, Width, Height,
                              Kind);
}
static inline cudaError_t
cudaMemcpy2DFromArrayAsync(void *Dst, size_t DPitch, cudaArray_const_t Src,
                           size_t WOffset, size_t HOffset, size_t Width,
                           size_t Height, cudaMemcpyKind Kind,
                           cudaStream_t Stream __dparm(0)) {
  return hipMemcpy2DFromArrayAsync(Dst, DPitch, Src, WOffset, HOffset, Width,
                                   Height, Kind, Stream);
}

static inline cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms *Params) {
  return hipMemcpy3D(Params);
}
static inline cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms *Params,
                                            cudaStream_t Stream __dparm(0)) {
  return hipMemcpy3DAsync(Params, Stream);
}

// deprecated API
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static inline cudaError_t cudaMemcpyToArray(cudaArray *Dst, size_t WOffset,
                                            size_t HOffset, const void *Src,
                                            size_t Count, cudaMemcpyKind Kind) {
  return hipMemcpyToArray(Dst, WOffset, HOffset, Src, Count, Kind);
}
static inline cudaError_t
cudaMemcpyFromArray(void *Dst, cudaArray_const_t SrcArray, size_t WOffset,
                    size_t HOffset, size_t Count, cudaMemcpyKind Kind) {
  return hipMemcpyFromArray(Dst, SrcArray, WOffset, HOffset, Count, Kind);
}
#pragma GCC diagnostic pop

// Driver API
static inline cudaError_t cuMemcpyDtoDAsync(CUdeviceptr Dst, CUdeviceptr Src,
                                            size_t SizeBytes,
                                            cudaStream_t Stream __dparm(0)) {
  return hipMemcpyDtoDAsync(Dst, Src, SizeBytes, Stream);
}
static inline cudaError_t cuMemcpyDtoD(CUdeviceptr Dst, CUdeviceptr Src,
                          size_t SizeBytes) {
  return hipMemcpyDtoD(Dst, Src, SizeBytes);
}
static inline cudaError_t cuMemcpyHtoDAsync(CUdeviceptr Dst, void *Src,
                                            size_t SizeBytes,
                                            cudaStream_t Stream __dparm(0)) {
  return hipMemcpyHtoDAsync(Dst, Src, SizeBytes, Stream);
}
static inline cudaError_t cuMemcpyHtoD(CUdeviceptr Dst, void *Src, size_t
SizeBytes) { return hipMemcpyHtoD(Dst, Src, SizeBytes);
}
static inline cudaError_t cuMemcpyDtoHAsync(void *Dst, CUdeviceptr Src,
                                            size_t SizeBytes,
                                            cudaStream_t Stream __dparm(0)) {
  return hipMemcpyDtoHAsync(Dst, Src, SizeBytes, Stream);
}
static inline cudaError_t cuMemcpyDtoH(void *Dst, CUdeviceptr Src, size_t
SizeBytes) { return hipMemcpyDtoH(Dst, Src, SizeBytes);
}
static inline cudaError_t cuMemcpyAtoH(void *Dst, cudaArray *SrcArray, size_t
SrcOffset, size_t Count) { return hipMemcpyAtoH(Dst, SrcArray, SrcOffset,
Count);
}
static inline cudaError_t cuMemcpyHtoA(cudaArray *DstArray, size_t DstOffset,
                          const void *SrcHost, size_t Count) {
  return hipMemcpyHtoA(DstArray, DstOffset, SrcHost, Count);
}

//###################

static inline cudaError_t cudaMemset(void *Dst, int Value, size_t SizeBytes) {
  return hipMemset(Dst, Value, SizeBytes);
}

static inline cudaError_t cudaMemset2D(void *Dst, size_t Pitch, int Value,
                                       size_t Width, size_t Height) {
  return hipMemset2D(Dst, Pitch, Value, Width, Height);
}

static inline cudaError_t cudaMemset2DAsync(void *Dst, size_t Pitch, int Value,
                                            size_t Width, size_t Height,
                                            cudaStream_t Stream __dparm(0)) {
  return hipMemset2DAsync(Dst, Pitch, Value, Width, Height, Stream);
}

static inline cudaError_t cudaMemset3D(hipPitchedPtr PitchedDevPtr, int Value,
                                       hipExtent Extent) {
  return hipMemset3D(PitchedDevPtr, Value, Extent);
}
static inline cudaError_t cudaMemset3DAsync(hipPitchedPtr PitchedDevPtr,
                                            int Value, hipExtent Extent,
                                            cudaStream_t Stream  __dparm(0)) {
  return hipMemset3DAsync(PitchedDevPtr, Value, Extent, Stream);
}
static inline cudaError_t cudaMemsetAsync(void *Dst, int Value,
                                          size_t SizeBytes,
                                          cudaStream_t Stream __dparm(0)) {
  return hipMemsetAsync(Dst, Value, SizeBytes, Stream);
}

//###################

/*
static inline cudaError_t cuMemsetD8Async(CUdeviceptr Dest, unsigned char
Value, size_t Count, cudaStream_t Stream) { return hipMemsetD8Async(Dest, Value,
Count, Stream);
}
static inline cudaError_t cuMemsetD8(CUdeviceptr Dest, unsigned char Value,
                        size_t SizeBytes) {
  return hipMemsetD8(Dest, Value, SizeBytes);
}
static inline cudaError_t cuMemsetD16Async(CUdeviceptr Dest, unsigned short
Value, size_t Count, cudaStream_t Stream) { return hipMemsetD16Async(Dest,
Value, Count, Stream);
}
static inline cudaError_t cuMemsetD16(CUdeviceptr Dest, unsigned short Value,
                         size_t Count) {
  return hipMemsetD16(Dest, Value, Count);
}
static inline cudaError_t cuMemsetD32Async(CUdeviceptr Dst, int Value, size_t
Count, cudaStream_t Stream) { return hipMemsetD32Async(Dst, Value, Count,
Stream);
}
static inline cudaError_t cuMemsetD32(CUdeviceptr Dst, int Value, size_t
Count) { return hipMemsetD32(Dst, Value, Count);
}
*/

//##################
template <typename T>
static inline cudaError_t cudaGetSymbolSize(size_t *Size, const T &Symbol) {
  return hipGetSymbolSize(Size, (const void *)(&Symbol));
}
template <typename T>
static inline cudaError_t cudaGetSymbolAddress(void **DevPtr, const T &Symbol) {
  return hipGetSymbolAddress(DevPtr, (const void *)(&Symbol));
}
template <typename T>
static inline cudaError_t
cudaMemcpyToSymbol(const T &Symbol, const void *Src, size_t SizeBytes,
                   size_t Offset = 0,
                   cudaMemcpyKind Kind = cudaMemcpyHostToDevice) {
  return hipMemcpyToSymbol((const void *)(&Symbol), Src, SizeBytes, Offset,
                           Kind);
}
template <typename T>
static inline cudaError_t
cudaMemcpyToSymbolAsync(const T &Symbol, const void *Src, size_t SizeBytes,
                        size_t Offset, cudaMemcpyKind Kind,
                        cudaStream_t Stream __dparm(0)) {
  return hipMemcpyToSymbolAsync((const void *)(&Symbol), Src, SizeBytes, Offset,
                                Kind, Stream);
}
template <typename T>
static inline cudaError_t
cudaMemcpyFromSymbol(void *Dst, const T &Symbol, size_t SizeBytes,
                     size_t Offset = 0,
                     cudaMemcpyKind Kind = cudaMemcpyDeviceToHost) {
  return hipMemcpyFromSymbol(Dst, (const void *)(&Symbol), SizeBytes, Offset,
                             Kind);
}
template <typename T>
static inline cudaError_t
cudaMemcpyFromSymbolAsync(void *Dst, const T &Symbol, size_t SizeBytes,
                          size_t Offset, cudaMemcpyKind Kind,
                          cudaStream_t Stream __dparm(0)) {
  return hipMemcpyFromSymbolAsync(Dst, (const void *)(&Symbol), SizeBytes,
                                  Offset, Kind, Stream);
}

//##################
template <typename T>
static inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *Attr,
                                                T *HostFunction) {
  return hipFuncGetAttributes(Attr, (void *)HostFunction);
}

template <typename T>
static inline cudaError_t cudaFuncSetAttribute(T *Func, cudaFuncAttribute Attr,
                                               int Value) {
  return hipFuncSetAttribute((const void *)Func, Attr, Value);
}

static inline cudaError_t cudaFuncSetAttribute(const void *Func,
                                               cudaFuncAttribute Attr,
                                               int Value) {
  return hipFuncSetAttribute(Func, Attr, Value);
}

// new launch API
template <typename T>
static inline cudaError_t
cudaLaunchKernel(T HostFunction, dim3 GridDim, dim3 BlockDim, void **Args,
                 size_t SharedMem, cudaStream_t Stream) {
  return hipLaunchKernel((const void *)HostFunction, GridDim, BlockDim, Args,
                         SharedMem, Stream);
}

// old launch API
template <typename T>
static inline cudaError_t cudaLaunchByPtr(T *HostFunction) {
  return hipLaunchByPtr((const void *)HostFunction);
}

static inline cudaError_t cudaConfigureCall(dim3 GridDim, dim3 BlockDim,
                                            size_t SharedMem,
                                            cudaStream_t Stream) {
  return hipConfigureCall(GridDim, BlockDim, SharedMem, Stream);
}
static inline cudaError_t cudaSetupArgument(const void *Arg, size_t Size,
                                            size_t Offset) {
  return hipSetupArgument(Arg, Size, Offset);
}

//#################

// driver API
static inline cudaError_t cuModuleGetGlobal(CUdeviceptr *Dptr,
                                              size_t *Bytes, CUmodule Hmod,
                                              const char *Name) {
  return hipModuleGetGlobal(Dptr, Bytes, Hmod, Name);
}
static inline cudaError_t cuModuleLoadData(CUmodule *Module,
                                           const void *Image) {
  return hipModuleLoadData(Module, Image);
}
static inline cudaError_t cuModuleLoadDataEx(CUmodule *Module,
                                             const void *Image,
                                             unsigned int NumOptions,
                                             CUjit_option *Options,
                                             void **OptionValues) {
  return hipModuleLoadDataEx(Module, Image, NumOptions, Options, OptionValues);
}
static inline cudaError_t cuModuleLoad(CUmodule *Module,
                                       const char *FuncName) {
  return hipModuleLoad(Module, FuncName);
}
static inline cudaError_t cuModuleUnload(CUmodule Module) {
  return hipModuleUnload(Module);
}
static inline cudaError_t cuModuleGetFunction(CUfunction *Function,
                                              CUmodule Module,
                                              const char *Name) {
  return hipModuleGetFunction(Function, Module, Name);
}

// TODO there exists "hipLaunchCooperativeKernel" but it takes different arguments
static inline cudaError_t
cuLaunchCooperativeKernel(CUfunction Kernel, unsigned int GridDimX,
                          unsigned int GridDimY, unsigned int GridDimZ,
                          unsigned int BlockDimX, unsigned int BlockDimY,
                          unsigned int BlockDimZ, unsigned int SharedMemBytes,
                          CUstream Stream, void **KernelParams) {
  return hipModuleLaunchKernel(Kernel, GridDimX, GridDimY, GridDimZ, BlockDimX,
                               BlockDimY, BlockDimZ, SharedMemBytes, Stream,
                               KernelParams, 0);
}

//#################
template <typename T>
static inline cudaError_t
cudaModuleOccupancyMaxPotentialBlockSize(int *GridSize, int *BlockSize, T Func,
                                         size_t DynSharedMemPerBlk,
                                         int BlockSizeLimit) {
  return hipModuleOccupancyMaxPotentialBlockSize(
      GridSize, BlockSize, reinterpret_cast<hipFunction_t>(Func),
      DynSharedMemPerBlk, BlockSizeLimit);
}

template <typename T>
static inline cudaError_t cudaModuleOccupancyMaxPotentialBlockSizeWithFlags(
    int *GridSize, int *BlockSize, T Func, size_t DynSharedMemPerBlk,
    int BlockSizeLimit, unsigned int Flags) {
  return hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
      GridSize, BlockSize, reinterpret_cast<hipFunction_t>(Func),
      DynSharedMemPerBlk, BlockSizeLimit, Flags);
}

template <typename T>
static inline cudaError_t cudaModuleOccupancyMaxActiveBlocksPerMultiprocessor(
    int *NumBlocks, T Func, int BlockSize, size_t DynSharedMemPerBlk) {
  return hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
      NumBlocks, reinterpret_cast<hipFunction_t>(Func), BlockSize,
      DynSharedMemPerBlk);
}

template <typename T>
static inline cudaError_t
cudaModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *NumBlocks, T Func, int BlockSize, size_t DynSharedMemPerBlk,
    unsigned int Flags) {
  return hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      NumBlocks, reinterpret_cast<hipFunction_t>(Func), BlockSize,
      DynSharedMemPerBlk, Flags);
}

template <typename T>
static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *NumBlocks, T Func, int BlockSize, size_t DynSharedMemPerBlk) {
  return hipOccupancyMaxActiveBlocksPerMultiprocessor(
      NumBlocks, reinterpret_cast<const void *>(Func), BlockSize,
      DynSharedMemPerBlk);
}

template <typename T>
static inline cudaError_t
cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *NumBlocks, T Func, int BlockSize, size_t DynSharedMemPerBlk,
    unsigned int Flags) {
  return hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      NumBlocks, reinterpret_cast<const void *>(Func), BlockSize,
      DynSharedMemPerBlk, Flags);
}

template <typename T>
static inline cudaError_t
cudaOccupancyMaxPotentialBlockSize(int *GridSize, int *BlockSize, T Func,
                                   size_t DynSharedMemPerBlk,
                                   int BlockSizeLimit) {
  return hipOccupancyMaxPotentialBlockSize(GridSize, BlockSize,
                                           reinterpret_cast<const void *>(Func),
                                           DynSharedMemPerBlk, BlockSizeLimit);
}

//###################

/* Texture driver API, deprecated by CUDA, unsupported by chipStar */

UNAVAILABLE
static inline cudaError_t cuTexRefSetAddressMode(textureReference *texRef,
                                                 int dim,
                                                 cudaTextureAddressMode am);
UNAVAILABLE
static inline cudaError_t cuTexRefSetArray(textureReference *tex,
                                           cudaArray_const_t array,
                                           unsigned int flags);
UNAVAILABLE
static inline cudaError_t cuTexRefSetFilterMode(textureReference *texRef,
                                                cudaTextureFilterMode fm);
UNAVAILABLE
static inline cudaError_t cuTexRefSetFlags(textureReference *texRef,
                                           unsigned int Flags);
UNAVAILABLE
static inline cudaError_t cuTexRefSetFormat(textureReference *texRef,
                                            hipArray_Format fmt,
                                            int NumPackedComponents);
UNAVAILABLE
static inline cudaError_t
cuTexObjectCreate(CUtexObject *pTexObject,
                  const CUDA_RESOURCE_DESC *pResDesc,
                  const CUDA_TEXTURE_DESC *pTexDesc,
                  const CUDA_RESOURCE_VIEW_DESC *pResViewDesc);
UNAVAILABLE
static inline cudaError_t cuTexObjectDestroy(CUtexObject texObject);
UNAVAILABLE
static inline cudaError_t
cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                           CUtexObject texObject);
UNAVAILABLE
static inline cudaError_t
cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC *pResViewDesc,
                               CUtexObject texObject);
UNAVAILABLE
static inline cudaError_t
cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc,
                          CUtexObject texObject);

/* this seems supported by HIP, but is not supported by chipStar */
UNAVAILABLE
static inline cudaError_t cuTexRefGetAddress(CUdeviceptr *dev_ptr,
                                             const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t cuTexRefGetAddressMode(cudaTextureAddressMode *pam,
                                                 const textureReference *texRef,
                                                 int dim);
UNAVAILABLE
static inline cudaError_t cuTexRefGetFilterMode(cudaTextureFilterMode *pfm,
                                                const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t cuTexRefGetFlags(unsigned int *pFlags,
                                           const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t cuTexRefGetFormat(hipArray_Format *pFormat,
                                            int *pNumChannels,
                                            const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t
cuTexRefGetMaxAnisotropy(int *pmaxAnsio, const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t
cuTexRefGetMipmapFilterMode(cudaTextureFilterMode *pfm,
                            const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t
cuTexRefGetMipmapLevelBias(float *pbias, const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t
cuTexRefGetMipmapLevelClamp(float *pminMipmapLevelClamp,
                            float *pmaxMipmapLevelClamp,
                            const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t
cuTexRefGetMipMappedArray(cudaMipmappedArray_t *pArray,
                          const textureReference *texRef);
UNAVAILABLE
static inline cudaError_t cuTexRefSetAddress(size_t *ByteOffset,
                                             textureReference *texRef,
                                             CUdeviceptr dptr, size_t bytes);
UNAVAILABLE
static inline cudaError_t
cuTexRefSetAddress2D(textureReference *texRef,
                     const CUDA_ARRAY_DESCRIPTOR *desc, CUdeviceptr dptr,
                     size_t Pitch);
UNAVAILABLE
static inline cudaError_t cuTexRefSetMaxAnisotropy(textureReference *texRef,
                                                   unsigned int maxAniso);


//###########################

static inline cudaError_t cudaCreateTextureObject(
    cudaTextureObject_t *TexObject, const cudaResourceDesc *ResDesc,
    const cudaTextureDesc *TexDesc, const cudaResourceViewDesc *ResViewDesc) {
  return hipCreateTextureObject(TexObject, ResDesc, TexDesc, ResViewDesc);
}

static inline cudaError_t
cudaDestroyTextureObject(cudaTextureObject_t TextureObject) {
  return hipDestroyTextureObject(TextureObject);
}

static inline cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc *desc,
                                             cudaArray_const_t array) {
  return hipGetChannelDesc(desc, array);
}

static inline cudaChannelFormatDesc
cudaCreateChannelDesc(int x, int y, int z, int w, cudaChannelFormatKind f) {
  return hipCreateChannelDesc(x, y, z, w, f);
}

static inline cudaError_t
cudaGetTextureObjectResourceDesc(cudaResourceDesc *ResDesc,
                                 cudaTextureObject_t TextureObject) {
  return hipGetTextureObjectResourceDesc(ResDesc, TextureObject);
}

static inline cudaError_t
cudaGetTextureObjectResourceViewDesc(struct hipResourceViewDesc *pResViewDesc,
                                     cudaTextureObject_t textureObject) {
  return hipGetTextureObjectResourceViewDesc(pResViewDesc, textureObject);
}

static inline cudaError_t
cudaGetTextureObjectTextureDesc(cudaTextureDesc *pTexDesc,
                                cudaTextureObject_t textureObject) {
  return hipGetTextureObjectTextureDesc(pTexDesc, textureObject);
}

static inline cudaError_t
cudaGetTextureReference(const textureReference **texref, const void *symbol) {
  return hipGetTextureReference(texref, symbol);
}

//################ TextureD Texture Management [Deprecated]

DEPRECATED
static inline cudaError_t
cudaBindTexture(size_t *offset, const textureReference *tex, const void *devPtr,
                const cudaChannelFormatDesc *desc, size_t size) {
  return hipBindTexture(offset, tex, devPtr, desc, size);
}

template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTexture(size_t *offset, const struct texture<T, dim, readMode> &tex,
                const void *devPtr, size_t size = UINT_MAX) {
  return cudaBindTexture(offset, &tex, devPtr, &tex.channelDesc, size);
}

template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTexture(size_t *offset, const struct texture<T, dim, readMode> &tex,
                const void *devPtr, const cudaChannelFormatDesc &desc,
                size_t size = UINT_MAX) {
  return cudaBindTexture(offset, &tex, devPtr, &desc, size);
}

DEPRECATED
static inline cudaError_t
cudaBindTexture2D(size_t *offset, const textureReference *tex,
                  const void *devPtr, const cudaChannelFormatDesc *desc,
                  size_t width, size_t height, size_t pitch) {
  return hipBindTexture2D(offset, tex, devPtr, desc, width, height, pitch);
}

template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTexture2D(size_t *offset, const struct texture<T, dim, readMode> &tex,
                  const void *devPtr, size_t width, size_t height,
                  size_t pitch) {
  return cudaBindTexture2D(offset, &tex, devPtr, &tex.channelDesc, width,
                           height, pitch);
}
template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTexture2D(size_t *offset, const struct texture<T, dim, readMode> &tex,
                  const void *devPtr, const cudaChannelFormatDesc &desc,
                  size_t width, size_t height, size_t pitch) {
  return cudaBindTexture2D(offset, &tex, devPtr, &desc, width, height, pitch);
}

DEPRECATED
static inline cudaError_t
cudaBindTextureToArray(const textureReference *tex, cudaArray_const_t array,
                       const cudaChannelFormatDesc *desc) {
  return hipBindTextureToArray(tex, array, desc);
}

template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTextureToArray(const struct texture<T, dim, readMode> &tex,
                       cudaArray_const_t array) {
  cudaChannelFormatDesc desc;
  cudaError_t err = cudaGetChannelDesc(&desc, array);
  return (err == cudaSuccess) ? cudaBindTextureToArray(&tex, array, &desc)
                              : err;
}
template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTextureToArray(const struct texture<T, dim, readMode> &tex,
                       cudaArray_const_t array,
                       const cudaChannelFormatDesc &desc) {
  return cudaBindTextureToArray(&tex, array, &desc);
}

static inline cudaError_t
cudaGetMipmappedArrayLevel(cudaArray_t *levelArray,
                           cudaMipmappedArray_const_t mipmappedArray,
                           unsigned int level) {
  return hipGetMipmappedArrayLevel(levelArray, mipmappedArray, level);
}

DEPRECATED
static inline cudaError_t
cudaBindTextureToMipmappedArray(const textureReference *tex,
                                cudaMipmappedArray_const_t mipmappedArray,
                                const cudaChannelFormatDesc *desc) {
  return hipBindTextureToMipmappedArray(tex, mipmappedArray, desc);
}
template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTextureToMipmappedArray(const struct texture<T, dim, readMode> &tex,
                                cudaMipmappedArray_const_t mipmappedArray) {
  cudaChannelFormatDesc desc;
  cudaArray_t levelArray;
  cudaError_t err = cudaGetMipmappedArrayLevel(&levelArray, mipmappedArray, 0);
  if (err != cudaSuccess) {
    return err;
  }
  err = cudaGetChannelDesc(&desc, levelArray);
  return (err == cudaSuccess)
             ? cudaBindTextureToMipmappedArray(&tex, mipmappedArray, &desc)
             : err;
}
template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaBindTextureToMipmappedArray(const struct texture<T, dim, readMode> &tex,
                                cudaMipmappedArray_const_t mipmappedArray,
                                const cudaChannelFormatDesc &desc) {
  return cudaBindTextureToMipmappedArray(&tex, mipmappedArray, &desc);
}

DEPRECATED
static inline cudaError_t
cudaGetTextureAlignmentOffset(size_t *offset, const textureReference *texref) {
  return hipGetTextureAlignmentOffset(offset, texref);
}
DEPRECATED
static inline cudaError_t cudaUnbindTexture(const textureReference *tex) {
  return hipUnbindTexture(tex);
}
template <class T, int dim, cudaTextureReadMode readMode>
DEPRECATED static inline cudaError_t
cudaUnbindTexture(const struct texture<T, dim, readMode> &tex) {
  return cudaUnbindTexture(&tex);
}

//#########################

template <class T> inline cudaChannelFormatDesc cudaCreateChannelDesc(void) {
  return hipCreateChannelDesc(0, 0, 0, 0, cudaChannelFormatKindNone);
}

// char, signed char, unsigned char, short, unsigned short, int, unsigned int,
// long, unsigned long, and float
#define DEF_CREATE_CH_DESC_SCL(ITYPE, SUFFIX)                                  \
  template <>                                                                  \
  inline cudaChannelFormatDesc cudaCreateChannelDesc<ITYPE>(void) {            \
    return hipCreateChannelDesc(sizeof(ITYPE), 0, 0, 0,                        \
                                cudaChannelFormatKind##SUFFIX);                \
  }

#define DEF_CREATE_CH_DESC_VEC(ITYPE, SUFFIX)                                  \
  template <>                                                                  \
  inline cudaChannelFormatDesc cudaCreateChannelDesc<ITYPE##1>(void) {         \
    return hipCreateChannelDesc(sizeof(ITYPE##1), 0, 0, 0,                     \
                                cudaChannelFormatKind##SUFFIX);                \
  }                                                                            \
  template <>                                                                  \
  inline cudaChannelFormatDesc cudaCreateChannelDesc<ITYPE##2>(void) {         \
    return hipCreateChannelDesc(sizeof(ITYPE##1), sizeof(ITYPE##1), 0, 0,      \
                                cudaChannelFormatKind##SUFFIX);                \
  }                                                                            \
  template <>                                                                  \
  inline cudaChannelFormatDesc cudaCreateChannelDesc<ITYPE##3>(void) {         \
    return hipCreateChannelDesc(sizeof(ITYPE##1), sizeof(ITYPE##1),            \
                                sizeof(ITYPE##1), 0,                           \
                                cudaChannelFormatKind##SUFFIX);                \
  }                                                                            \
  template <>                                                                  \
  inline cudaChannelFormatDesc cudaCreateChannelDesc<ITYPE##4>(void) {         \
    return hipCreateChannelDesc(sizeof(ITYPE##1), sizeof(ITYPE##1),            \
                                sizeof(ITYPE##1), sizeof(ITYPE##1),            \
                                cudaChannelFormatKind##SUFFIX);                \
  }

DEF_CREATE_CH_DESC_SCL(char, Signed)
DEF_CREATE_CH_DESC_SCL(signed char, Signed)
DEF_CREATE_CH_DESC_SCL(unsigned char, Unsigned)

DEF_CREATE_CH_DESC_SCL(signed short, Signed)
DEF_CREATE_CH_DESC_SCL(unsigned short, Unsigned)

DEF_CREATE_CH_DESC_SCL(signed int, Signed)
DEF_CREATE_CH_DESC_SCL(unsigned int, Unsigned)

DEF_CREATE_CH_DESC_SCL(signed long, Signed)
DEF_CREATE_CH_DESC_SCL(unsigned long, Unsigned)

DEF_CREATE_CH_DESC_SCL(float, Float)

DEF_CREATE_CH_DESC_VEC(char, Signed)
DEF_CREATE_CH_DESC_VEC(uchar, Unsigned)

DEF_CREATE_CH_DESC_VEC(short, Signed)
DEF_CREATE_CH_DESC_VEC(ushort, Unsigned)

DEF_CREATE_CH_DESC_VEC(int, Signed)
DEF_CREATE_CH_DESC_VEC(uint, Unsigned)

DEF_CREATE_CH_DESC_VEC(long, Signed)
DEF_CREATE_CH_DESC_VEC(ulong, Unsigned)

DEF_CREATE_CH_DESC_VEC(float, Float)

//#########################
// HIP runtime_api.h: "The following are not supported."

UNAVAILABLE
cudaError_t cuTexRefSetBorderColor(textureReference *texRef,
                                   float *pBorderColor);
UNAVAILABLE
cudaError_t cuTexRefSetMipmapFilterMode(textureReference *texRef,
                                        cudaTextureFilterMode fm);
UNAVAILABLE
cudaError_t cuTexRefSetMipmapLevelBias(textureReference *texRef, float bias);
UNAVAILABLE
cudaError_t cuTexRefSetMipmapLevelClamp(textureReference *texRef,
                                        float minMipMapLevelClamp,
                                        float maxMipMapLevelClamp);
UNAVAILABLE
cudaError_t cuTexRefSetMipmappedArray(textureReference *texRef,
                                      struct cudaMipmappedArray *mipmappedArray,
                                      unsigned int Flags);
UNAVAILABLE
cudaError_t cuMipmappedArrayCreate(cudaMipmappedArray_t *pHandle,
                                   CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc,
                                   unsigned int numMipmapLevels);
UNAVAILABLE
cudaError_t cuMipmappedArrayDestroy(cudaMipmappedArray_t hMipmappedArray);
UNAVAILABLE
cudaError_t cuMipmappedArrayGetLevel(cudaArray_t *pLevelArray,
                                     cudaMipmappedArray_t hMipMappedArray,
                                     unsigned int level);

//###################

static inline cudaError_t
cudaCreateSurfaceObject(cudaSurfaceObject_t *pSurfObject,
                        const cudaResourceDesc *pResDesc) {
  return hipCreateSurfaceObject(pSurfObject, pResDesc);
}

static inline cudaError_t
cudaDestroySurfaceObject(cudaSurfaceObject_t surfaceObject) {
  return hipDestroySurfaceObject(surfaceObject);
}

/* surface reference API (cudaBindSurfaceToArray) and surface reference type
 * (template) are not supported by HIP. */

//###################

static inline struct cudaExtent make_cudaExtent(size_t w, size_t h, size_t d) {
  return make_hipExtent(w, h, d);
}
#endif
