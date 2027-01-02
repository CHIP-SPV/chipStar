/*
 * Copyright (c) 2021-22 chipStar developers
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

#pragma once

// in CUDA, this header has the driver API definitions.
// we include both driver & runtime in the same header

#include <cuda_runtime.h>

// CUDA keeps CUresult and cudaError_t as two enums; here they are one type.
using CUresult = hipError_t;
using CUevent = hipEvent_t;
using CUgraph = hipGraph_t;
using CUgraphNode = hipGraphNode_t;
using CUgraphExec = hipGraphExec_t;
using CUdevice_attribute = hipDeviceAttribute_t;
using CUstreamCaptureMode = hipStreamCaptureMode;

// Error codes, with CUDA's values; constants so case labels do not warn.
static constexpr CUresult
    CUDA_SUCCESS = CUresult(0),
    CUDA_ERROR_INVALID_VALUE = CUresult(1),
    CUDA_ERROR_OUT_OF_MEMORY = CUresult(2),
    CUDA_ERROR_NOT_INITIALIZED = CUresult(3),
    CUDA_ERROR_DEINITIALIZED = CUresult(4),
    CUDA_ERROR_PROFILER_DISABLED = CUresult(5),
    CUDA_ERROR_PROFILER_NOT_INITIALIZED = CUresult(6),
    CUDA_ERROR_PROFILER_ALREADY_STARTED = CUresult(7),
    CUDA_ERROR_PROFILER_ALREADY_STOPPED = CUresult(8),
    CUDA_ERROR_STUB_LIBRARY = CUresult(34),
    CUDA_ERROR_DEVICE_UNAVAILABLE = CUresult(46),
    CUDA_ERROR_NO_DEVICE = CUresult(100),
    CUDA_ERROR_INVALID_DEVICE = CUresult(101),
    CUDA_ERROR_DEVICE_NOT_LICENSED = CUresult(102),
    CUDA_ERROR_INVALID_IMAGE = CUresult(200),
    CUDA_ERROR_INVALID_CONTEXT = CUresult(201),
    CUDA_ERROR_CONTEXT_ALREADY_CURRENT = CUresult(202),
    CUDA_ERROR_MAP_FAILED = CUresult(205),
    CUDA_ERROR_UNMAP_FAILED = CUresult(206),
    CUDA_ERROR_ARRAY_IS_MAPPED = CUresult(207),
    CUDA_ERROR_ALREADY_MAPPED = CUresult(208),
    CUDA_ERROR_NO_BINARY_FOR_GPU = CUresult(209),
    CUDA_ERROR_ALREADY_ACQUIRED = CUresult(210),
    CUDA_ERROR_NOT_MAPPED = CUresult(211),
    CUDA_ERROR_NOT_MAPPED_AS_ARRAY = CUresult(212),
    CUDA_ERROR_NOT_MAPPED_AS_POINTER = CUresult(213),
    CUDA_ERROR_ECC_UNCORRECTABLE = CUresult(214),
    CUDA_ERROR_UNSUPPORTED_LIMIT = CUresult(215),
    CUDA_ERROR_CONTEXT_ALREADY_IN_USE = CUresult(216),
    CUDA_ERROR_PEER_ACCESS_UNSUPPORTED = CUresult(217),
    CUDA_ERROR_INVALID_PTX = CUresult(218),
    CUDA_ERROR_INVALID_GRAPHICS_CONTEXT = CUresult(219),
    CUDA_ERROR_NVLINK_UNCORRECTABLE = CUresult(220),
    CUDA_ERROR_JIT_COMPILER_NOT_FOUND = CUresult(221),
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION = CUresult(222),
    CUDA_ERROR_JIT_COMPILATION_DISABLED = CUresult(223),
    CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY = CUresult(224),
    CUDA_ERROR_INVALID_SOURCE = CUresult(300),
    CUDA_ERROR_FILE_NOT_FOUND = CUresult(301),
    CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND = CUresult(302),
    CUDA_ERROR_SHARED_OBJECT_INIT_FAILED = CUresult(303),
    CUDA_ERROR_OPERATING_SYSTEM = CUresult(304),
    CUDA_ERROR_INVALID_HANDLE = CUresult(400),
    CUDA_ERROR_ILLEGAL_STATE = CUresult(401),
    CUDA_ERROR_NOT_FOUND = CUresult(500), CUDA_ERROR_NOT_READY = CUresult(600),
    CUDA_ERROR_ILLEGAL_ADDRESS = CUresult(700),
    CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = CUresult(701),
    CUDA_ERROR_LAUNCH_TIMEOUT = CUresult(702),
    CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING = CUresult(703),
    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = CUresult(704),
    CUDA_ERROR_PEER_ACCESS_NOT_ENABLED = CUresult(705),
    CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE = CUresult(708),
    CUDA_ERROR_CONTEXT_IS_DESTROYED = CUresult(709),
    CUDA_ERROR_ASSERT = CUresult(710),
    CUDA_ERROR_TOO_MANY_PEERS = CUresult(711),
    CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = CUresult(712),
    CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED = CUresult(713),
    CUDA_ERROR_HARDWARE_STACK_ERROR = CUresult(714),
    CUDA_ERROR_ILLEGAL_INSTRUCTION = CUresult(715),
    CUDA_ERROR_MISALIGNED_ADDRESS = CUresult(716),
    CUDA_ERROR_INVALID_ADDRESS_SPACE = CUresult(717),
    CUDA_ERROR_INVALID_PC = CUresult(718),
    CUDA_ERROR_LAUNCH_FAILED = CUresult(719),
    CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE = CUresult(720),
    CUDA_ERROR_NOT_PERMITTED = CUresult(800),
    CUDA_ERROR_NOT_SUPPORTED = CUresult(801),
    CUDA_ERROR_SYSTEM_NOT_READY = CUresult(802),
    CUDA_ERROR_SYSTEM_DRIVER_MISMATCH = CUresult(803),
    CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE = CUresult(804),
    CUDA_ERROR_MPS_CONNECTION_FAILED = CUresult(805),
    CUDA_ERROR_MPS_RPC_FAILURE = CUresult(806),
    CUDA_ERROR_MPS_SERVER_NOT_READY = CUresult(807),
    CUDA_ERROR_MPS_MAX_CLIENTS_REACHED = CUresult(808),
    CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED = CUresult(809),
    CUDA_ERROR_MPS_CLIENT_TERMINATED = CUresult(810),
    CUDA_ERROR_CDP_NOT_SUPPORTED = CUresult(811),
    CUDA_ERROR_CDP_VERSION_MISMATCH = CUresult(812),
    CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = CUresult(900),
    CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = CUresult(901),
    CUDA_ERROR_STREAM_CAPTURE_MERGE = CUresult(902),
    CUDA_ERROR_STREAM_CAPTURE_UNMATCHED = CUresult(903),
    CUDA_ERROR_STREAM_CAPTURE_UNJOINED = CUresult(904),
    CUDA_ERROR_STREAM_CAPTURE_ISOLATION = CUresult(905),
    CUDA_ERROR_STREAM_CAPTURE_IMPLICIT = CUresult(906),
    CUDA_ERROR_CAPTURED_EVENT = CUresult(907),
    CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD = CUresult(908),
    CUDA_ERROR_TIMEOUT = CUresult(909),
    CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE = CUresult(910),
    CUDA_ERROR_EXTERNAL_DEVICE = CUresult(911),
    CUDA_ERROR_INVALID_CLUSTER_SIZE = CUresult(912),
    CUDA_ERROR_UNKNOWN = CUresult(999);

static constexpr CUdevice_attribute
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK =
        hipDeviceAttributeMaxThreadsPerBlock,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = hipDeviceAttributeMaxBlockDimX,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = hipDeviceAttributeMaxBlockDimY,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z = hipDeviceAttributeMaxBlockDimZ,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = hipDeviceAttributeMaxGridDimX,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = hipDeviceAttributeMaxGridDimY,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = hipDeviceAttributeMaxGridDimZ,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK =
        hipDeviceAttributeMaxSharedMemoryPerBlock,
    CU_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_BLOCK =
        hipDeviceAttributeMaxSharedMemoryPerBlock,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY =
        hipDeviceAttributeTotalConstantMemory,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE = hipDeviceAttributeWarpSize,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH = hipDeviceAttributeMaxPitch,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK =
        hipDeviceAttributeMaxRegistersPerBlock,
    CU_DEVICE_ATTRIBUTE_REGISTERS_PER_BLOCK =
        hipDeviceAttributeMaxRegistersPerBlock,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE = hipDeviceAttributeClockRate,
    CU_DEVICE_ATTRIBUTE_GPU_OVERLAP = hipDeviceAttributeDeviceOverlap,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT =
        hipDeviceAttributeMultiprocessorCount,
    CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT =
        hipDeviceAttributeKernelExecTimeout,
    CU_DEVICE_ATTRIBUTE_INTEGRATED = hipDeviceAttributeIntegrated,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY =
        hipDeviceAttributeCanMapHostMemory,
    CU_DEVICE_ATTRIBUTE_COMPUTE_MODE = hipDeviceAttributeComputeMode,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS =
        hipDeviceAttributeConcurrentKernels,
    CU_DEVICE_ATTRIBUTE_ECC_ENABLED = hipDeviceAttributeEccEnabled,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = hipDeviceAttributePciBusId,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = hipDeviceAttributePciDeviceId,
    CU_DEVICE_ATTRIBUTE_TCC_DRIVER = hipDeviceAttributeTccDriver,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = hipDeviceAttributeMemoryClockRate,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH =
        hipDeviceAttributeMemoryBusWidth,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = hipDeviceAttributeL2CacheSize,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR =
        hipDeviceAttributeMaxThreadsPerMultiProcessor,
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = hipDeviceAttributeAsyncEngineCount,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING =
        hipDeviceAttributeUnifiedAddressing,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = hipDeviceAttributePciDomainId,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR =
        hipDeviceAttributeComputeCapabilityMajor,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR =
        hipDeviceAttributeComputeCapabilityMinor,
    CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED =
        hipDeviceAttributeStreamPrioritiesSupported,
    CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED =
        hipDeviceAttributeGlobalL1CacheSupported,
    CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED =
        hipDeviceAttributeLocalL1CacheSupported,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR =
        hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR =
        hipDeviceAttributeMaxRegistersPerMultiprocessor,
    CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = hipDeviceAttributeManagedMemory,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD = hipDeviceAttributeIsMultiGpuBoard,
    CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID =
        hipDeviceAttributeMultiGpuBoardGroupID,
    CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED =
        hipDeviceAttributeHostNativeAtomicSupported,
    CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO =
        hipDeviceAttributeSingleToDoublePrecisionPerfRatio,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS =
        hipDeviceAttributePageableMemoryAccess,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS =
        hipDeviceAttributeConcurrentManagedAccess,
    CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED =
        hipDeviceAttributeComputePreemptionSupported,
    CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM =
        hipDeviceAttributeCanUseHostPointerForRegisteredMem,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH =
        hipDeviceAttributeCooperativeLaunch,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH =
        hipDeviceAttributeCooperativeMultiDeviceLaunch,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN =
        hipDeviceAttributeSharedMemPerBlockOptin,
    CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED =
        hipDeviceAttributeHostRegisterSupported,
    CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES =
        hipDeviceAttributePageableMemoryAccessUsesHostPageTables,
    CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST =
        hipDeviceAttributeDirectManagedMemAccessFromHost,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED =
        hipDeviceAttributeVirtualMemoryManagementSupported,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED =
        hipDeviceAttributeVirtualMemoryManagementSupported,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR =
        hipDeviceAttributeMaxBlocksPerMultiProcessor,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE =
        hipDeviceAttributePersistingL2CacheMaxSize,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE =
        hipDeviceAttributeAccessPolicyMaxWindowSize,
    CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK =
        hipDeviceAttributeReservedSharedMemPerBlock,
    CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED =
        hipDeviceAttributeMemoryPoolsSupported;

// hipCtxCreate ignores the flags.
#define CU_CTX_SCHED_AUTO 0x00
#define CU_CTX_SCHED_SPIN 0x01
#define CU_CTX_SCHED_YIELD 0x02
#define CU_CTX_SCHED_BLOCKING_SYNC 0x04
#define CU_CTX_BLOCKING_SYNC 0x04
#define CU_CTX_SCHED_MASK 0x07
#define CU_CTX_MAP_HOST 0x08
#define CU_CTX_LMEM_RESIZE_TO_MAX 0x10
#define CU_CTX_FLAGS_MASK 0x1f

#define CU_STREAM_DEFAULT hipStreamDefault
#define CU_STREAM_NON_BLOCKING hipStreamNonBlocking
#define CU_STREAM_LEGACY hipStreamLegacy
#define CU_STREAM_PER_THREAD hipStreamPerThread
#define CU_STREAM_CAPTURE_MODE_GLOBAL hipStreamCaptureModeGlobal
#define CU_STREAM_CAPTURE_MODE_THREAD_LOCAL hipStreamCaptureModeThreadLocal
#define CU_STREAM_CAPTURE_MODE_RELAXED hipStreamCaptureModeRelaxed
#define CU_EVENT_DEFAULT hipEventDefault
#define CU_EVENT_BLOCKING_SYNC hipEventBlockingSync
#define CU_EVENT_DISABLE_TIMING hipEventDisableTiming
#define CU_EVENT_INTERPROCESS hipEventInterprocess
#define CU_MEMHOSTALLOC_PORTABLE hipHostMallocPortable
#define CU_MEMHOSTALLOC_DEVICEMAP hipHostMallocMapped
#define CU_MEMHOSTALLOC_WRITECOMBINED hipHostMallocWriteCombined

// HIP deprecates its hipCtx* functions, CUDA does not deprecate cu*.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static inline CUresult cuInit(unsigned int Flags) { return hipInit(Flags); }
static inline CUresult cuDriverGetVersion(int *Version) {
  return hipDriverGetVersion(Version);
}
static inline CUresult cuDeviceGet(CUdevice *Device, int Ordinal) {
  return hipDeviceGet(Device, Ordinal);
}
static inline CUresult cuDeviceGetCount(int *Count) {
  return hipGetDeviceCount(Count);
}
static inline CUresult cuDeviceGetAttribute(int *Value, CUdevice_attribute Attr,
                                            CUdevice Device) {
  return hipDeviceGetAttribute(Value, Attr, Device);
}
static inline CUresult cuDeviceGetName(char *Name, int Len, CUdevice Device) {
  return hipDeviceGetName(Name, Len, Device);
}
static inline CUresult cuDeviceTotalMem(size_t *Bytes, CUdevice Device) {
  return hipDeviceTotalMem(Bytes, Device);
}

static inline CUresult cuCtxCreate(CUcontext *Context, unsigned int Flags,
                                   CUdevice Device) {
  // Unlike hipCtxCreate, CUDA makes the new context current.
  CUresult Err = hipCtxCreate(Context, Flags, Device);
  return Err ? Err : hipCtxPushCurrent(*Context);
}
static inline CUresult cuCtxDestroy(CUcontext Context) {
  return hipCtxDestroy(Context);
}
static inline CUresult cuCtxPushCurrent(CUcontext Context) {
  return hipCtxPushCurrent(Context);
}
static inline CUresult cuCtxPopCurrent(CUcontext *Context) {
  CUcontext Popped; // CUDA programs pass NULL
  return hipCtxPopCurrent(Context ? Context : &Popped);
}
static inline CUresult cuCtxSetCurrent(CUcontext Context) {
  return hipCtxSetCurrent(Context);
}
static inline CUresult cuCtxGetCurrent(CUcontext *Context) {
  return hipCtxGetCurrent(Context);
}
static inline CUresult cuCtxGetDevice(CUdevice *Device) {
  return hipCtxGetDevice(Device);
}
static inline CUresult cuCtxSynchronize(void) { return hipCtxSynchronize(); }
static inline CUresult cuDevicePrimaryCtxRetain(CUcontext *Context,
                                                CUdevice Device) {
  return hipDevicePrimaryCtxRetain(Context, Device);
}
static inline CUresult cuDevicePrimaryCtxRelease(CUdevice Device) {
  return hipDevicePrimaryCtxRelease(Device);
}
static inline CUresult cuDevicePrimaryCtxReset(CUdevice Device) {
  return hipDevicePrimaryCtxReset(Device);
}
static inline CUresult
cuDevicePrimaryCtxGetState(CUdevice Device, unsigned int *Flags, int *Active) {
  return hipDevicePrimaryCtxGetState(Device, Flags, Active);
}

#pragma GCC diagnostic pop

static inline CUresult cuGetErrorName(CUresult Error, const char **Str) {
  return hipDrvGetErrorName(Error, Str);
}
static inline CUresult cuGetErrorString(CUresult Error, const char **Str) {
  return hipDrvGetErrorString(Error, Str);
}

static inline CUresult cuStreamCreate(CUstream *Stream, unsigned int Flags) {
  return hipStreamCreateWithFlags(Stream, Flags);
}
static inline CUresult cuStreamDestroy(CUstream Stream) {
  return hipStreamDestroy(Stream);
}
static inline CUresult cuStreamSynchronize(CUstream Stream) {
  return hipStreamSynchronize(Stream);
}
static inline CUresult cuStreamQuery(CUstream Stream) {
  return hipStreamQuery(Stream);
}
static inline CUresult cuStreamWaitEvent(CUstream Stream, CUevent Event,
                                         unsigned int Flags) {
  return hipStreamWaitEvent(Stream, Event, Flags);
}
static inline CUresult cuEventCreate(CUevent *Event, unsigned int Flags) {
  return hipEventCreateWithFlags(Event, Flags);
}
static inline CUresult cuEventDestroy(CUevent Event) {
  return hipEventDestroy(Event);
}
static inline CUresult cuEventRecord(CUevent Event, CUstream Stream) {
  return hipEventRecord(Event, Stream);
}
static inline CUresult cuEventSynchronize(CUevent Event) {
  return hipEventSynchronize(Event);
}
static inline CUresult cuEventQuery(CUevent Event) {
  return hipEventQuery(Event);
}
static inline CUresult cuEventElapsedTime(float *Ms, CUevent Start,
                                          CUevent End) {
  return hipEventElapsedTime(Ms, Start, End);
}

static inline CUresult cuStreamBeginCapture(CUstream Stream,
                                            CUstreamCaptureMode Mode) {
  return hipStreamBeginCapture(Stream, Mode);
}
static inline CUresult cuStreamEndCapture(CUstream Stream, CUgraph *Graph) {
  return hipStreamEndCapture(Stream, Graph);
}
static inline CUresult cuGraphInstantiateWithFlags(CUgraphExec *Exec,
                                                   CUgraph Graph,
                                                   unsigned long long Flags) {
  // libCHIP does not implement any flag of hipGraphInstantiateWithFlags.
  return Flags ? hipGraphInstantiateWithFlags(Exec, Graph, Flags)
               : hipGraphInstantiate(Exec, Graph, nullptr, nullptr, 0);
}
static inline CUresult cuGraphInstantiate(CUgraphExec *Exec, CUgraph Graph,
                                          unsigned long long Flags) {
  return cuGraphInstantiateWithFlags(Exec, Graph, Flags);
}
// The form before CUDA 12, for code that sees no CUDA_VERSION.
static inline CUresult cuGraphInstantiate(CUgraphExec *Exec, CUgraph Graph,
                                          CUgraphNode *ErrorNode, char *Log,
                                          size_t LogSize) {
  return hipGraphInstantiate(Exec, Graph, ErrorNode, Log, LogSize);
}
static inline CUresult cuGraphLaunch(CUgraphExec Exec, CUstream Stream) {
  return hipGraphLaunch(Exec, Stream);
}
static inline CUresult cuGraphDestroy(CUgraph Graph) {
  return hipGraphDestroy(Graph);
}
static inline CUresult cuGraphExecDestroy(CUgraphExec Exec) {
  return hipGraphExecDestroy(Exec);
}

static inline CUresult
cuLaunchKernel(CUfunction Function, unsigned int GridDimX,
               unsigned int GridDimY, unsigned int GridDimZ,
               unsigned int BlockDimX, unsigned int BlockDimY,
               unsigned int BlockDimZ, unsigned int SharedMemBytes,
               CUstream Stream, void **KernelParams, void **Extra) {
  return hipModuleLaunchKernel(Function, GridDimX, GridDimY, GridDimZ,
                               BlockDimX, BlockDimY, BlockDimZ, SharedMemBytes,
                               Stream, KernelParams, Extra);
}

static inline CUresult cuMemAlloc(CUdeviceptr *Ptr, size_t Size) {
  // hipMalloc accepts 0 bytes, cuMemAlloc does not.
  return Size ? hipMalloc((void **)Ptr, Size) : CUDA_ERROR_INVALID_VALUE;
}
static inline CUresult cuMemFree(CUdeviceptr Ptr) {
  return hipFree((void *)Ptr);
}
static inline CUresult cuMemAllocHost(void **Ptr, size_t Size) {
  return hipHostMalloc(Ptr, Size, 0);
}
static inline CUresult cuMemHostAlloc(void **Ptr, size_t Size,
                                      unsigned int Flags) {
  return hipHostMalloc(Ptr, Size, Flags);
}
static inline CUresult cuMemFreeHost(void *Ptr) { return hipHostFree(Ptr); }
static inline CUresult cuMemHostGetDevicePointer(CUdeviceptr *DevPtr,
                                                 void *HostPtr,
                                                 unsigned int Flags) {
  return hipHostGetDevicePointer((void **)DevPtr, HostPtr, Flags);
}
static inline CUresult cuMemGetInfo(size_t *Free, size_t *Total) {
  return hipMemGetInfo(Free, Total);
}
static inline CUresult cuMemGetAddressRange(CUdeviceptr *Base, size_t *Size,
                                            CUdeviceptr Ptr) {
  return hipMemGetAddressRange((void **)Base, Size, (void *)Ptr);
}
static inline CUresult cuMemcpy(CUdeviceptr Dst, CUdeviceptr Src, size_t Size) {
  return hipMemcpy((void *)Dst, (void *)Src, Size, hipMemcpyDefault);
}
static inline CUresult cuMemsetD8(CUdeviceptr Dst, unsigned char Value,
                                  size_t Count) {
  return hipMemsetD8((void *)Dst, Value, Count);
}
static inline CUresult cuMemsetD8Async(CUdeviceptr Dst, unsigned char Value,
                                       size_t Count, CUstream Stream) {
  return hipMemsetD8Async((void *)Dst, Value, Count, Stream);
}
static inline CUresult cuMemsetD16(CUdeviceptr Dst, unsigned short Value,
                                   size_t Count) {
  return hipMemsetD16((void *)Dst, Value, Count);
}
static inline CUresult cuMemsetD16Async(CUdeviceptr Dst, unsigned short Value,
                                        size_t Count, CUstream Stream) {
  return hipMemsetD16Async((void *)Dst, Value, Count, Stream);
}
static inline CUresult cuMemsetD32(CUdeviceptr Dst, unsigned int Value,
                                   size_t Count) {
  return hipMemsetD32((void *)Dst, Value, Count);
}
static inline CUresult cuMemsetD32Async(CUdeviceptr Dst, unsigned int Value,
                                        size_t Count, CUstream Stream) {
  return hipMemsetD32Async((void *)Dst, Value, Count, Stream);
}
