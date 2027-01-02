// Compile only: the CUDA driver API names of cuda.h, included twice.
#include <cuda.h>
#include <cuda.h>

static_assert(CUDA_SUCCESS == 0 && CUDA_ERROR_NOT_READY == 600 &&
                  CUDA_ERROR_UNKNOWN == 999,
              "CUresult");

CUresult devices(CUcontext *Ctx, CUdevice *Dev) {
  int N;
  char Name[64];
  size_t Bytes;
  const char *Str;
  CUdevice_attribute Attr = CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
  cuInit(0);
  cuDriverGetVersion(&N);
  cuDeviceGetCount(&N);
  cuDeviceGet(Dev, 0);
  cuDeviceGetAttribute(&N, Attr, *Dev);
  cuDeviceGetName(Name, sizeof Name, *Dev);
  cuDeviceTotalMem(&Bytes, *Dev);
  cuCtxCreate(Ctx, CU_CTX_SCHED_AUTO | CU_CTX_MAP_HOST, *Dev);
  cuCtxPushCurrent(*Ctx);
  cuCtxPopCurrent(Ctx);
  cuCtxSetCurrent(*Ctx);
  cuCtxGetCurrent(Ctx);
  cuCtxGetDevice(Dev);
  cuCtxSynchronize();
  cuCtxDestroy(*Ctx);
  unsigned Flags;
  cuDevicePrimaryCtxRetain(Ctx, *Dev);
  cuDevicePrimaryCtxGetState(*Dev, &Flags, &N);
  cuDevicePrimaryCtxReset(*Dev);
  cuDevicePrimaryCtxRelease(*Dev);
  cuGetErrorName(CUDA_ERROR_INVALID_VALUE, &Str);
  return cuGetErrorString(CUDA_ERROR_INVALID_VALUE, &Str);
}

void streams(CUstream Stream, CUfunction Func, void **Params) {
  CUevent Start, End;
  float Ms;
  cuStreamCreate(&Stream, CU_STREAM_NON_BLOCKING);
  cuEventCreate(&Start, CU_EVENT_DEFAULT);
  cuEventCreate(&End, CU_EVENT_DISABLE_TIMING);
  cuEventRecord(Start, CU_STREAM_LEGACY);
  cuStreamWaitEvent(Stream, Start, 0);
  cuLaunchKernel(Func, 1, 1, 1, 64, 1, 1, 0, Stream, Params, nullptr);
  cuStreamQuery(Stream);
  cuStreamSynchronize(Stream);
  cuEventQuery(Start);
  cuEventSynchronize(End);
  cuEventElapsedTime(&Ms, Start, End);
  cuEventDestroy(Start);
  cuEventDestroy(End);

  CUgraph Graph;
  CUgraphExec Exec;
  cuStreamBeginCapture(Stream, CU_STREAM_CAPTURE_MODE_RELAXED);
  cuStreamEndCapture(Stream, &Graph);
  cuGraphInstantiate(&Exec, Graph, 0);
  cuGraphInstantiateWithFlags(&Exec, Graph, 0);
  cuGraphLaunch(Exec, Stream);
  cuGraphExecDestroy(Exec);
  cuGraphDestroy(Graph);
  cuStreamDestroy(Stream);
}

void memory(CUstream Stream, CUmodule Module, const void *Image) {
  CUdeviceptr Ptr, Base;
  void *Host;
  size_t Free, Total;
  cuMemAlloc(&Ptr, 64);
  cuMemAllocHost(&Host, 64);
  cuMemHostAlloc(&Host, 64, CU_MEMHOSTALLOC_DEVICEMAP);
  cuMemHostGetDevicePointer(&Base, Host, 0);
  cuMemGetInfo(&Free, &Total);
  cuMemGetAddressRange(&Base, &Total, Ptr + 16);
  cuMemcpy(Ptr, Base, 16);
  cuMemsetD8(Ptr, 1, 64);
  cuMemsetD16(Ptr, 1, 32);
  cuMemsetD32(Ptr, 1, 16);
  cuMemsetD8Async(Ptr, 1, 64, Stream);
  cuMemsetD16Async(Ptr, 1, 32, Stream);
  cuMemsetD32Async(Ptr, 1, 16, Stream);
  cuMemFreeHost(Host);
  cuMemFree(Ptr);
  cuModuleLoadDataEx(&Module, Image, 0, nullptr, nullptr);
  cuModuleUnload(Module);
}
