#include <cuda_runtime.h>

static_assert(cudaIpcMemLazyEnablePeerAccess == 1, "");
static_assert(CUDA_IPC_HANDLE_SIZE == 64, "");
static_assert(sizeof(cudaIpcMemHandle_t) == CUDA_IPC_HANDLE_SIZE, "");
static_assert(sizeof(cudaIpcEventHandle_t) == CUDA_IPC_HANDLE_SIZE, "");

cudaError_t mem(void *p) {
  cudaIpcMemHandle_t h;
  cudaError_t e = cudaIpcGetMemHandle(&h, p);
  if (e != cudaSuccess)
    return e;
  void *q;
  e = cudaIpcOpenMemHandle(&q, h, cudaIpcMemLazyEnablePeerAccess);
  if (e != cudaSuccess)
    return e;
  return cudaIpcCloseMemHandle(q);
}

cudaError_t event(cudaEvent_t ev) {
  cudaIpcEventHandle_t h;
  cudaError_t e = cudaIpcGetEventHandle(&h, ev);
  if (e != cudaSuccess)
    return e;
  cudaEvent_t out;
  return cudaIpcOpenEventHandle(&out, h);
}
