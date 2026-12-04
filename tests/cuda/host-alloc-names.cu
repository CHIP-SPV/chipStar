#include <cuda_runtime.h>

static_assert(cudaMemoryTypeUnregistered == 0, "");
static_assert(cudaMemoryTypeHost == 1, "");
static_assert(cudaMemoryTypeDevice == 2, "");
static_assert(cudaMemoryTypeManaged == 3, "");
static_assert(cudaErrorDevicesUnavailable == 46, "");

bool pinned(const void *p) {
  cudaPointerAttributes a;
  return cudaPointerGetAttributes(&a, p) == cudaSuccess &&
         a.type == cudaMemoryTypeHost;
}

cudaError_t alloc(void **p) {
  return cudaMallocHost(p, 64) != cudaSuccess
             ? cudaErrorDevicesUnavailable
             : cudaMallocHost(p, 64, cudaHostAllocDefault);
}
