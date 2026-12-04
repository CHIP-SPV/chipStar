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

cudaError_t (*fn)(void **, size_t) = cudaMallocHost;

cudaError_t allocTyped(int **ip, void **vp) {
  cudaMallocHost(ip, 64);
  cudaMallocHost(ip, 64, cudaHostAllocPortable);
  cudaMallocHost<int>(ip, 64);
  cudaMallocHost<int>(ip, 64, cudaHostAllocMapped);
  cudaMallocHost(vp, 64);
  return cudaMallocHost(vp, 64, cudaHostAllocWriteCombined);
}

bool busy(cudaError_t e) {
  switch (e) {
  case cudaErrorDevicesUnavailable:
    return true;
  case cudaSuccess:
    return false;
  default:
    return false;
  }
}
