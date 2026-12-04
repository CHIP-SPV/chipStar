#include <cuda_runtime.h>

static_assert(cudaFuncCachePreferNone == 0, "");
static_assert(cudaFuncCachePreferShared == 1, "");
static_assert(cudaFuncCachePreferL1 == 2, "");
static_assert(cudaFuncCachePreferEqual == 3, "");

__global__ void k(int *p) { *p = 1; }

cudaError_t f() { return cudaFuncSetCacheConfig(k, cudaFuncCachePreferEqual); }

cudaError_t g() {
  auto kernel = k;
  return cudaFuncSetCacheConfig(kernel, cudaFuncCachePreferL1);
}

cudaError_t h(const void *p) {
  return cudaFuncSetCacheConfig(p, cudaFuncCachePreferShared);
}
