#include <cuda_runtime.h>

static_assert(cudaLimitStackSize == 0, "");
static_assert(cudaLimitPrintfFifoSize == 1, "");
static_assert(cudaLimitMallocHeapSize == 2, "");

cudaError_t f(size_t *v) {
  cudaError_t e = cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1 << 20);
  if (e != cudaSuccess)
    return e;
  return cudaDeviceGetLimit(v, cudaLimitPrintfFifoSize);
}

cudaError_t g(cudaLimit l) { return cudaDeviceSetLimit(l, 0); }
