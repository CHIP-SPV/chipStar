// CUDA 12 still declares these deprecated calls.
#include <cuda_runtime.h>

void f() {
  cudaThreadSynchronize();
  cudaThreadExit();
  cudaThreadSetLimit(hipLimitStackSize, 0);
  size_t v;
  cudaThreadGetLimit(&v, hipLimitStackSize);
  cudaThreadSetCacheConfig(hipFuncCachePreferNone);
  cudaFuncCache c;
  cudaThreadGetCacheConfig(&c);
}
