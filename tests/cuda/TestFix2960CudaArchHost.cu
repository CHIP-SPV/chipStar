#include <cuda_runtime.h>

// __CUDA_ARCH__ must be defined in the device pass only.
__host__ int host_only() { return 0; }

__host__ __device__ int f() {
#ifdef __CUDA_ARCH__
  return threadIdx.x;
#else
  return host_only();
#endif
}

__global__ void k(int *o) { *o = f(); }

int main() { return f(); }
