#include <cuda_profiler_api.h>

cudaError_t startStop() {
  cudaError_t e = cudaProfilerStart();
  return e != cudaSuccess ? e : cudaProfilerStop();
}

int main() { return startStop() == cudaSuccess ? 0 : 1; }
