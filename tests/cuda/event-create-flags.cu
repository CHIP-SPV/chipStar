#include <cuda_runtime.h>

int main() {
  cudaEvent_t E;
  cudaEventCreate(&E);
  cudaEventDestroy(E);
  cudaEventCreate(&E, cudaEventDisableTiming);
  cudaEventDestroy(E);
  return 0;
}
