#include <cuda_runtime.h>
__global__ void k() {}
int main() {
  int V = 0;
  cudaDeviceGetAttribute(&V, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, V);
  cudaFuncSetAttribute((const void *)k,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, V);
  return 0;
}
