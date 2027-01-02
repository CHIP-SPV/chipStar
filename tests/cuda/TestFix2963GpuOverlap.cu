#include <cuda_runtime.h>
#include <cstdio>

int main() {
  int Overlap = -1, Engines = -1;
  if (cudaDeviceGetAttribute(&Overlap, cudaDevAttrGpuOverlap, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&Engines, cudaDevAttrAsyncEngineCount, 0) !=
          cudaSuccess)
    return 1;
  printf("overlap=%d asyncEngineCount=%d\n", Overlap, Engines);
  // Distinct case labels: an alias of the two attributes would not compile.
  switch (cudaDevAttrGpuOverlap) {
  case cudaDevAttrGpuOverlap:
  case cudaDevAttrAsyncEngineCount:
    break;
  }
  if ((Overlap != 0 && Overlap != 1) || Overlap != (Engines > 0))
    return 1;
  printf("PASS\n");
  return 0;
}
