// #2026: a registered kernel the module lacks must fail as a module load error.
#include <hip/hip_runtime.h>
#include <cstdio>

// Registers first; absent sibling kernels must not fail it (#2881).
__global__ void good(int) {}

#ifndef __HIP_DEVICE_COMPILE__
// Host only, so the module builds on every driver but lacks this kernel.
__global__ void missing(int) {}

int main() {
  hipError_t Errs[3];
  good<<<1, 1>>>(0);
  Errs[0] = hipGetLastError();
  missing<<<1, 1>>>(0);
  Errs[1] = hipGetLastError();
  good<<<1, 1>>>(0);
  Errs[2] = hipGetLastError();
  // Exiting with a launch in flight crashes on PoCL (#2722).
  (void)hipDeviceSynchronize();
  if (Errs[0] != hipSuccess || Errs[1] != hipErrorSharedObjectInitFailed ||
      Errs[2] != hipSuccess) {
    printf("FAILED: got %s, %s, %s\n", hipGetErrorName(Errs[0]),
           hipGetErrorName(Errs[1]), hipGetErrorName(Errs[2]));
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
#endif
