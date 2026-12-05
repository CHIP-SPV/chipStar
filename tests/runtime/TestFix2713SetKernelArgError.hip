// https://github.com/CHIP-SPV/chipStar/issues/2713: a failing clSetKernelArg
// must fail the launch itself with its own error. Run under an interposer.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

__global__ void k(int X) { (void)X; }

int main() {
  unsetenv("CLSETKERNELARG_FAILED");
  hipLaunchKernelGGL(k, dim3(1), dim3(1), 0, 0, 1);
  (void)hipDeviceSynchronize();
  (void)hipGetLastError();

  setenv("CLSETKERNELARG_FAIL", "1", 1);
  hipLaunchKernelGGL(k, dim3(1), dim3(1), 0, 0, 1);
  hipError_t Err = hipGetLastError();
  unsetenv("CLSETKERNELARG_FAIL");
  bool Injected = getenv("CLSETKERNELARG_FAILED");
  if (!Injected) {
    printf("SKIP: interposer not reached, not the OpenCL backend\n");
    return 77; // CHIP_SKIP_TEST
  }
  if (Err != hipErrorOutOfMemory) {
    printf("FAIL: launch returned %s\n", hipGetErrorString(Err));
    return 1;
  }
  printf("PASS\n");
  return 0;
}
