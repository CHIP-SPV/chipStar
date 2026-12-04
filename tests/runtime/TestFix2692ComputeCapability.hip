// Devices with images and unified memory must report compute capability >= 5.
// https://github.com/CHIP-SPV/chipStar/issues/2692
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
  int N = 0;
  if (hipGetDeviceCount(&N) != hipSuccess || N < 1) {
    printf("FAIL: no device\n");
    return 1;
  }
  for (int I = 0; I < N; ++I) {
    hipDeviceProp_t P;
    if (hipGetDeviceProperties(&P, I) != hipSuccess) {
      printf("FAIL: hipGetDeviceProperties(%d)\n", I);
      return 1;
    }
    int Major = 0, Minor = 0;
    if (hipDeviceComputeCapability(&Major, &Minor, I) != hipSuccess) {
      printf("FAIL: hipDeviceComputeCapability(%d)\n", I);
      return 1;
    }
    printf("device %d: %d.%d (props %d.%d)\n", I, Major, Minor, P.major,
           P.minor);
    if (P.managedMemory && P.maxTexture2D[0] > 0 &&
        (P.major < 5 || Major < 5)) {
      printf("FAIL: device %d reports compute capability below 5\n", I);
      return 1;
    }
  }
  printf("PASS\n");
  return 0;
}
