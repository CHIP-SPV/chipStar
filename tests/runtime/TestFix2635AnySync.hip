// __any_sync must exist and vote: full and partial masks (CHIP-SPV/chipStar#2635).
#include "CHIPDriver.hh"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void votes(int *Out) {
  unsigned L = __lane_id(), M = L < 2 ? 0x3u : ~0x3u;
  Out[threadIdx.x] = (__any_sync(0xFFFFFFFF, 0) != 0) |
                     ((__any_sync(0xFFFFFFFF, L == 1) != 0) << 1) |
                     ((__any_sync(M, L == 1) != 0) << 2) |
                     ((__any_sync(M, L == 2) != 0) << 3);
}

int main() {
  hipDeviceProp_t Props;
  (void)hipGetDeviceProperties(&Props, 0);
  // Mali cannot link the ballot device library (CHIP-SPV/chipStar#1368).
  if (!Props.arch.hasWarpBallot || std::strstr(Props.name, "Mali")) {
    printf("HIP_SKIP_THIS_TEST: device cannot run __ballot()\n");
    return CHIP_SKIP_TEST;
  }
  int N = Props.warpSize, *D, H[1024];
  (void)hipMalloc(&D, sizeof(H));
  votes<<<1, N>>>(D);
  (void)hipMemcpy(H, D, N * sizeof(int), hipMemcpyDeviceToHost);
  (void)hipFree(D);
  int Bad = 0;
  for (int T = 0; T < N; ++T)
    if (H[T] != (T < 2 ? 0b0110 : 0b1010) && Bad++ < 4)
      printf("lane %d: got %#x, expected %#x\n", T, H[T], T < 2 ? 0x6 : 0xa);
  printf("%s\n", Bad ? "FAILED" : "PASSED");
  return Bad != 0;
}
