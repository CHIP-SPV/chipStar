// sharedMemPerBlockOptin must be reported (equal to sharedMemPerBlock, since
// chipStar has no extra opt-in capacity) by both the props struct and the
// attribute query.

#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
  hipDeviceProp_t Props;
  if (hipGetDeviceProperties(&Props, 0) != hipSuccess)
    return 1;
  int Attr = 0;
  if (hipDeviceGetAttribute(&Attr, hipDeviceAttributeSharedMemPerBlockOptin,
                            0) != hipSuccess)
    return 1;
  if (Props.sharedMemPerBlockOptin == 0 ||
      Props.sharedMemPerBlockOptin != Props.sharedMemPerBlock ||
      (size_t)Attr != Props.sharedMemPerBlock) {
    printf("FAIL: optin=%zu attr=%d perBlock=%zu\n",
           Props.sharedMemPerBlockOptin, Attr, Props.sharedMemPerBlock);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
