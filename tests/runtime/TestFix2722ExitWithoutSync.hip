// https://github.com/CHIP-SPV/chipStar/issues/2722: exiting with a queued kernel must not crash.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void k0() {}

int main() {
  k0<<<1, 1>>>();
  printf("PASS\n");
  return 0;
}
