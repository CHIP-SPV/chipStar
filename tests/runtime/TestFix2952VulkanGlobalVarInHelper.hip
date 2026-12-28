// https://github.com/CHIP-SPV/chipStar/issues/2952
// A __device__ variable read by a function the kernel calls, not by the kernel.
#include <hip/hip_runtime.h>
#include <cstdio>

__device__ unsigned Table[4] = {3, 1, 4, 1};

__attribute__((noinline)) __device__ unsigned lookup(unsigned I) {
  return Table[I & 3];
}
__attribute__((noinline)) __device__ unsigned twice(unsigned I) {
  return lookup(I) + lookup(I + 1);
}

__global__ void k(unsigned *Out) { Out[threadIdx.x] = twice(threadIdx.x); }

int main() {
  unsigned *Dev, Host[4];
  if (hipMalloc(&Dev, sizeof(Host)))
    return 1;
  k<<<1, 4>>>(Dev);
  if (hipMemcpy(Host, Dev, sizeof(Host), hipMemcpyDeviceToHost))
    return 1;
  const unsigned Want[4] = {4, 5, 5, 4};
  for (int I = 0; I < 4; ++I)
    if (Host[I] != Want[I]) {
      printf("FAIL %d: %u\n", I, Host[I]);
      return 1;
    }
  puts("PASS");
  return 0;
}
