// Bytes of a scalar local read and written at run-time indices.
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(unsigned *o, unsigned long v) {
  unsigned long x = v;
  ((unsigned char *)&x)[threadIdx.x] += 1;
  o[threadIdx.x] = ((unsigned char *)&x)[(threadIdx.x + blockDim.x / 2) % 8];
  o[threadIdx.x + 8] = ((unsigned char *)&x)[threadIdx.x];
}
int main() {
  unsigned *p, h[16] = {};
  int Bad = hipMalloc(&p, sizeof h) != hipSuccess;
  k<<<1, 8>>>(p, 0x8070605040302010ul);
  Bad |= hipMemcpy(h, p, sizeof h, hipMemcpyDeviceToHost) != hipSuccess;
  for (int I = 0; I < 8; I++)
    Bad |= h[I] != 16u * ((I + 4) % 8 + 1) + ((I + 4) % 8 == I) ||
           h[I + 8] != 16u * (I + 1) + 1;
  printf("%s\n", Bad ? "FAILED" : "PASSED");
  return Bad;
}
