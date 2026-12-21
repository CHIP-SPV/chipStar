// A by-value argument with a pointer and an array indexed at run time must load on Vulkan.
// https://github.com/CHIP-SPV/chipStar/issues/2781
#include <hip/hip_runtime.h>

#include <cstdio>

struct Cap {
  float *p;
  float c[8];
};

__global__ void k(Cap f, int n) {
  float s = 0;
  for (int i = 0; i < n; i++)
    s += f.c[i];
  f.p[threadIdx.x] = s;
}

int main() {
  Cap c;
  if (hipMalloc(&c.p, 64 * sizeof(float)) != hipSuccess) {
    printf("FAIL: hipMalloc failed\n");
    return 1;
  }
  for (int i = 0; i < 8; i++)
    c.c[i] = i + 1;
  k<<<1, 64>>>(c, 8);
  float h[64] = {};
  if (hipMemcpy(h, c.p, sizeof h, hipMemcpyDeviceToHost) != hipSuccess ||
      h[5] != 36) {
    printf("FAIL (%g)\n", h[5]);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
