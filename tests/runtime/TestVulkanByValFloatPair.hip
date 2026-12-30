// An aligned pair of floats passed by value is copied as one 64-bit load.
#include <hip/hip_runtime.h>
#include <cstdio>
struct alignas(8) cf { float r, i; };
__global__ void f(cf *p, cf s) { p[threadIdx.x] = s; }
int main() {
  cf *p, h[4] = {};
  int Bad = hipMalloc(&p, sizeof h) != hipSuccess;
  f<<<1, 4>>>(p, cf{1.5f, -2.f});
  Bad |= hipMemcpy(h, p, sizeof h, hipMemcpyDeviceToHost) != hipSuccess;
  for (cf V : h)
    Bad |= V.r != 1.5f || V.i != -2.f;
  printf("%s\n", Bad ? "FAILED" : "PASSED");
  return Bad;
}
