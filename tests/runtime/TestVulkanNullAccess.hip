// Accesses through a null pointer on paths that do not run.
#include <hip/hip_runtime.h>
#include <cstdio>
struct sp { int *p; int n; };
__global__ void load(int *o, int n) {
  int *p = nullptr;
  int r = 3;
  if (n > 5)
    r = *p;
  o[threadIdx.x] = r;
}
__global__ void span(int *o, int n) {
  sp s{nullptr, 0};
  if (n > 5)
    s.n = n;
  int r = 4;
  for (int i = 0; i < s.n; i++)
    r += s.p[i];
  o[threadIdx.x] = r;
}
__global__ void store(int *o, int n) {
  int *p = nullptr;
  if (n > 5)
    *p = n;
  o[threadIdx.x] = 5;
}
int main() {
  int *p, h = 0;
  int Bad = hipMalloc(&p, sizeof h) != hipSuccess;
  auto check = [&](int Want) {
    Bad |= hipMemcpy(&h, p, sizeof h, hipMemcpyDeviceToHost) != hipSuccess;
    Bad |= h != Want;
  };
  load<<<1, 1>>>(p, 0);
  check(3);
  span<<<1, 1>>>(p, 0);
  check(4);
  store<<<1, 1>>>(p, 0);
  check(5);
  printf("%s\n", Bad ? "FAILED" : "PASSED");
  return Bad;
}
