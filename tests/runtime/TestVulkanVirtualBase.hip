// A virtual base is found through its offset in the vtable.
#include <hip/hip_runtime.h>
#include <cstdio>
struct Core { int i; __device__ Core(int x) : i(x) {} };
struct A : virtual Core { __device__ A(int x) : Core(x) {} __device__ int f() { return i + 1; } };
struct B : virtual Core { __device__ B(int x) : Core(x) {} __device__ int g() { return i * 2; } };
struct C : A, B { __device__ C(int x) : Core(x), A(x), B(x) {} };
__global__ void k(int *o) { C c(threadIdx.x); o[threadIdx.x] = c.f() + c.g(); }
int main() {
  int *d, h[8] = {};
  (void)hipMalloc(&d, sizeof h);
  k<<<1, 8>>>(d);
  (void)hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  int bad = hipDeviceSynchronize() != hipSuccess;
  for (int i = 0; i < 8; i++)
    bad += h[i] != 3 * i + 1;
  printf("%s\n", bad ? "FAIL" : "PASS");
  return bad != 0;
}
