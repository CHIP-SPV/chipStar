// A kernel compares a function pointer argument with null and with a function.
#include <hip/hip_runtime.h>
#include <cstdio>

typedef float (*F)(float);
__device__ float twice(float X) { return 2 * X; }
__device__ F DevTwice = twice;

__global__ void k(int *Out, F Fn) {
  Out[0] = Fn != nullptr;
  Out[1] = Fn == twice;
}

static bool run(F Fn, int Want) {
  int *D, H[2] = {-1, -1};
  hipMalloc(&D, sizeof H);
  k<<<1, 1>>>(D, Fn);
  hipError_t E = hipMemcpy(H, D, sizeof H, hipMemcpyDeviceToHost);
  return E == hipSuccess && H[0] == Want && H[1] == Want;
}

int main() {
  F Fn = nullptr;
  hipMemcpyFromSymbol(&Fn, HIP_SYMBOL(DevTwice), sizeof Fn);
  bool Ok = run(Fn, 1) && run(nullptr, 0);
  printf("%s\n", Ok ? "PASSED" : "FAILED");
  return !Ok;
}
