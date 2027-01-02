// A struct kernel argument holding a function pointer.
#include <hip/hip_runtime.h>
#include <cstdio>

typedef float (*F)(float);
__device__ float twice(float X) { return 2 * X; }
__device__ F DevTwice = twice;
struct W {
  F Fn;
};

__global__ void k(float *Out, W S) {
  Out[0] = S.Fn != nullptr ? S.Fn(1.5f) : -1;
}

static bool run(F Fn, float Want) {
  float *D, H = 0;
  hipMalloc(&D, sizeof H);
  k<<<1, 1>>>(D, W{Fn});
  hipError_t E = hipMemcpy(&H, D, sizeof H, hipMemcpyDeviceToHost);
  return E == hipSuccess && H == Want;
}

int main() {
  F Fn = nullptr;
  hipMemcpyFromSymbol(&Fn, HIP_SYMBOL(DevTwice), sizeof Fn);
  bool Ok = run(Fn, 3) && run(nullptr, -1);
  printf("%s\n", Ok ? "PASSED" : "FAILED");
  return !Ok;
}
