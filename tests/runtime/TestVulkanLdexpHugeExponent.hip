// ldexp and scalbn overflow to infinity when the exponent is near INT_MAX.
// https://github.com/CHIP-SPV/chipStar/issues/2198
#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdio>

__global__ void K(float *O, const int *N) {
  O[0] = ldexpf(1.0f, N[0]);
  O[1] = ldexpf(1.0f, N[1]);
  O[2] = scalbnf(1.0f, N[0]);
  O[3] = scalbnf(1.0f, N[1]);
  O[4] = ldexpf(1.0f, N[2]);
}

int main() {
  float *O, H[5] = {};
  int *N, HN[3] = {INT_MAX, INT_MAX - 100, 3};
  bool Ok = hipMalloc(&O, sizeof H) == hipSuccess &&
            hipMalloc(&N, sizeof HN) == hipSuccess &&
            hipMemcpy(N, HN, sizeof HN, hipMemcpyHostToDevice) == hipSuccess;
  hipLaunchKernelGGL(K, dim3(1), dim3(1), 0, 0, O, N);
  Ok = Ok && hipMemcpy(H, O, sizeof H, hipMemcpyDeviceToHost) == hipSuccess;
  printf("%g %g %g %g %g\n", H[0], H[1], H[2], H[3], H[4]);
  bool Pass = Ok && H[4] == 8.0f;
  for (int I = 0; I < 4; ++I)
    Pass = Pass && std::isinf(H[I]) && H[I] > 0;
  puts(Pass ? "PASS" : "FAIL");
  return !Pass;
}
