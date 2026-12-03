// A device must evaluate (f + x) - f as written, not as x: reproducible
// summation (HeCBench rfs) truncates its terms with it.
// https://github.com/CHIP-SPV/chipStar/issues/2541
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void addThenSub(float F, const float *X, float *Out, int N) {
  int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < N)
    Out[I] = (F + X[I]) - F;
}

int main() {
  constexpr int N = 4096;
  static float X[N], Out[N];
  unsigned Seed = 12345;
  for (int I = 0; I < N; I++) {
    Seed = Seed * 1664525u + 1013904223u;
    X[I] = (float)(Seed >> 8) / (float)(1 << 24); // [0, 1)
  }
  volatile float F = 1024.0f; // keeps the host from folding the expression

  float *DX, *DOut;
  bool Ok = hipMalloc(&DX, sizeof(X)) == hipSuccess &&
            hipMalloc(&DOut, sizeof(Out)) == hipSuccess &&
            hipMemcpy(DX, X, sizeof(X), hipMemcpyHostToDevice) == hipSuccess;
  hipLaunchKernelGGL(addThenSub, dim3(N / 256), dim3(256), 0, 0, 1024.0f, DX,
                     DOut, N);
  Ok = Ok &&
       hipMemcpy(Out, DOut, sizeof(Out), hipMemcpyDeviceToHost) == hipSuccess;

  int Mismatches = 0;
  for (int I = 0; I < N; I++) {
    float Ref = (F + X[I]) - F;
    Mismatches += memcmp(&Out[I], &Ref, sizeof(float)) != 0;
  }
  printf("%d of %d elements differ from the host\n", Mismatches, N);
  bool Pass = Ok && Mismatches == 0;
  puts(Pass ? "PASS" : "FAIL");
  return !Pass;
}
