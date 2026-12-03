// A kernel whose pointer parameter is itself volatile (`float *volatile P`)
// must compile and run. HeCBench daphne declares its output arrays this way.
// https://github.com/CHIP-SPV/chipStar/issues/2432
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float *volatile Out, int N) {
  int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < N)
    Out[I] = (float)I;
}
int main() {
  constexpr int N = 1024;
  static float H[N];
  float *D;
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess;
  hipLaunchKernelGGL(k, dim3(N / 256), dim3(256), 0, 0, D, N);
  Ok = Ok && hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < N; I++)
    Ok = Ok && H[I] == (float)I;
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
