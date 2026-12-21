// A kernel that compares the address of a local with a pointer loaded from
// device memory, as a copy assignment's self check does, must compile and run.
// https://github.com/CHIP-SPV/chipStar/issues/2802
#include <hip/hip_runtime.h>
#include <cstdio>
struct Particle {
  float X[6];
  int Id;
  __host__ __device__ Particle &operator=(const Particle &O) {
    if (this != &O) {
      for (int I = 0; I < 6; I++)
        X[I] = O.X[I];
      Id = O.Id;
    }
    return *this;
  }
};
struct Vault {
  Particle *Data;
};
__global__ void sum(Vault *V, float *Out, int N) {
  int T = threadIdx.x;
  if (T >= N)
    return;
  Particle P{};
  P = V->Data[T];
  float S = P.Id;
  for (int I = 0; I < 6; I++)
    S += P.X[I];
  Out[T] = S;
}
int main() {
  constexpr int N = 32;
  Particle *D, H[N];
  Vault *V, HV;
  float *O, R[N];
  bool Ok = hipMalloc(&D, sizeof H) == hipSuccess &&
            hipMalloc(&V, sizeof HV) == hipSuccess &&
            hipMalloc(&O, sizeof R) == hipSuccess;
  for (int I = 0; I < N; I++) {
    H[I].Id = I;
    for (int J = 0; J < 6; J++)
      H[I].X[J] = J + 1;
  }
  HV.Data = D;
  Ok = Ok && hipMemcpy(D, H, sizeof H, hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(V, &HV, sizeof HV, hipMemcpyHostToDevice) == hipSuccess;
  hipLaunchKernelGGL(sum, dim3(1), dim3(N), 0, 0, V, O, N);
  Ok = Ok && hipMemcpy(R, O, sizeof R, hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < N; I++)
    Ok = Ok && R[I] == 21.0f + I;
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
