// Reproducer for https://github.com/CHIP-SPV/chipStar/issues/2467: float
// atomicAdd on a buffer, result unused, many lanes on few addresses.
#include <hip/hip_runtime.h>

#include <cstdio>

constexpr int Threads = 4096, Buckets = 8;

// Lanes mix shared and distinct indices; sums are exact in any order.
__global__ void unused(float *F) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(&F[T % 3 ? T % Buckets : Buckets + T % 5], 1.0f);
}

// Its own kernel: a device without fp64 cannot build a pipeline with doubles.
__global__ void unusedD(double *D) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(&D[T % 3 ? T % Buckets : Buckets + T % 5], 0.5);
}

// Only even lanes add, so the subgroup is divergent at the atomic.
__global__ void divergent(float *F) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  if (T % 2 == 0)
    atomicAdd(&F[T % 4], 1.0f);
}

// The atomic runs several times per lane.
__global__ void looped(float *F) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  for (int K = 0; K < 4; ++K)
    atomicAdd(&F[(T / 8 + K) % Buckets], 1.0f);
}

// The result is used, so the plain loop stays.
__global__ void used(float *F, float *Old) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  float O = atomicAdd(&F[T % Buckets], 1.0f);
  Old[T] = O;
}

int main() {
  float *F, *Old, HF[Buckets + 5], HO[Threads];
  double *D, HD[Buckets + 5];
  hipDeviceProp_t Prop;
  if (hipGetDeviceProperties(&Prop, 0) != hipSuccess)
    return 1;
  bool Fp64 = Prop.arch.hasDoubles;
  if (hipMalloc(&F, sizeof(HF)) != hipSuccess ||
      hipMalloc(&D, sizeof(HD)) != hipSuccess ||
      hipMalloc(&Old, sizeof(HO)) != hipSuccess ||
      hipMemset(F, 0, sizeof(HF)) != hipSuccess ||
      hipMemset(D, 0, sizeof(HD)) != hipSuccess)
    return 1;
  unused<<<Threads / 256, 256>>>(F);
  if (Fp64)
    unusedD<<<Threads / 256, 256>>>(D);
  if (hipMemcpy(HF, F, sizeof(HF), hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(HD, D, sizeof(HD), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  int Exp[Buckets + 5] = {};
  for (int T = 0; T < Threads; ++T)
    ++Exp[T % 3 ? T % Buckets : Buckets + T % 5];
  bool Ok = true;
  for (int I = 0; I < Buckets + 5; ++I)
    if (HF[I] != Exp[I] || (Fp64 && HD[I] != Exp[I] * 0.5)) {
      printf("FAILED: [%d] %g %g expected %d\n", I, HF[I], HD[I], Exp[I]);
      Ok = false;
    }
  hipMemset(F, 0, sizeof(HF));
  divergent<<<Threads / 256, 256>>>(F);
  hipMemcpy(HF, F, sizeof(HF), hipMemcpyDeviceToHost);
  for (int I = 0; I < Buckets; ++I)
    if (HF[I] != (I < 4 && I % 2 == 0 ? Threads / 4 : 0)) {
      printf("FAILED divergent: [%d] %g\n", I, HF[I]);
      Ok = false;
    }
  hipMemset(F, 0, sizeof(HF));
  looped<<<Threads / 256, 256>>>(F);
  hipMemcpy(HF, F, sizeof(HF), hipMemcpyDeviceToHost);
  int LExp[Buckets] = {};
  for (int T = 0; T < Threads; ++T)
    for (int K = 0; K < 4; ++K)
      ++LExp[(T / 8 + K) % Buckets];
  for (int I = 0; I < Buckets; ++I)
    if (HF[I] != LExp[I]) {
      printf("FAILED looped: [%d] %g expected %d\n", I, HF[I], LExp[I]);
      Ok = false;
    }
  hipMemset(F, 0, sizeof(HF));
  used<<<Threads / 256, 256>>>(F, Old);
  if (hipMemcpy(HF, F, sizeof(HF), hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(HO, Old, sizeof(HO), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  for (int I = 0; I < Buckets; ++I)
    if (HF[I] != Threads / Buckets) {
      printf("FAILED used: [%d] %g\n", I, HF[I]);
      Ok = false;
    }
  // Each old value in a bucket is a distinct integer below the total.
  static bool Seen[Buckets][Threads / Buckets];
  for (int T = 0; T < Threads; ++T) {
    int O = (int)HO[T];
    if (O < 0 || O >= Threads / Buckets || Seen[T % Buckets][O]) {
      printf("FAILED used: old[%d] = %g\n", T, HO[T]);
      Ok = false;
      break;
    }
    Seen[T % Buckets][O] = true;
  }
  hipFree(F);
  hipFree(D);
  hipFree(Old);
  printf(Ok ? "PASSED\n" : "FAILED\n");
  return !Ok;
}
