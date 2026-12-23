// A kernel that reads device pointers from a table and keeps a large local
// array (SU2 MultiDotKernel).
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void K(const float *const *A, unsigned ACount,
                  const float *const *B, unsigned BCount, unsigned long Size,
                  float *D) {
  const unsigned N = ACount * BCount;
  float Local[1536];
  for (unsigned T = 0; T < N; ++T)
    Local[T] = 0;
  for (unsigned long I = threadIdx.x; I < Size; I += blockDim.x)
    for (unsigned a = 0; a < ACount; ++a) {
      const float V = A[a][I];
      for (unsigned b = 0; b < BCount; ++b)
        Local[a * BCount + b] += V * B[b][I];
    }
  for (unsigned T = 0; T < N; ++T)
    D[threadIdx.x * N + T] = Local[T];
}

int main() {
  const unsigned NA = 8, NB = 4, Threads = 32;
  const unsigned long N = 64;
  std::vector<std::vector<float>> HA(NA, std::vector<float>(N)),
      HB(NB, std::vector<float>(N));
  const float *PA[NA], *PB[NB];
  for (unsigned a = 0; a < NA; a++) {
    float *Dev;
    if (hipMalloc(&Dev, N * sizeof(float)) != hipSuccess)
      return 1;
    for (unsigned I = 0; I < N; I++)
      HA[a][I] = a + 1 + I * 0.25f;
    hipMemcpy(Dev, HA[a].data(), N * sizeof(float), hipMemcpyHostToDevice);
    PA[a] = Dev;
  }
  for (unsigned b = 0; b < NB; b++) {
    float *Dev;
    if (hipMalloc(&Dev, N * sizeof(float)) != hipSuccess)
      return 1;
    for (unsigned I = 0; I < N; I++)
      HB[b][I] = b + 2 - I * 0.5f;
    hipMemcpy(Dev, HB[b].data(), N * sizeof(float), hipMemcpyHostToDevice);
    PB[b] = Dev;
  }
  const float **A, **B;
  float *D;
  if (hipMalloc(&A, sizeof PA) != hipSuccess ||
      hipMalloc(&B, sizeof PB) != hipSuccess ||
      hipMalloc(&D, Threads * NA * NB * sizeof(float)) != hipSuccess)
    return 1;
  hipMemcpy(A, PA, sizeof PA, hipMemcpyHostToDevice);
  hipMemcpy(B, PB, sizeof PB, hipMemcpyHostToDevice);
  K<<<1, Threads>>>(A, NA, B, NB, N, D);
  std::vector<float> R(Threads * NA * NB);
  hipMemcpy(R.data(), D, R.size() * sizeof(float), hipMemcpyDeviceToHost);
  int Bad = 0;
  for (unsigned a = 0; a < NA; a++)
    for (unsigned b = 0; b < NB; b++) {
      double E = 0;
      for (unsigned I = 0; I < N; I++)
        E += (double)HA[a][I] * HB[b][I];
      double Sum = 0;
      for (unsigned T = 0; T < Threads; T++)
        Sum += R[T * NA * NB + a * NB + b];
      Bad += std::abs(Sum - E) > 1e-3 * std::abs(E);
    }
  printf("%d wrong\n%s\n", Bad, Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
