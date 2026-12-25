// Loads and stores through an index into one of two shared arrays chosen at run
// time (MFEM's `transpose ? Bt : B`).
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr int N = 64;

__global__ void K(int *Out, int Transpose) {
  __shared__ int B[N], Bt[N + 8];
  int T = threadIdx.x;
  B[T] = T;
  Bt[T] = 1000 + T;
  __syncthreads();
  int *M = Transpose ? Bt : B;
  M[T] += 5;
  __syncthreads();
  Out[T] = M[(T + 1) % N];
}

int main() {
  int *D, H[N];
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess;
  for (int C = 0; C < 2; C++) {
    K<<<1, N>>>(D, C);
    Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
    for (int T = 0; T < N; T++)
      Ok = Ok && H[T] == (C ? 1000 : 0) + (T + 1) % N + 5;
  }
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
