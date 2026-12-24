// A pointer that is an element of a shared array or null, tested for null and
// read (chipStar#1740, MFEM).
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr int N = 64;

__global__ void K(int *Out, int Count) {
  __shared__ int S[N];
  int T = threadIdx.x;
  S[T] = T * 3 + 1;
  __syncthreads();
  int *P = T < Count ? &S[(T + 1) % N] : nullptr;
  Out[T] = P ? *P : -1;
}

int main() {
  int *D, H[N];
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess;
  K<<<1, N>>>(D, N / 2);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int T = 0; T < N; T++)
    Ok = Ok && H[T] == (T < N / 2 ? ((T + 1) % N) * 3 + 1 : -1);
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
