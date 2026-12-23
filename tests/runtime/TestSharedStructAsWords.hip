// Shared memory declared as a struct: one whose storage member is used as
// int words through a cast, as rocPRIM's scan does (chipStar#2791), and one
// used through its members.
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr int N = 64;

struct Raw {
  unsigned long long D[128];
};
struct Shared {
  unsigned Id;
  Raw St;
};
struct Mixed {
  int A;
  float B;
  unsigned C;
};

__global__ void words(int *Out) {
  __shared__ Shared S;
  int T = threadIdx.x;
  int *P = reinterpret_cast<int *>(&S.St);
  P[T] = T * 3 + 1;
  if (T == 0)
    S.Id = 5;
  __syncthreads();
  Out[T] = P[(T + 1) % N] + P[1] + S.Id;
}

__global__ void members(float *Out) {
  __shared__ Mixed M;
  int T = threadIdx.x;
  if (T == 0) {
    M.A = 3;
    M.B = 1.5f;
    M.C = 2;
  }
  __syncthreads();
  Out[T] = M.A + M.B + M.C + T;
}

int main() {
  int *DI, HI[N];
  float *DF, HF[N];
  bool Ok = hipMalloc(&DI, sizeof(HI)) == hipSuccess &&
            hipMalloc(&DF, sizeof(HF)) == hipSuccess;
  words<<<1, N>>>(DI);
  members<<<1, N>>>(DF);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(HI, DI, sizeof(HI), hipMemcpyDeviceToHost) == hipSuccess &&
       hipMemcpy(HF, DF, sizeof(HF), hipMemcpyDeviceToHost) == hipSuccess;
  for (int T = 0; T < N; T++)
    Ok = Ok && HI[T] == ((T + 1) % N) * 3 + 1 + 4 + 5 && HF[T] == 6.5f + T;
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
