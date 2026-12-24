// A local copy of a struct of buffer pointers, one read at a run-time byte
// offset, as rocPRIM's lookback scan state does.
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr int N = 64;

struct State {
  int *A, *B, *C;
};

__global__ void K(State S, int *Out, size_t Off) {
  State L;
  __builtin_memcpy(&L, &S, sizeof(L));
  int T = threadIdx.x;
  int *P = *reinterpret_cast<int **>(reinterpret_cast<char *>(&L) + Off);
  Out[T] = P[T];
}

int main() {
  int *D[4], H[3][N], R[N];
  bool Ok = true;
  for (auto &P : D)
    Ok = Ok && hipMalloc(&P, sizeof(R)) == hipSuccess;
  for (int B = 0; B < 3; B++) {
    for (int T = 0; T < N; T++)
      H[B][T] = 1000 * B + T;
    Ok = Ok &&
         hipMemcpy(D[B], H[B], sizeof(R), hipMemcpyHostToDevice) == hipSuccess;
  }
  K<<<1, N>>>(State{D[0], D[1], D[2]}, D[3], 2 * sizeof(int *));
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(R, D[3], sizeof(R), hipMemcpyDeviceToHost) == hipSuccess;
  for (int T = 0; T < N; T++)
    Ok = Ok && R[T] == H[2][T];
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
