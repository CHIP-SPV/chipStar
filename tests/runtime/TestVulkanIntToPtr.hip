// Kernels that make a pointer out of an integer: an address passed in a
// uintptr_t field, and a pointer argument rounded up to 16 bytes as rocThrust
// does (chipStar#2850).
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

constexpr int N = 64;

struct Field {
  uintptr_t P;
  int V;
};

__global__ void throughField(Field F) { ((int *)F.P)[threadIdx.x] = F.V; }

__global__ void aligned(int *Q) {
  int *P = (int *)(((uintptr_t)Q + 15) & ~(uintptr_t)15);
  P[threadIdx.x] = threadIdx.x + 1;
}

int main() {
  int *D, H[N + 4];
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess;
  throughField<<<1, N>>>(Field{(uintptr_t)(D + 2), 7});
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < N; I++)
    Ok = Ok && H[I + 2] == 7;

  // D + 1 is 4 bytes past a 16-byte boundary: the kernel starts at D + 4.
  Ok = Ok && (uintptr_t)D % 16 == 0 &&
       hipMemset(D, 0, sizeof(H)) == hipSuccess;
  aligned<<<1, N>>>(D + 1);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < N + 4; I++)
    Ok = Ok && H[I] == (I < 4 ? 0 : I - 3);
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
