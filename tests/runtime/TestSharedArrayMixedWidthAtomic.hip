// Threads write neighbouring bytes and shorts of a shared 64-bit array and
// atomicOr a 32-bit word of it (cuSZ).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

typedef short __attribute__((may_alias)) AShort;
typedef int __attribute__((may_alias)) AInt;

__global__ void k(unsigned long long *O) {
  __shared__ unsigned long long S[64];
  unsigned T = threadIdx.x;
  char *B = reinterpret_cast<char *>(S);
  S[T] = 0;
  __syncthreads();
  B[T] = static_cast<char>(T + 1);
  reinterpret_cast<AShort *>(S)[32 + T] = static_cast<short>(1000 + T);
  atomicOr(reinterpret_cast<AInt *>(B + 192 + 4 * (T & 1)), 1 << (T >> 1));
  __syncthreads();
  O[T] = S[T];
}

int main() {
  unsigned long long E[64] = {}, H[64], *D;
  char *B = reinterpret_cast<char *>(E);
  for (unsigned T = 0; T < 64; T++) {
    B[T] = static_cast<char>(T + 1);
    short V = static_cast<short>(1000 + T);
    memcpy(B + 64 + 2 * T, &V, 2);
    int W;
    memcpy(&W, B + 192 + 4 * (T & 1), 4);
    W |= 1 << (T >> 1);
    memcpy(B + 192 + 4 * (T & 1), &W, 4);
  }
  if (hipMalloc(&D, sizeof H) != hipSuccess)
    return 1;
  k<<<1, 64>>>(D);
  if (hipMemcpy(H, D, sizeof H, hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  unsigned Bad = 0;
  for (unsigned I = 0; I < 64; I++)
    Bad += H[I] != E[I];
  hipFree(D);
  printf("%u wrong\n%s\n", Bad, Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
