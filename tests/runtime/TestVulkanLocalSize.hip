// hipFuncGetAttributes reports a kernel's private memory.
#include <cassert>
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void scratch(int *P) {
  volatile int A[64];
  for (int I = 0; I < 64; ++I)
    A[I] = I;
  P[0] = A[P[0] & 63];
}

__global__ void plain(int *P) { P[0] += 1; }

int main() {
  hipFuncAttributes Attr;
  assert(hipFuncGetAttributes(&Attr, (void *)scratch) == hipSuccess);
  assert(Attr.localSizeBytes >= 256);
  assert(hipFuncGetAttributes(&Attr, (void *)plain) == hipSuccess);
  assert(Attr.localSizeBytes == 0);
  puts("PASSED");
  return 0;
}
