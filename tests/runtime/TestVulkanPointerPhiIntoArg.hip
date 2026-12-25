// A pointer into the by-value argument, chosen by a branch and read later (QUDA
// Wilson dslash).
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>

struct Arg {
  int V[2];
};

__global__ void k(Arg A, int *Out, int C) {
  int *P;
  if (C == 0) {
    Out[0] = 1;
    P = &A.V[0];
  } else {
    P = &A.V[1];
  }
  Out[1] = 7;
  if (Out[3] > 5)
    A.V[0] = 2;
  Out[2] = *P;
}

int main() {
  Arg A{{30, 40}};
  int *Dev;
  hipMalloc(&Dev, 4 * sizeof(int));
  for (int C = 0; C < 2; ++C)
    for (int Big : {0, 9}) {
      int H[4] = {0, 0, 0, Big};
      hipMemcpy(Dev, H, sizeof(H), hipMemcpyHostToDevice);
      k<<<1, 1>>>(A, Dev, C);
      hipMemcpy(H, Dev, sizeof(H), hipMemcpyDeviceToHost);
      int Want = C ? 40 : (Big ? 2 : 30);
      printf("C=%d Out[3]=%d: %d (want %d)\n", C, Big, H[2], Want);
      assert(H[2] == Want);
    }
  hipFree(Dev);
  printf("PASSED\n");
  return 0;
}
