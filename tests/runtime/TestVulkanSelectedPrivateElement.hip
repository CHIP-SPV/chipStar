#include <hip/hip_runtime.h>
#include <cstdio>

// An element, at a run-time index, of one of two local structs chosen twice.
struct term { float f; int i; };
struct best { term t[3]; };

__global__ void k(int p, int q, int *out, int n) {
  best a, b;
  for (int i = 0; i < 3; i++) {
    a.t[i] = {float(i), n + i};
    b.t[i] = {float(i), n + 10 + i};
  }
  best &s = p ? a : b;
  best &s2 = q ? s : b;
  out[0] = s2.t[n % 3].i;
  s2.t[(n + 1) % 3].i = 100;
  out[1] = a.t[(n + 1) % 3].i;
  out[2] = b.t[(n + 1) % 3].i;
}

int main() {
  int *Out, H[3];
  hipMalloc(&Out, sizeof(H));
  for (int p = 0; p < 2; p++)
    for (int q = 0; q < 2; q++) {
      int n = 4, A = p && q;
      k<<<1, 1>>>(p, q, Out, n);
      hipMemcpy(H, Out, sizeof(H), hipMemcpyDeviceToHost);
      if (H[0] != n + 1 + (A ? 0 : 10) || H[1] != (A ? 100 : n + 2) ||
          H[2] != (A ? n + 12 : 100)) {
        printf("FAIL %d %d: %d %d %d\n", p, q, H[0], H[1], H[2]);
        return 1;
      }
    }
  puts("PASSED");
  return 0;
}
