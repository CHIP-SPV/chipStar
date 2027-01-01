#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

// A shared memory address kept in a volatile integer stays a shared address.
__global__ void k(double *out, int off) {
  extern __shared__ char sh[];
  volatile uintptr_t v = ((uintptr_t)(sh + off) + 7) & ~(uintptr_t)7;
  double *d = (double *)v;
  d[threadIdx.x] = threadIdx.x;
  out[threadIdx.x] = d[threadIdx.x];
}

int main() {
  double *Out, H[64] = {};
  hipMalloc(&Out, sizeof(H));
  k<<<1, 64, 65 * sizeof(double)>>>(Out, 3);
  hipMemcpy(H, Out, sizeof(H), hipMemcpyDeviceToHost);
  for (int i = 0; i < 64; i++)
    if (H[i] != i) {
      printf("FAIL %d: %f\n", i, H[i]);
      return 1;
    }
  puts("PASSED");
  return 0;
}
