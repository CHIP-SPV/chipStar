#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

// A shared memory address kept in a volatile integer stays a shared address.
__global__ void k(uint64_t *out, int off) {
  extern __shared__ char sh[];
  volatile uintptr_t v = ((uintptr_t)(sh + off) + 7) & ~(uintptr_t)7;
  uint64_t *d = (uint64_t *)v;
  d[threadIdx.x] = threadIdx.x;
  out[threadIdx.x] = d[threadIdx.x];
}

int main() {
  uint64_t *Out, H[64] = {};
  hipMalloc(&Out, sizeof(H));
  k<<<1, 64, 65 * sizeof(uint64_t)>>>(Out, 3);
  hipMemcpy(H, Out, sizeof(H), hipMemcpyDeviceToHost);
  for (int i = 0; i < 64; i++)
    if (H[i] != i) {
      printf("FAIL %d: %llu\n", i, (unsigned long long)H[i]);
      return 1;
    }
  puts("PASSED");
  return 0;
}
