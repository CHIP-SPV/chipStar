#include <hip/hip_runtime.h>
#include <cstdio>

// A global pointer kept in shared memory.
struct wf_t { short *p; };

__global__ void k(short *out, short *glob) {
  __shared__ wf_t wf[4];
  if (threadIdx.x == 0)
    for (int i = 0; i < 4; i++)
      wf[i].p = glob + 64 * i;
  __syncthreads();
  out[threadIdx.x] = wf[threadIdx.x & 3].p[threadIdx.x];
}

int main() {
  short *Out, *Glob, H[256];
  hipMalloc(&Out, 64 * sizeof(short));
  hipMalloc(&Glob, sizeof(H));
  for (int i = 0; i < 256; i++)
    H[i] = i;
  hipMemcpy(Glob, H, sizeof(H), hipMemcpyHostToDevice);
  k<<<1, 64>>>(Out, Glob);
  hipMemcpy(H, Out, 64 * sizeof(short), hipMemcpyDeviceToHost);
  for (int i = 0; i < 64; i++)
    if (H[i] != 64 * (i & 3) + i) {
      printf("FAIL %d: %d\n", i, H[i]);
      return 1;
    }
  puts("PASSED");
  return 0;
}
