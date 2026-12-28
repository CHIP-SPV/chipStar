#include <cuda_runtime.h>
#include <cstdio>

__constant__ int Tab[4];

__global__ void k(int *out) { out[threadIdx.x] = Tab[threadIdx.x]; }

int main() {
  int h[4] = {1, 2, 3, 4}, r[4] = {};
  int *d;
  if (cudaMemcpyToSymbol(Tab, h, sizeof h) != cudaSuccess) return 1;
  cudaMalloc(&d, sizeof r);
  k<<<1, 4>>>(d);
  cudaMemcpy(r, d, sizeof r, cudaMemcpyDeviceToHost);
  for (int i = 0; i < 4; i++)
    if (r[i] != h[i]) return 1;
  puts("PASS");
  return 0;
}
