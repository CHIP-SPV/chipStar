// Every thread of a grid the Vulkan backend launches in several submits runs
// exactly once, and a kernel reading gridDim sees the whole grid.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void k(int *out, int gx, int gy) {
  int b = blockIdx.x + gx * (blockIdx.y + gy * blockIdx.z);
  int i = b * blockDim.x + threadIdx.x;
  out[i] += 1 + b;
}
__global__ void kg(int *out) {
  int b = blockIdx.x + gridDim.x * blockIdx.y;
  out[b * blockDim.x + threadIdx.x] += 1 + b + gridDim.x * 1000 + gridDim.y;
}
static int run(int gx, int gy, int gz, int bs, bool useGrid) {
  int n = gx * gy * gz * bs;
  std::vector<int> h(n, 0);
  int *d;
  hipMalloc(&d, n * sizeof(int));
  hipMemcpy(d, h.data(), n * sizeof(int), hipMemcpyHostToDevice);
  if (useGrid)
    kg<<<dim3(gx, gy, gz), bs>>>(d);
  else
    k<<<dim3(gx, gy, gz), bs>>>(d, gx, gy);
  hipMemcpy(h.data(), d, n * sizeof(int), hipMemcpyDeviceToHost);
  hipFree(d);
  int bad = 0;
  for (int i = 0; i < n; i++)
    bad += h[i] != 1 + i / bs + (useGrid ? gx * 1000 + gy : 0);
  printf("%dx%dx%d block %d%s: %d wrong\n", gx, gy, gz, bs,
         useGrid ? " gridDim" : "", bad);
  return bad;
}
int main() {
  int bad = run(3000, 1, 1, 256, false) + run(1, 3000, 1, 256, false) +
            run(300, 7, 3, 64, false) + run(5, 5, 300, 128, false) +
            run(7, 1, 1, 32, false) + run(3000, 2, 1, 256, true);
  printf(bad ? "FAIL\n" : "PASS\n");
  return bad != 0;
}
