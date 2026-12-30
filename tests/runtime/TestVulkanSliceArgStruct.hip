// A struct of six ints has the layout of the hidden slice argument, and SPIR-V
// merges identical structs.
#include <hip/hip_runtime.h>
#include <cstdio>
struct six { int d[6]; };
__global__ void uses_six(int *o, six s) { o[threadIdx.x] = s.d[threadIdx.x]; }
__global__ void sliced(int *o) { o[blockIdx.x * blockDim.x + threadIdx.x] = blockIdx.x; }
int main() {
  int *p, h[6] = {};
  six s = {{1, 2, 3, 4, 5, 6}};
  int Bad = hipMalloc(&p, sizeof h) != hipSuccess;
  sliced<<<2, 3>>>(p);
  Bad |= hipMemcpy(h, p, sizeof h, hipMemcpyDeviceToHost) != hipSuccess;
  for (int I = 0; I < 6; I++)
    Bad |= h[I] != I / 3;
  uses_six<<<1, 6>>>(p, s);
  Bad |= hipMemcpy(h, p, sizeof h, hipMemcpyDeviceToHost) != hipSuccess;
  for (int I = 0; I < 6; I++)
    Bad |= h[I] != s.d[I];
  printf("%s\n", Bad ? "FAILED" : "PASSED");
  return Bad;
}
