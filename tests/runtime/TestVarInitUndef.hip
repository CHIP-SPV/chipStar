// A texture reference is a device variable with no initial value that holds a
// pointer.
#include <hip/hip_runtime.h>
#include <cstdio>

texture<float4> Tex;

// Tex holds no defined value; the branch never taken only keeps it in use.
__global__ void k(int *Out) { *Out = Out ? 42 : Tex.normalized; }

int main() {
  int *D, R = 0;
  hipMalloc(&D, sizeof(int));
  k<<<1, 1>>>(D);
  hipError_t E = hipMemcpy(&R, D, sizeof(int), hipMemcpyDeviceToHost);
  printf("%s\n", E == hipSuccess && R == 42 ? "PASSED" : "FAILED");
  return !(E == hipSuccess && R == 42);
}
