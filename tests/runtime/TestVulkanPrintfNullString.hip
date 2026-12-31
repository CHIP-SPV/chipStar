// printf("%s") of a null pointer compiles and prints as CUDA does.
#include <hip/hip_runtime.h>
__global__ void k() {
  const char *N = nullptr;
  printf("s=%s p=%p\n", N, (void *)N);
}
int main() {
  k<<<1, 1>>>();
  return hipDeviceSynchronize() != hipSuccess;
}
