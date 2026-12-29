// A program with no embedded kernels must exit cleanly (#3039).
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
  int *P = nullptr, V = 0;
  if (hipMalloc(&P, sizeof(V)) != hipSuccess ||
      hipMemset(P, 1, sizeof(V)) != hipSuccess ||
      hipMemcpy(&V, P, sizeof(V), hipMemcpyDeviceToHost) != hipSuccess ||
      V != 0x01010101)
    return 1;
  std::puts("PASS");
  return 0;
}
