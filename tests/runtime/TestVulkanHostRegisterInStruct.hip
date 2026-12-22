// A kernel must see, and write back, host-registered memory whose device
// pointer it receives inside a by-value struct.
// https://github.com/CHIP-SPV/chipStar/issues/2827
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
struct Holder {
  int Bar;
  int *Ptr;
};
__global__ void viaStruct(Holder H) { *H.Ptr += 100; }
#define CHECK(Expr)                                                            \
  do {                                                                         \
    hipError_t E = (Expr);                                                     \
    if (E != hipSuccess) {                                                     \
      printf("FAIL: %s -> %s\n", #Expr, hipGetErrorString(E));                 \
      return 1;                                                                \
    }                                                                          \
  } while (0)
int main() {
  int *Host = static_cast<int *>(aligned_alloc(4096, 4096));
  CHECK(hipHostRegister(Host, 4096, 0));
  int *Dev = nullptr;
  CHECK(hipHostGetDevicePointer(reinterpret_cast<void **>(&Dev), Host, 0));
  Host[0] = 1;
  viaStruct<<<1, 1>>>(Holder{0, Dev});
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());
  int Got = Host[0];
  CHECK(hipHostUnregister(Host));
  free(Host);
  if (Got != 101) {
    printf("FAIL: host sees %d, expected 101\n", Got);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
