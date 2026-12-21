// hipMalloc memory has no host address; host allocations report the queried pointer.
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
  char *D = nullptr, *H = nullptr;
  if (hipMalloc(&D, 256) != hipSuccess || hipHostMalloc(&H, 256) != hipSuccess) {
    printf("FAILED: allocation\n");
    return 1;
  }
  hipPointerAttribute_t A{};
  int Rc = 0;

// hipMalloc returns unified (host-accessible) memory on macOS.
#ifndef __APPLE__
  if (hipPointerGetAttributes(&A, D) != hipSuccess || A.hostPointer != nullptr) {
    printf("FAILED: hipMalloc hostPointer=%p, expected null\n", A.hostPointer);
    Rc = 1;
  }
#endif
  if (hipPointerGetAttributes(&A, H) != hipSuccess || A.hostPointer != H) {
    printf("FAILED: hipHostMalloc hostPointer=%p, expected %p\n", A.hostPointer, (void *)H);
    Rc = 1;
  }
  if (hipPointerGetAttributes(&A, H + 16) != hipSuccess || A.hostPointer != H + 16) {
    printf("FAILED: interior hostPointer=%p, expected %p\n", A.hostPointer, (void *)(H + 16));
    Rc = 1;
  }

  hipFree(D);
  hipHostFree(H);
  if (!Rc)
    printf("PASSED\n");
  return Rc;
}
