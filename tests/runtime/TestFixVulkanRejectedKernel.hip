// A kernel the Vulkan compiler rejects must fail only its own launch.
#include <hip/hip_runtime.h>
#include <cstdio>

// Declared but never defined, so bad() is rejected.
extern __device__ void nothere(int *);
__global__ void bad(int *P) { nothere(P); }
__global__ void fine(int *P) { P[0] = 42; }

int main() {
  int *D, H = 0;
  (void)hipMalloc(&D, sizeof H);
  fine<<<1, 1>>>(D);
  hipError_t Fine = hipGetLastError();
  (void)hipMemcpy(&H, D, sizeof H, hipMemcpyDeviceToHost);
  bad<<<1, 1>>>(D);
  hipError_t Bad = hipGetLastError();

  printf("fine: %s, value %d (want 42); bad: %s\n", hipGetErrorName(Fine), H,
         hipGetErrorName(Bad));
  if (Fine != hipSuccess || H != 42 || Bad != hipErrorSharedObjectInitFailed) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
