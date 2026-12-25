// #2881: a registered kernel absent from the device image must fail only its
// own launch.
#include <hip/hip_runtime.h>
#include <cstdio>

#ifdef __HIP_DEVICE_COMPILE__
constexpr int LIMIT = 5;
#else
constexpr int LIMIT = 10;
#endif

// The host registers k<10>, the device image only has k<5>.
template <int N> __global__ void k(int *P) { P[0] = N; }
__global__ void fine(int *P) { P[0] = 42; }

int main() {
  int *D, H = 0;
  (void)hipMalloc(&D, sizeof H);
  k<LIMIT><<<1, 1>>>(D);
  hipError_t Missing1 = hipGetLastError();
  fine<<<1, 1>>>(D);
  hipError_t Fine = hipGetLastError();
  hipDeviceSynchronize();
  (void)hipMemcpy(&H, D, sizeof H, hipMemcpyDeviceToHost);
  k<LIMIT><<<1, 1>>>(D);
  hipError_t Missing2 = hipGetLastError();

  printf("fine: %s, value %d (want 42)\n", hipGetErrorName(Fine), H);
  printf("missing: %s, then %s\n", hipGetErrorName(Missing1),
         hipGetErrorName(Missing2));
  if (Fine != hipSuccess || H != 42 ||
      Missing1 != hipErrorSharedObjectInitFailed ||
      Missing2 != hipErrorSharedObjectInitFailed) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
