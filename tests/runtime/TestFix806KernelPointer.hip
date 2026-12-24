// Regression test for issue #806: a __global__ function, plain or template,
// converts to a plain function pointer and launches through it.

#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(Call)                                                            \
  do {                                                                         \
    hipError_t Err = (Call);                                                   \
    if (Err != hipSuccess) {                                                   \
      printf("FAIL: %s returned %s (line %d)\n", #Call, hipGetErrorName(Err),  \
             __LINE__);                                                        \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void kern(int *P, int V) { *P = V; }
template <typename T> __global__ void tkern(T *P, T V) { *P = V; }

template <typename... Args> void launch(void (*K)(Args...), Args... A) {
  K<<<1, 1>>>(A...);
}

static int expect(int *P, int Want, const char *What) {
  int Got = 0;
  CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(&Got, P, sizeof(int), hipMemcpyDeviceToHost));
  if (Got != Want) {
    printf("FAIL: %s: got %d, expected %d\n", What, Got, Want);
    return 1;
  }
  return 0;
}

int main() {
  int *P;
  CHECK(hipMalloc(&P, sizeof(int)));
  CHECK(hipMemset(P, 0, sizeof(int)));

  void (*F)(int *, int) = kern;
  F<<<1, 1>>>(P, 11);
  if (expect(P, 11, "plain kernel via pointer"))
    return 1;

  void (*T)(int *, int) = tkern<int>;
  T<<<1, 1>>>(P, 22);
  if (expect(P, 22, "kernel template via pointer"))
    return 1;

  launch(kern, P, 33);
  if (expect(P, 33, "plain kernel via launcher"))
    return 1;

  launch(tkern<int>, P, 44);
  if (expect(P, 44, "kernel template via launcher"))
    return 1;

  CHECK(hipFree(P));
  printf("PASS\n");
  return 0;
}
