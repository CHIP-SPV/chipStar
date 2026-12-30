// hipExtMallocWithFlags: the default flag is hipMalloc, the special flags are
// refused (hipErrorNotSupported), bad arguments are hipErrorInvalidValue.
#include <hip/hip_runtime.h>
#include <cstdio>

static int Failures = 0;

static void expect(const char *What, hipError_t Got, hipError_t Want) {
  if (Got != Want) {
    printf("FAIL: %s: got %d, expected %d\n", What, (int)Got, (int)Want);
    Failures++;
  }
}

int main() {
  const size_t N = 256;
  void *P = nullptr;
  expect("default", hipExtMallocWithFlags(&P, N, hipDeviceMallocDefault),
         hipSuccess);
  if (!P) {
    printf("FAIL: default flag returned nullptr\n");
    return 1;
  }
  unsigned char Out[N];
  expect("memset", hipMemset(P, 0x5a, N), hipSuccess);
  expect("memcpy", hipMemcpy(Out, P, N, hipMemcpyDeviceToHost), hipSuccess);
  for (size_t I = 0; I < N; I++)
    if (Out[I] != 0x5a) {
      printf("FAIL: memory content at %zu\n", I);
      Failures++;
      break;
    }
  expect("free", hipFree(P), hipSuccess);

  void *Z = (void *)0x1;
  expect("size 0", hipExtMallocWithFlags(&Z, 0, hipDeviceMallocDefault),
         hipSuccess);
  if (Z != nullptr) {
    printf("FAIL: size 0 gave a non-null pointer\n");
    Failures++;
  }
  Z = (void *)0x1;
  expect("size 0 finegrained",
         hipExtMallocWithFlags(&Z, 0, hipDeviceMallocFinegrained), hipSuccess);
  if (Z != nullptr) {
    printf("FAIL: size 0 finegrained gave a non-null pointer\n");
    Failures++;
  }

  expect("null pointer", hipExtMallocWithFlags(nullptr, N, 0),
         hipErrorInvalidValue);
  void *Q = (void *)0x1;
  expect("flag 0x100", hipExtMallocWithFlags(&Q, N, 0x100),
         hipErrorInvalidValue);
  expect("signal size 16",
         hipExtMallocWithFlags(&Q, 16, hipMallocSignalMemory),
         hipErrorInvalidValue);

  const unsigned Special[] = {hipDeviceMallocFinegrained,
                              hipDeviceMallocUncached,
                              hipDeviceMallocContiguous};
  for (unsigned F : Special) {
    expect("special flag", hipExtMallocWithFlags(&Q, N, F),
           hipErrorNotSupported);
    if (Q != (void *)0x1) {
      printf("FAIL: pointer changed for flag %u\n", F);
      Failures++;
    }
  }
  expect("signal size 8", hipExtMallocWithFlags(&Q, 8, hipMallocSignalMemory),
         hipErrorNotSupported);
  if (Q != (void *)0x1) {
    printf("FAIL: pointer changed for signal memory\n");
    Failures++;
  }

  if (Failures) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
