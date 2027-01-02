// hipPointerGetAttributes reports managed memory as hipMemoryTypeManaged with
// isManaged set, and hipHostRegister memory as hipMemoryTypeHost.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

static int Failures = 0;

static void check(const char *Kind, hipError_t Setup, const void *Ptr,
                  hipMemoryType Type, unsigned IsManaged) {
  hipPointerAttribute_t A{};
  if (Setup != hipSuccess || hipPointerGetAttributes(&A, Ptr) != hipSuccess ||
      A.type != Type || A.isManaged != IsManaged) {
    printf("FAIL: %s: setup=%d type=%d isManaged=%u, expected type=%d "
           "isManaged=%u\n",
           Kind, (int)Setup, (int)A.type, (unsigned)A.isManaged, (int)Type,
           IsManaged);
    Failures++;
  }
}

int main() {
  const size_t Size = 4096;
  int HasManaged = 0;
  if (hipDeviceGetAttribute(&HasManaged, hipDeviceAttributeManagedMemory, 0) !=
      hipSuccess) {
    printf("FAILED: hipDeviceGetAttribute\n");
    return 1;
  }

  void *M = nullptr, *D = nullptr, *H = nullptr;
  hipError_t E;
  if (HasManaged) {
    E = hipMallocManaged(&M, Size);
    check("hipMallocManaged", E, M, hipMemoryTypeManaged, 1);
  } else
    printf("SKIP: hipMallocManaged, hipDeviceAttributeManagedMemory is 0\n");
// hipMalloc returns unified (host-accessible) memory on macOS.
#ifndef __APPLE__
  E = hipMalloc(&D, Size);
  check("hipMalloc", E, D, hipMemoryTypeDevice, 0);
#endif
  E = hipHostMalloc(&H, Size);
  check("hipHostMalloc", E, H, hipMemoryTypeHost, 0);

  void *R = malloc(Size);
  E = hipHostRegister(R, Size, hipHostRegisterDefault);
  check("hipHostRegister", E, R, hipMemoryTypeHost, 0);

  if (Failures) {
    printf("FAILED\n");
    return 1;
  }
  printf("PASSED\n");
  return 0;
}
