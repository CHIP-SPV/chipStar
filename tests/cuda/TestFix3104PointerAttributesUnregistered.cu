// cudaPointerGetAttributes reports a pointer the runtime does not know as unregistered.
#include <cstdio>
#include <cuda_runtime.h>

static int Bad = 0;
#define CHECK(C, ...)                                                          \
  do {                                                                         \
    if (!(C)) {                                                                \
      printf("FAIL line %d: %s: ", __LINE__, #C);                              \
      printf(__VA_ARGS__);                                                     \
      printf("\n");                                                            \
      Bad = 1;                                                                 \
    }                                                                          \
  } while (0)

static void checkUnregistered(const char *Name, const void *Ptr) {
  int Dummy = 0;
  cudaPointerAttributes A;
  cudaMemoryType Type = cudaMemoryTypeDevice;
  A.type = Type;
  A.device = 77;
  A.devicePointer = A.hostPointer = &Dummy;
  cudaError_t R = cudaPointerGetAttributes(&A, Ptr);
  cudaError_t Last = cudaGetLastError();
  CHECK(R == cudaSuccess, "%s: status %d", Name, (int)R);
  CHECK(Last == cudaSuccess, "%s: last error %d", Name, (int)Last);
  CHECK(A.type == cudaMemoryTypeUnregistered, "%s: type %d", Name, (int)A.type);
  CHECK(A.device == cudaInvalidDeviceId, "%s: device %d", Name, A.device);
  CHECK(A.devicePointer == nullptr, "%s: devicePointer %p", Name,
        A.devicePointer);
  CHECK(A.hostPointer == Ptr, "%s: hostPointer %p", Name, A.hostPointer);
}

int main() {
  int Stack = 0;
  int *D = nullptr;
  if (cudaMalloc(&D, sizeof(int)) != cudaSuccess) {
    printf("FAIL: cudaMalloc\n");
    return 1;
  }
  cudaGetLastError();

  checkUnregistered("null", nullptr);
  checkUnregistered("stack", &Stack);

  cudaPointerAttributes A;
  cudaError_t R = cudaPointerGetAttributes(&A, D);
  CHECK(R == cudaSuccess, "device: status %d", (int)R);
  CHECK(A.type == cudaMemoryTypeDevice, "device: type %d", (int)A.type);

  // An error pending before the query is still reported afterwards.
  cudaError_t Pending = cudaMalloc((void **)nullptr, sizeof(int));
  CHECK(Pending == cudaErrorInvalidValue, "pending: cudaMalloc %d",
        (int)Pending);
  R = cudaPointerGetAttributes(&A, nullptr);
  CHECK(R == cudaSuccess, "pending: status %d", (int)R);
  CHECK(A.type == cudaMemoryTypeUnregistered, "pending: type %d",
        (int)A.type);
  CHECK(cudaGetLastError() != cudaSuccess, "pending error was cleared");

  cudaFree(D);
  if (Bad)
    return 1;
  printf("PASS\n");
  return 0;
}
