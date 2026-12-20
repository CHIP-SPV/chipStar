// hipDeviceSynchronize and hipStreamSynchronize(0) must wait for work the
// application appended to the immediate command list obtained from
// hipGetBackendNativeHandles.
#include <hip/hip_interop.h>
#include <hip/hip_runtime.h>
#include "ze_api.h"
#include <cstdint>
#include <cstdio>
#include <cstring>

int main() {
  uintptr_t h[8] = {};
  int n = 0;
  (void)hipGetBackendNativeHandles(0, nullptr, &n);
  if (n != 6) {
    printf("HIP_SKIP_THIS_TEST: unexpected handle count %d\n", n);
    return CHIP_SKIP_TEST;
  }
  const size_t Size = 256 << 20;
  unsigned char *Host = nullptr;
  if (hipHostMalloc(reinterpret_cast<void **>(&Host), Size) != hipSuccess) {
    printf("FAIL: hipHostMalloc\n");
    return 1;
  }

  // Phase 2 runs first so the null stream is not yet escaped.
  hipStream_t S;
  if (hipStreamCreate(&S) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
    printf("FAIL: stream setup\n");
    return 1;
  }
  (void)hipGetBackendNativeHandles(reinterpret_cast<uintptr_t>(S), h, nullptr);
  if (strcmp(reinterpret_cast<const char *>(h[0]), "level0") != 0) {
    printf("HIP_SKIP_THIS_TEST: not the level0 backend\n");
    return CHIP_SKIP_TEST;
  }
  memset(Host, 0, Size);
  unsigned char Pat2 = 0xa5;
  if (zeCommandListAppendMemoryFill(reinterpret_cast<ze_command_list_handle_t>(h[5]),
                                    Host, &Pat2, 1, Size, nullptr, 0,
                                    nullptr) != ZE_RESULT_SUCCESS) {
    printf("FAIL: zeCommandListAppendMemoryFill on stream\n");
    return 1;
  }
  if (hipStreamSynchronize(0) != hipSuccess) {
    printf("FAIL: hipStreamSynchronize(0)\n");
    return 1;
  }
  if (Host[0] != Pat2 || Host[Size - 1] != Pat2) {
    printf("FAIL: fill not complete after hipStreamSynchronize(0)\n");
    return 1;
  }
  if (hipStreamDestroy(S) != hipSuccess) {
    printf("FAIL: hipStreamDestroy\n");
    return 1;
  }

  // Phase 1: mark the null queue idle first so finish() would take its early return.
  if (hipDeviceSynchronize() != hipSuccess) {
    printf("FAIL: first hipDeviceSynchronize\n");
    return 1;
  }
  (void)hipGetBackendNativeHandles(0, h, nullptr);
  auto CmdList = reinterpret_cast<ze_command_list_handle_t>(h[5]);
  memset(Host, 0, Size);
  unsigned char Pat = 0x5a;
  if (zeCommandListAppendMemoryFill(CmdList, Host, &Pat, 1, Size, nullptr, 0,
                                    nullptr) != ZE_RESULT_SUCCESS) {
    printf("FAIL: zeCommandListAppendMemoryFill\n");
    return 1;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    printf("FAIL: second hipDeviceSynchronize\n");
    return 1;
  }
  for (size_t I = 0; I < Size; I += 4096)
    if (Host[I] != Pat || Host[Size - 1] != Pat) {
      printf("FAIL: fill not complete after hipDeviceSynchronize\n");
      return 1;
    }
  printf("PASS\n");
  return 0;
}
