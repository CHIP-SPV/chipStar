// hipGraphInstantiateWithFlags must accept the flags AMD accepts and reject
// undefined ones with hipErrorInvalidValue.
#include <hip/hip_runtime.h>
#include <iostream>

__global__ void setValue(int *Dst) { *Dst = 42; }

#define CHECK(Call)                                                            \
  do {                                                                         \
    hipError_t Err = (Call);                                                   \
    if (Err != hipSuccess) {                                                   \
      std::cout << "FAIL: " #Call " -> " << hipGetErrorString(Err) << "\n";    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  hipStream_t Stream;
  CHECK(hipStreamCreate(&Stream));
  int *Dev;
  CHECK(hipMalloc(&Dev, sizeof(int)));

  hipGraph_t Graph;
  CHECK(hipStreamBeginCapture(Stream, hipStreamCaptureModeGlobal));
  setValue<<<1, 1, 0, Stream>>>(Dev);
  CHECK(hipGetLastError());
  CHECK(hipStreamEndCapture(Stream, &Graph));

  const unsigned long long Flags[] = {0, hipGraphInstantiateFlagAutoFreeOnLaunch,
                                      hipGraphInstantiateFlagUseNodePriority};
  for (unsigned long long Flag : Flags) {
    CHECK(hipMemset(Dev, 0, sizeof(int)));
    hipGraphExec_t Exec;
    CHECK(hipGraphInstantiateWithFlags(&Exec, Graph, Flag));
    CHECK(hipGraphLaunch(Exec, Stream));
    CHECK(hipStreamSynchronize(Stream));
    int Host = 0;
    CHECK(hipMemcpy(&Host, Dev, sizeof(int), hipMemcpyDeviceToHost));
    if (Host != 42) {
      std::cout << "FAIL: flag " << Flag << " value " << Host << "\n";
      return 1;
    }
    CHECK(hipGraphExecDestroy(Exec));
  }

  hipGraphExec_t Exec;
  if (hipGraphInstantiateWithFlags(&Exec, Graph, 0x10) != hipErrorInvalidValue) {
    std::cout << "FAIL: undefined flag accepted\n";
    return 1;
  }

  CHECK(hipGraphDestroy(Graph));
  CHECK(hipFree(Dev));
  CHECK(hipStreamDestroy(Stream));
  std::cout << "PASSED\n";
  return 0;
}
