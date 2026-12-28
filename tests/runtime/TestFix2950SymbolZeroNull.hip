// A zero-byte symbol copy accepts a null host pointer (chipStar#2950).
#include <hip/hip_runtime.h>
#include <hip/spirv_spt.h>
#include <cstdio>

__constant__ float c[4];

#define CHECK(X)                                                               \
  do {                                                                         \
    hipError_t E = (X);                                                        \
    if (E != hipSuccess) {                                                     \
      printf("FAIL: %s returned %s at line %d\n", #X, hipGetErrorName(E),      \
             __LINE__);                                                        \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c), nullptr, 0, 0, hipMemcpyHostToDevice));
  CHECK(hipMemcpyFromSymbol(nullptr, HIP_SYMBOL(c), 0, 0,
                            hipMemcpyDeviceToHost));
  CHECK(hipMemcpyToSymbolAsync(HIP_SYMBOL(c), nullptr, 0, 0,
                               hipMemcpyHostToDevice, 0));
  CHECK(hipMemcpyFromSymbolAsync(nullptr, HIP_SYMBOL(c), 0, 0,
                                 hipMemcpyDeviceToHost, 0));
  CHECK(hipStreamSynchronize(0));
  CHECK(hipMemcpyToSymbol_spt(HIP_SYMBOL(c), nullptr, 0, 0,
                              hipMemcpyHostToDevice));
  CHECK(hipMemcpyFromSymbol_spt(nullptr, HIP_SYMBOL(c), 0, 0,
                                hipMemcpyDeviceToHost));

  hipStream_t S;
  hipGraph_t G;
  hipGraphExec_t Exec;
  CHECK(hipStreamCreate(&S));
  CHECK(hipStreamBeginCapture(S, hipStreamCaptureModeGlobal));
  CHECK(hipMemcpyToSymbolAsync(HIP_SYMBOL(c), nullptr, 0, 0,
                               hipMemcpyHostToDevice, S));
  CHECK(hipMemcpyFromSymbolAsync(nullptr, HIP_SYMBOL(c), 0, 0,
                                 hipMemcpyDeviceToHost, S));
  CHECK(hipStreamEndCapture(S, &G));
  CHECK(hipGraphInstantiate(&Exec, G, nullptr, nullptr, 0));
  CHECK(hipGraphLaunch(Exec, S));
  CHECK(hipStreamSynchronize(S));
  printf("PASS\n");
  return 0;
}
