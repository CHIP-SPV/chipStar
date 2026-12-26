// Stream capture on hipStreamPerThread segfaulted: the handle was not resolved.
// https://github.com/CHIP-SPV/chipStar/issues/2888
#include <hip/hip_runtime.h>
#include <cstdio>
#include <thread>

#define CHECK(Expr, Expected)                                                  \
  do {                                                                         \
    hipError_t Err = (Expr);                                                   \
    if (Err != (Expected)) {                                                   \
      printf("FAIL line %d: %s\n", __LINE__, hipGetErrorName(Err));            \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void addOne(int *Data, int N) {
  if (threadIdx.x < N)
    Data[threadIdx.x] += 1;
}

int main() {
  constexpr int N = 16;
  int *Dev, Host[N];
  hipGraph_t Graph;
  CHECK(hipMalloc(&Dev, sizeof(Host)), hipSuccess);
  CHECK(hipMemset(Dev, 0, sizeof(Host)), hipSuccess);

  CHECK(hipStreamBeginCapture(hipStreamPerThread, hipStreamCaptureModeGlobal),
        hipSuccess);
  CHECK(hipStreamBeginCapture(hipStreamPerThread, hipStreamCaptureModeGlobal),
        hipErrorIllegalState);
  (void)hipGetLastError(); // drop the error provoked above
  CHECK(hipMemsetD32Async(Dev, 1, N, hipStreamPerThread), hipSuccess);
  addOne<<<1, N, 0, hipStreamPerThread>>>(Dev, N);
  CHECK(hipGetLastError(), hipSuccess);

  // Another thread's per-thread stream is not the capturing one.
  hipError_t Other = hipSuccess;
  std::thread([&] {
    hipGraph_t G;
    Other = hipStreamEndCapture(hipStreamPerThread, &G);
  }).join();
  CHECK(Other, hipErrorIllegalState);

  CHECK(hipStreamEndCapture(hipStreamPerThread, &Graph), hipSuccess);
  CHECK(hipStreamSynchronize(hipStreamPerThread), hipSuccess);
  CHECK(hipMemcpy(Host, Dev, sizeof(Host), hipMemcpyDeviceToHost), hipSuccess);
  for (int V : Host)
    if (V != 0) {
      printf("FAIL: captured work ran before launch (%d)\n", V);
      return 1;
    }

  hipGraphExec_t Exec;
  CHECK(hipGraphInstantiate(&Exec, Graph, nullptr, nullptr, 0), hipSuccess);
  CHECK(hipGraphLaunch(Exec, hipStreamPerThread), hipSuccess);
  CHECK(hipStreamSynchronize(hipStreamPerThread), hipSuccess);
  CHECK(hipMemcpy(Host, Dev, sizeof(Host), hipMemcpyDeviceToHost), hipSuccess);
  for (int V : Host)
    if (V != 2) {
      printf("FAIL: graph result %d != 2\n", V);
      return 1;
    }

  for (hipStream_t S : {static_cast<hipStream_t>(nullptr), hipStreamLegacy}) {
    CHECK(hipStreamBeginCapture(S, hipStreamCaptureModeGlobal),
          hipErrorStreamCaptureUnsupported);
    CHECK(hipStreamEndCapture(S, &Graph), hipErrorIllegalState);
  }

  CHECK(hipGraphExecDestroy(Exec), hipSuccess);
  CHECK(hipFree(Dev), hipSuccess);
  printf("PASS\n");
  return 0;
}
