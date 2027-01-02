// Reproduces #2812: hipMemcpyPeer/hipMemcpyPeerAsync returned
// hipErrorNotSupported even when source and destination device are the same.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#define CHECK(X, Want)                                                         \
  do {                                                                         \
    hipError_t E = (X);                                                        \
    if (E != (Want)) {                                                         \
      printf("FAIL line %d: %s returned %d, expected %d\n", __LINE__, #X,      \
             (int)E, (int)(Want));                                             \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  constexpr int N = 256;
  constexpr size_t Bytes = N * sizeof(int);
  std::vector<int> Host(N), Back(N, 0);
  for (int I = 0; I < N; ++I)
    Host[I] = I * 3 + 1;

  int Dev = 0, Count = 0;
  CHECK(hipGetDevice(&Dev), hipSuccess);
  CHECK(hipGetDeviceCount(&Count), hipSuccess);

  int *Src = nullptr, *Dst = nullptr;
  CHECK(hipMalloc(&Src, Bytes), hipSuccess);
  CHECK(hipMalloc(&Dst, Bytes), hipSuccess);
  CHECK(hipMemcpy(Src, Host.data(), Bytes, hipMemcpyHostToDevice), hipSuccess);

  CHECK(hipMemcpyPeer(Dst, Dev, Src, Dev, Bytes), hipSuccess);
  CHECK(hipMemcpy(Back.data(), Dst, Bytes, hipMemcpyDeviceToHost), hipSuccess);
  if (Back != Host) {
    printf("FAIL: hipMemcpyPeer data mismatch\n");
    return 1;
  }

  CHECK(hipMemset(Dst, 0, Bytes), hipSuccess);
  hipStream_t S;
  CHECK(hipStreamCreate(&S), hipSuccess);
  CHECK(hipMemcpyPeerAsync(Dst, Dev, Src, Dev, Bytes, S), hipSuccess);
  CHECK(hipStreamSynchronize(S), hipSuccess);
  std::fill(Back.begin(), Back.end(), 0);
  CHECK(hipMemcpy(Back.data(), Dst, Bytes, hipMemcpyDeviceToHost), hipSuccess);
  if (Back != Host) {
    printf("FAIL: hipMemcpyPeerAsync data mismatch\n");
    return 1;
  }

  CHECK(hipMemcpyPeer(Dst, Count, Src, Dev, Bytes), hipErrorInvalidDevice);
  CHECK(hipMemcpyPeer(Dst, Dev, Src, Count, Bytes), hipErrorInvalidDevice);
  CHECK(hipMemcpyPeerAsync(Dst, -1, Src, Dev, Bytes, S), hipErrorInvalidDevice);

  if (Count > 1) // same-device copy on a non-current device is unsupported
    CHECK(hipMemcpyPeer(Dst, (Dev + 1) % Count, Src, (Dev + 1) % Count, Bytes),
          hipErrorNotSupported);

  CHECK(hipStreamDestroy(S), hipSuccess);
  CHECK(hipFree(Src), hipSuccess);
  CHECK(hipFree(Dst), hipSuccess);
  printf("PASS\n");
  return 0;
}
