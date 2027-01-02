// hipEventQuery on a pending event must not log "CHIP error" (#2865).
#include <hip/hip_runtime.h>
#include <cstdio>

// A dependent chain, so the loop cannot be folded or vectorized away.
__global__ void spin(unsigned *Data, unsigned N) {
  unsigned X = *Data;
  for (unsigned I = 0; I < N; I++)
    X = X * X + I;
  *Data = X;
}

int main() {
  hipStream_t Stream;
  hipEvent_t Event;
  unsigned *Data;
  if (hipStreamCreate(&Stream) != hipSuccess ||
      hipEventCreate(&Event) != hipSuccess ||
      hipMalloc(&Data, sizeof(*Data)) != hipSuccess ||
      hipMemset(Data, 0, sizeof(*Data)) != hipSuccess) {
    printf("FAIL: setup\n");
    return 1;
  }
  spin<<<1, 1, 0, Stream>>>(Data, 1u << 24);
  if (hipEventRecord(Event, Stream) != hipSuccess) {
    printf("FAIL: record\n");
    return 1;
  }
  hipError_t Pending = hipEventQuery(Event);
  if (Pending == hipSuccess)
    printf("note: the event finished before the query, nothing checked\n");
  else if (Pending != hipErrorNotReady) {
    printf("FAIL: pending query returned %s\n", hipGetErrorName(Pending));
    return 1;
  }
  if (hipEventSynchronize(Event) != hipSuccess ||
      hipEventQuery(Event) != hipSuccess) {
    printf("FAIL: finished event\n");
    return 1;
  }
  hipFree(Data);
  hipEventDestroy(Event);
  hipStreamDestroy(Stream);
  printf("PASS\n");
  return 0;
}
