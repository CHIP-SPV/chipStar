// hipFree from a static destructor after the main thread used hipStreamPerThread.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

struct HipFreeAtExit {
  int *Ptr;
  ~HipFreeAtExit() {
    if (hipMemsetAsync(Ptr, 7, sizeof(int), hipStreamPerThread) != hipSuccess ||
        hipStreamSynchronize(hipStreamPerThread) != hipSuccess ||
        hipFree(Ptr) != hipSuccess)
      _Exit(1);
    puts("PASS");
    fflush(stdout);
  }
};

int main() {
  int *P;
  if (hipMalloc((void **)&P, sizeof(int)) != hipSuccess)
    return 1;
  static HipFreeAtExit Exit{P};
  if (hipMemsetAsync(P, 7, sizeof(int), hipStreamPerThread) != hipSuccess ||
      hipStreamSynchronize(hipStreamPerThread) != hipSuccess)
    _Exit(1);
  return 0;
}
