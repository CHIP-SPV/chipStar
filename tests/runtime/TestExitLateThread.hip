// A thread's first HIP call after chipStar stopped must not fail while the process is still alive.
#include <hip/hip_runtime.h>
#include "CHIPDriver.hh"
#include <atomic>
#include <cstdio>
#include <thread>
#include <unistd.h>

static std::atomic<bool> Go{false};
static std::atomic<bool> Calling{false};

int main() {
  void *P;
  if (hipMalloc(&P, 4) != hipSuccess) {
    printf("FAILED: hipMalloc\n");
    return 1;
  }
  std::thread([] {
    while (!Go)
      usleep(1000);
    Calling = true;
    void *Q;
    hipError_t Err = hipMalloc(&Q, 4);
    printf("FAILED: the late call returned %d\n", Err);
    fflush(stdout);
    _exit(1);
  }).detach();

  // What the exit handler does, without depending on the order of exit handlers.
  CHIPUninitialize();
  Go = true;
  while (!Calling)
    usleep(1000);
  sleep(1);
  printf("PASSED\n");
  return 0;
}
