// Reproducer for https://github.com/CHIP-SPV/chipStar/issues/2263: exit must run pending stream callbacks.
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <dlfcn.h>
#include <unistd.h>

static std::atomic<bool> CallbackRan{false}, Hold{false};
static std::atomic<long long> ReleaseNs{LLONG_MAX};

static long long nowNs() {
  return std::chrono::steady_clock::now().time_since_epoch().count();
}

// Keeps the callback's marker unready until ReleaseNs.
extern "C" int vkGetFenceStatus(void *Dev, void *F) {
  static auto Real = (int (*)(void *, void *))dlsym(RTLD_NEXT, "vkGetFenceStatus");
  if (Hold && nowNs() < ReleaseNs)
    return 1; // VK_NOT_READY
  return Real(Dev, F);
}

// Runs after the atexit module destructor has stopped the backend.
__attribute__((destructor)) static void verdict() {
  printf(CallbackRan ? "PASS\n" : "FAIL: callback never ran\n");
  fflush(stdout);
  if (!CallbackRan)
    _exit(1);
}

__global__ void kernel() {}

static void CB(hipStream_t, hipError_t, void *) { CallbackRan = true; }

int main() {
  alarm(60);
  (void)hipFree(nullptr);
  hipStream_t S;
  (void)hipStreamCreate(&S);
  kernel<<<1, 1, 0, S>>>();
  Hold = true;
  (void)hipStreamAddCallback(S, CB, nullptr, 0);
  kernel<<<1, 1, 0, S>>>(); // Waits on the callback's timeline value.
  ReleaseNs = nowNs() + 1000000000LL;
  return 0;
}
