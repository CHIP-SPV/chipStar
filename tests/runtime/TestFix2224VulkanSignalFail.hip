// Reproducer for https://github.com/CHIP-SPV/chipStar/issues/2224: a failed
// vkSignalSemaphore after a stream callback must not terminate the process or
// hang hipStreamSynchronize. Fails the signal through an interposer.
#include <hip/hip_runtime.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <dlfcn.h>
#include <unistd.h>

static std::atomic<bool> Fail{false};
static std::atomic<int> Hits{0};
static std::atomic<bool> Ran{false};

extern "C" int vkSignalSemaphore(void *Dev, const void *Info) {
  static auto Real =
      (int (*)(void *, const void *))dlsym(RTLD_NEXT, "vkSignalSemaphore");
  if (Fail) {
    Hits++;
    return -1; // VK_ERROR_OUT_OF_HOST_MEMORY
  }
  return Real(Dev, Info);
}

static void callback(hipStream_t, hipError_t, void *) { Ran = true; }

static void onAlarm(int) {
  const char Msg[] = "FAIL: hung after a failed signal\n";
  (void)!write(1, Msg, sizeof(Msg) - 1);
  _exit(1);
}

#define EXPECT(C, What)                                                        \
  if (!(C)) {                                                                  \
    printf("FAIL: %s\n", What);                                                \
    return 1;                                                                  \
  }

int main() {
  hipStream_t S;
  EXPECT(hipStreamCreate(&S) == hipSuccess, "hipStreamCreate");
  signal(SIGALRM, onAlarm);
  alarm(60);

  Fail = true;
  EXPECT(hipStreamAddCallback(S, callback, nullptr, 0) == hipSuccess,
         "hipStreamAddCallback");
  hipError_t Err = hipStreamSynchronize(S);
  if (!Hits) {
    printf("HIP_SKIP_THIS_TEST: no vkSignalSemaphore was seen\n");
    return CHIP_SKIP_TEST;
  }
  EXPECT(Ran, "callback did not run");
  EXPECT(Err == hipErrorUnknown, "synchronize with the signal failing");
  (void)hipGetLastError();

  // A copy on the default stream waits for S and must not hang.
  Fail = false;
  char In[16] = {1}, *D;
  EXPECT(hipMalloc(&D, sizeof(In)) == hipSuccess, "hipMalloc");
  EXPECT(hipMemcpy(D, In, sizeof(In), hipMemcpyHostToDevice) == hipSuccess,
         "copy after recovery");
  EXPECT(hipStreamSynchronize(S) == hipSuccess, "synchronize after recovery");
  EXPECT(hipStreamDestroy(S) == hipSuccess, "hipStreamDestroy");
  printf("PASS\n");
  return 0;
}
