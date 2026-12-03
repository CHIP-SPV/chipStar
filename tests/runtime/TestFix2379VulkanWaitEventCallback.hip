// hipStreamWaitEvent must not wait on the host, with the API lock held, for an
// event recorded behind a pending stream callback.
// https://github.com/CHIP-SPV/chipStar/issues/2379
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <unistd.h>

static hipStream_t S, T;
static int *P, *Q;
static std::atomic<bool> Go{false}, CbDone{false}, Ok{true};

#define OK(x) do { if ((x) != hipSuccess) Ok = false; } while (0)

__global__ void Inc(int *A) { A[0] += 1; }
__global__ void Copy(int *Dst, const int *Src) { Dst[0] = Src[0]; }

static void Cb(hipStream_t, hipError_t, void *) {
  while (!Go)
    usleep(1000);
  usleep(200000); // main is in hipStreamWaitEvent by now
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S, P);
  CbDone = true;
}

int main() {
  alarm(60);
  hipEvent_t E;
  OK(hipStreamCreateWithFlags(&S, hipStreamNonBlocking));
  OK(hipStreamCreateWithFlags(&T, hipStreamNonBlocking));
  OK(hipEventCreate(&E));
  OK(hipMalloc(&P, 4));
  OK(hipMalloc(&Q, 4));
  OK(hipMemset(P, 0, 4));
  OK(hipMemset(Q, 0, 4));
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S, P); // P = 1
  OK(hipDeviceSynchronize());

  OK(hipStreamAddCallback(S, Cb, nullptr, 0));
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S, P); // P = 2, gated
  OK(hipEventRecord(E, S));
  Go = true;
  OK(hipStreamWaitEvent(T, E, 0));
  hipLaunchKernelGGL(Copy, dim3(1), dim3(1), 0, T, Q, P); // after E
  while (!CbDone)
    usleep(1000);
  OK(hipStreamSynchronize(T));
  OK(hipStreamSynchronize(S));

  int HQ = 0, HP = 0;
  OK(hipMemcpy(&HQ, Q, 4, hipMemcpyDeviceToHost));
  OK(hipMemcpy(&HP, P, 4, hipMemcpyDeviceToHost));
  // T's copy ran after the launch recorded before E; the callback's launch
  // comes later on S and may land on either side of it.
  bool Pass = Ok && HP == 3 && (HQ == 2 || HQ == 3);
  printf("P=%d Q=%d\n", HP, HQ);
  puts(Pass ? "PASS" : "FAIL");
  return !Pass;
}
