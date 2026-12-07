// A stream callback may destroy its own stream, or another stream while work
// queued behind the callback is pending.
// https://github.com/CHIP-SPV/chipStar/issues/2286
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <unistd.h>

static std::atomic<int> Done{0};
static std::atomic<bool> Ok{true};

#define OK(x) do { if ((x) != hipSuccess) Ok = false; } while (0)

__global__ void Inc(int *A) { A[0] += 1; }
// Long enough that the callback behind it is still pending.
__global__ void Spin(unsigned *A) {
  unsigned X = A[threadIdx.x];
  for (unsigned I = 0; I < 20000000u; ++I)
    X = X * 1664525u + 1013904223u;
  A[threadIdx.x] = X;
}

static void Count(hipStream_t, hipError_t, void *) { Done++; }

static void Destroy(hipStream_t, hipError_t, void *Arg) {
  OK(hipStreamDestroy(static_cast<hipStream_t>(Arg)));
  Done++;
}

int main() {
  alarm(60);
  hipStream_t S1, S2, S3, S4;
  int *P;
  unsigned *Q;
  OK(hipStreamCreate(&S1));
  OK(hipStreamCreate(&S2));
  OK(hipStreamCreate(&S3));
  OK(hipStreamCreate(&S4));
  OK(hipMalloc(&P, 4));
  OK(hipMemset(P, 0, 4));
  OK(hipMalloc(&Q, 4 * 64));
  OK(hipMemset(Q, 0, 4 * 64));

  // Destroys S2 with a launch on S1 queued behind the callback.
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S1, P);
  OK(hipStreamAddCallback(S1, Destroy, S2, 0));
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S1, P);
  while (Done < 1)
    usleep(1000);
  OK(hipStreamSynchronize(S1));

  // Destroys its own stream.
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S3, P);
  OK(hipStreamAddCallback(S3, Destroy, S3, 0));
  while (Done < 2)
    usleep(1000);
  OK(hipDeviceSynchronize());

  // Destroys S4, which has a callback and a launch of its own pending.
  hipLaunchKernelGGL(Spin, dim3(1), dim3(64), 0, S4, Q);
  OK(hipStreamAddCallback(S4, Count, nullptr, 0));
  hipLaunchKernelGGL(Inc, dim3(1), dim3(1), 0, S4, P);
  OK(hipStreamAddCallback(S1, Destroy, S4, 0));
  while (Done < 4)
    usleep(1000);
  OK(hipDeviceSynchronize());

  int H = 0;
  OK(hipMemcpy(&H, P, 4, hipMemcpyDeviceToHost));
  bool Pass = Ok && H == 4;
  printf("P=%d\n", H);
  puts(Pass ? "PASS" : "FAIL");
  return !Pass;
}
