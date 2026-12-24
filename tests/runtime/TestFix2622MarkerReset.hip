// An exited thread's queued kernel must not wait on a marker that gets reset.
// https://github.com/CHIP-SPV/chipStar/issues/2622
#include <hip/hip_interop.h>
#include <hip/hip_runtime.h>
#include "ze_api.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <unistd.h>

static std::atomic<bool> Armed{false};
static std::atomic<ze_event_handle_t> Recorded{nullptr};
static std::atomic<bool> Violation{false};
static volatile int *OutPtr;

extern "C" ze_result_t zeCommandListAppendLaunchKernel(
    ze_command_list_handle_t L, ze_kernel_handle_t K,
    const ze_group_count_t *G, ze_event_handle_t Signal, uint32_t NumWait,
    ze_event_handle_t *Wait) {
  static auto Real = (decltype(&zeCommandListAppendLaunchKernel))dlsym(
      RTLD_NEXT, "zeCommandListAppendLaunchKernel");
  if (Armed.load() && NumWait > 0 && !Recorded.load()) {
    Recorded = Wait[0];
    Armed = false;
  }
  return Real(L, K, G, Signal, NumWait, Wait);
}

extern "C" ze_result_t zeEventHostReset(ze_event_handle_t E) {
  static auto Real =
      (decltype(&zeEventHostReset))dlsym(RTLD_NEXT, "zeEventHostReset");
  if (E && E == Recorded.load() && *OutPtr != 42)
    Violation = true;
  return Real(E);
}

// Emulate 8 compute queues so each stream gets its own, unordered, list.
static uint32_t RealQueues[64];

extern "C" ze_result_t zeDeviceGetCommandQueueGroupProperties(
    ze_device_handle_t D, uint32_t *Count,
    ze_command_queue_group_properties_t *P) {
  static auto Real = (decltype(&zeDeviceGetCommandQueueGroupProperties))dlsym(
      RTLD_NEXT, "zeDeviceGetCommandQueueGroupProperties");
  ze_result_t R = Real(D, Count, P);
  if (R == ZE_RESULT_SUCCESS && P)
    for (uint32_t I = 0; I < *Count && I < 64; ++I)
      if ((P[I].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) &&
          P[I].numQueues < 8) {
        RealQueues[I] = P[I].numQueues;
        P[I].numQueues = 8;
      }
  return R;
}

static ze_command_queue_desc_t mapQueue(const ze_command_queue_desc_t *D) {
  ze_command_queue_desc_t C = *D;
  if (C.ordinal < 64 && RealQueues[C.ordinal])
    C.index %= RealQueues[C.ordinal];
  return C;
}

extern "C" ze_result_t
zeCommandListCreateImmediate(ze_context_handle_t C, ze_device_handle_t D,
                             const ze_command_queue_desc_t *Desc,
                             ze_command_list_handle_t *L) {
  static auto Real = (decltype(&zeCommandListCreateImmediate))dlsym(
      RTLD_NEXT, "zeCommandListCreateImmediate");
  ze_command_queue_desc_t M = mapQueue(Desc);
  return Real(C, D, &M, L);
}

extern "C" ze_result_t zeCommandQueueCreate(ze_context_handle_t C,
                                            ze_device_handle_t D,
                                            const ze_command_queue_desc_t *Desc,
                                            ze_command_queue_handle_t *Q) {
  static auto Real = (decltype(&zeCommandQueueCreate))dlsym(
      RTLD_NEXT, "zeCommandQueueCreate");
  ze_command_queue_desc_t M = mapQueue(Desc);
  return Real(C, D, &M, Q);
}

__global__ void spin(volatile int *O, long long Iters, int Val) {
  unsigned X = 1;
  for (long long I = 0; I < Iters; ++I)
    X = X * 1664525u + 1013904223u;
  if (Val)
    *O = X == 0xdeadbeefu ? 0 : Val;
}

int main() {
  uintptr_t H[8] = {};
  int N = 0;
  (void)hipGetBackendNativeHandles(0, nullptr, &N);
  if (N < 4 || N > 8) {
    printf("HIP_SKIP_THIS_TEST: unexpected handle count %d\n", N);
    return CHIP_SKIP_TEST;
  }
  (void)hipGetBackendNativeHandles(0, H, nullptr);
  if (strcmp(reinterpret_cast<const char *>(H[0]), "level0") != 0) {
    printf("HIP_SKIP_THIS_TEST: not the level0 backend\n");
    return CHIP_SKIP_TEST;
  }

  int *Out = nullptr, *Dummy = nullptr;
  char *D1 = nullptr, *D2 = nullptr;
  hipStream_t S;
  if (hipHostMalloc(&Out, sizeof(int)) != hipSuccess ||
      hipHostMalloc(&Dummy, sizeof(int)) != hipSuccess ||
      hipMalloc(&D1, 64) != hipSuccess || hipMalloc(&D2, 64) != hipSuccess ||
      hipStreamCreate(&S) != hipSuccess) {
    printf("FAIL: setup\n");
    return 1;
  }
  OutPtr = Out;
  *Out = 0;

  // Warm up (JIT), then time a fixed loop to size the kernels for this GPU.
  spin<<<1, 1, 0, S>>>(Dummy, 1, 0);
  (void)hipStreamSynchronize(S);
  const long long N0 = 20000000;
  auto T = std::chrono::steady_clock::now();
  spin<<<1, 1, 0, S>>>(Dummy, N0, 0);
  (void)hipStreamSynchronize(S);
  double Sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - T)
                   .count();
  if (Sec < 1e-4)
    Sec = 1e-4;
  long long NullIters = (long long)(N0 * 0.2 / Sec);
  long long WorkIters = (long long)(N0 * 2.0 / Sec);

  spin<<<1, 1, 0, nullptr>>>(Dummy, NullIters, 0);
  std::thread([&] {
    Armed = true;
    spin<<<1, 1, 0, hipStreamPerThread>>>(Out, WorkIters, 42);
    Armed = false;
  }).join();

  ze_event_handle_t M = Recorded.load();
  if (!M) {
    printf("FAIL: the worker's kernel did not wait on the null stream\n");
    return 1;
  }
  auto Deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (zeEventQueryStatus(M) != ZE_RESULT_SUCCESS) {
    if (std::chrono::steady_clock::now() > Deadline) {
      printf("FAIL: the marker was never signalled\n");
      return 1;
    }
    usleep(1000);
  }

  bool TooShort = *static_cast<volatile int *>(Out) == 42;

  // Recycle internal events.
  for (int I = 0; I < 200; ++I)
    (void)hipMemcpyAsync(D2, D1, 8, hipMemcpyDeviceToDevice, S);
  (void)hipStreamSynchronize(S);
  (void)hipDeviceSynchronize();

  if (Violation.load()) {
    printf("FAIL: the marker was reset while the worker's kernel was pending\n");
    return 1;
  }
  if (TooShort) {
    printf("FAIL: the worker's kernel finished before the copies were "
           "started, so nothing was tested\n");
    return 1;
  }
  printf("PASS\n");
  return 0;
}
