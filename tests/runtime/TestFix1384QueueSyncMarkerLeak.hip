// https://github.com/CHIP-SPV/chipStar/issues/1384: the cross-queue marker
// events created when the default stream and a blocking stream order against
// each other must be released. The executable overrides the OpenCL event
// calls to count the markers that still hold a reference.
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <map>
#include <mutex>

namespace {
std::mutex &Mtx() { static auto *M = new std::mutex; return *M; }
std::map<void *, int> &Refs() { static auto *R = new std::map<void *, int>; return *R; }
unsigned Observed;
} // namespace

extern "C" {
int clEnqueueMarkerWithWaitList(void *Q, unsigned N, const void *Wait,
                                void **Ev) {
  static auto Real = (int (*)(void *, unsigned, const void *, void **))dlsym(
      RTLD_NEXT, "clEnqueueMarkerWithWaitList");
  int Err = Real(Q, N, Wait, Ev);
  if (Err == 0 && Ev) {
    std::lock_guard<std::mutex> L(Mtx());
    Refs()[*Ev] = 1;
    ++Observed;
  }
  return Err;
}

int clRetainEvent(void *Ev) {
  static auto Real = (int (*)(void *))dlsym(RTLD_NEXT, "clRetainEvent");
  {
    std::lock_guard<std::mutex> L(Mtx());
    auto It = Refs().find(Ev);
    if (It != Refs().end())
      ++It->second;
  }
  return Real(Ev);
}

int clReleaseEvent(void *Ev) {
  static auto Real = (int (*)(void *))dlsym(RTLD_NEXT, "clReleaseEvent");
  {
    // Forget the handle before the real release: handles get recycled.
    std::lock_guard<std::mutex> L(Mtx());
    auto It = Refs().find(Ev);
    if (It != Refs().end() && --It->second == 0)
      Refs().erase(It);
  }
  return Real(Ev);
}
}

#define CHECK(X)                                                               \
  do {                                                                         \
    hipError_t E = (X);                                                        \
    if (E != hipSuccess) {                                                     \
      printf("FAIL: %s: %s\n", #X, hipGetErrorString(E));                      \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  const size_t N = 1024;
  char *A, *B;
  CHECK(hipMalloc(&A, N));
  CHECK(hipMalloc(&B, N));
  for (int I = 0; I < 100; ++I) {
    CHECK(hipMemsetAsync(A, I, N, nullptr));
    CHECK(hipMemcpyAsync(B, A, N, hipMemcpyDeviceToDevice, hipStreamPerThread));
  }
  CHECK(hipDeviceSynchronize());
  CHECK(hipStreamSynchronize(hipStreamPerThread));
  CHECK(hipFree(A));
  CHECK(hipFree(B));

  size_t Live;
  unsigned Seen;
  {
    std::lock_guard<std::mutex> L(Mtx());
    Live = Refs().size();
    Seen = Observed;
  }
  if (!Seen) {
    printf("SKIP: no cl_event markers observed, not the OpenCL backend\n");
    return 77; // CHIP_SKIP_TEST
  }
  // Each queue legitimately keeps its latest few markers.
  bool Ok = Live <= 8;
  printf("observed=%u live=%zu\n%s\n", Seen, Live, Ok ? "PASS" : "FAIL");
  return Ok ? 0 : 1;
}
