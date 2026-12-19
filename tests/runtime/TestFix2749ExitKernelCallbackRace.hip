// Reproduces https://github.com/CHIP-SPV/chipStar/issues/2749: a kernel
// callback delivered during exit freed USM inside the dying driver.
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <vector>

struct Foo {
  int Bar;
  int *Data;
};

__global__ void k(Foo Out, const Foo In) { *Out.Data = *In.Data + In.Bar; }

#define HIP_CHECK(X)                                                           \
  do {                                                                         \
    if ((X) != hipSuccess)                                                     \
      exit(2);                                                                 \
  } while (0)

static int child() {
  hipDeviceProp_t Prop;
  int Device;
  HIP_CHECK(hipGetDevice(&Device));
  HIP_CHECK(hipGetDeviceProperties(&Prop, Device));
  if (!Prop.canMapHostMemory)
    return CHIP_SKIP_TEST;
  int *H;
  HIP_CHECK(hipHostMalloc((void **)&H, sizeof(int), hipHostMallocMapped));
  k<<<1, 1>>>(Foo{0, H}, Foo{1, H});
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipHostFree(H));
  return 0;
}

// sh reports a signaled child as exit status 128+N.
static bool crashed(int St) {
  return WIFSIGNALED(St) || (WIFEXITED(St) && WEXITSTATUS(St) >= 128);
}

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "child")
    return child();

  const char *Be = getenv("CHIP_BE"), *Dt = getenv("CHIP_DEVICE_TYPE");
  if (!Be || std::string(Be) != "opencl" || (Dt && std::string(Dt) == "pocl")) {
    printf("HIP_SKIP_THIS_TEST: non-PoCL OpenCL backend only\n");
    return CHIP_SKIP_TEST;
  }
  const int Workers = 8, PerWorker = 50;
  const std::string Cmd = "'" + std::string(argv[0]) + "' child >/dev/null 2>&1";
  int Probe = system(Cmd.c_str());
  if (WIFEXITED(Probe) && WEXITSTATUS(Probe) == CHIP_SKIP_TEST) {
    printf("HIP_SKIP_THIS_TEST: Test requires canMapHostMemory == 1\n");
    return CHIP_SKIP_TEST;
  }
  if (Probe != 0) {
    printf("FAIL: probe child status %d\n", Probe);
    return 1;
  }
  std::atomic<int> Bad{0};
  std::vector<std::thread> Threads;
  for (int W = 0; W < Workers; W++)
    Threads.emplace_back([&] {
      for (int I = 0; I < PerWorker; I++) {
        int St = system(Cmd.c_str());
        if (crashed(St))
          Bad++;
      }
    });
  for (auto &T : Threads)
    T.join();

  if (Bad) {
    printf("FAIL: %d/%d children crashed\n", Bad.load(), Workers * PerWorker);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
