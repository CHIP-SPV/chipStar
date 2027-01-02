// Exercise grids above 65536 where supported and check each reported limit.
#include "chipStarConfig.hh"
#include <hip/hip_interop.h>
#include <hip/hip_runtime.h>
#ifdef HAVE_LEVEL0
#include <ze_api.h>
#endif
#ifdef HAVE_VULKAN
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void mark(int *Out, int D) {
  unsigned X = blockIdx.x, Y = blockIdx.y, Z = blockIdx.z;
  unsigned I = D == 0 ? X : D == 1 ? Y : Z;
  if (I == X + Y + Z)
    Out[I] = D + 1;
}

#define CHECK(Call)                                                            \
  do {                                                                         \
    auto Error = (Call);                                                       \
    if (Error != hipSuccess) {                                                 \
      std::printf("FAIL: %s returned %d\n", #Call, int(Error));                \
      return 1;                                                                \
    }                                                                          \
  } while (false)

int main() {
  int Device, Count;
  hipDeviceProp_t Props;
  CHECK(hipGetDevice(&Device));
  CHECK(hipGetDeviceProperties(&Props, Device));
  CHECK(hipGetBackendNativeHandles(0, nullptr, &Count));
  if (Count < 3) {
    std::printf("FAIL: only %d native handles\n", Count);
    return 1;
  }
  std::vector<uintptr_t> Handles(Count);
  CHECK(hipGetBackendNativeHandles(0, Handles.data(), nullptr));
  if (!Handles[0] || !Handles[2]) {
    std::printf("FAIL: missing backend or device handle\n");
    return 1;
  }

  auto Backend = reinterpret_cast<const char *>(Handles[0]);
  std::array<unsigned, 3> Limits;
  if (std::strcmp(Backend, "opencl") == 0) {
    Limits.fill(INT_MAX);
#ifdef HAVE_LEVEL0
  } else if (std::strcmp(Backend, "level0") == 0) {
    ze_device_compute_properties_t P = {};
    P.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
    auto Dev = reinterpret_cast<ze_device_handle_t>(Handles[2]);
    if (zeDeviceGetComputeProperties(Dev, &P) != ZE_RESULT_SUCCESS) {
      std::printf("FAIL: level0 zeDeviceGetComputeProperties\n");
      return 1;
    }
    Limits = {P.maxGroupCountX, P.maxGroupCountY, P.maxGroupCountZ};
#endif
#ifdef HAVE_VULKAN
  } else if (std::strcmp(Backend, "vulkan") == 0) {
    VkPhysicalDeviceProperties P = {};
    auto Dev = reinterpret_cast<VkPhysicalDevice>(Handles[2]);
    vkGetPhysicalDeviceProperties(Dev, &P);
    std::copy_n(P.limits.maxComputeWorkGroupCount, 3, Limits.begin());
#endif
  } else {
    std::printf("FAIL: unknown backend %s\n", Backend);
    return 1;
  }

  constexpr unsigned N = 70000;
  int *Out = nullptr;
  CHECK(hipMalloc(&Out, N * sizeof(int)));
  std::vector<int> Host(N);
  bool Failed = false;
  for (int D = 0; D < 3; ++D) {
    unsigned G[3] = {1, 1, 1};
    G[D] = std::min(N, Limits[D]);
    int Expected = static_cast<int>(std::min<unsigned>(INT_MAX, Limits[D]));
    std::printf("%s %c blocks=%u maxGridSize=%d expected=%d\n", Backend,
                "XYZ"[D], G[D], Props.maxGridSize[D], Expected);
    std::fflush(stdout);
    if (!G[D]) {
      std::printf("FAIL: zero native limit\n");
      return 1;
    }
    size_t Bytes = G[D] * sizeof(int);
    CHECK(hipMemset(Out, 0, Bytes));
    hipLaunchKernelGGL(mark, dim3(G[0], G[1], G[2]), dim3(1), 0, 0, Out, D);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(Host.data(), Out, Bytes, hipMemcpyDeviceToHost));
    for (unsigned I = 0; I < G[D]; ++I)
      if (Host[I] != D + 1) {
        std::printf("FAIL: missing or incorrect marker at block %u\n", I);
        return 1;
      }
    if (Props.maxGridSize[D] < static_cast<int>(G[D])) {
      std::printf("FAIL: reported limit below executed grid\n");
      Failed = true;
    } else if (Props.maxGridSize[D] != Expected) {
      std::printf("FAIL: incorrect reported limit\n");
      Failed = true;
    }
  }
  CHECK(hipFree(Out));
  if (Failed)
    return 1;
  std::printf("PASS\n");
  return 0;
}
