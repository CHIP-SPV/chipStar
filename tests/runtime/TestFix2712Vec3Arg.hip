// A 3-component vector argument has the size of 4 components (chipStar#2712).
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <cstddef>
#include <vector>

typedef float V3 __attribute__((ext_vector_type(3)));

__global__ void k(float *Out, V3 V, int I) {
  Out[0] = V.x + 10 * V.y + 100 * V.z + 1000 * I;
}

static const char *Source = R"---(
typedef float V3 __attribute__((ext_vector_type(3)));
extern "C" __global__ void km(float *Out, V3 V, int I) {
  Out[0] = V.x + 10 * V.y + 100 * V.z + 1000 * I;
}
)---";

#define CHECK(X)                                                               \
  if ((X) != hipSuccess) {                                                     \
    printf("FAIL: %s at line %d\n", #X, __LINE__);                             \
    return 1;                                                                  \
  }

static int check(float *D, float Expected, const char *What) {
  float H = 0;
  CHECK(hipMemcpy(&H, D, sizeof(H), hipMemcpyDeviceToHost));
  CHECK(hipMemset(D, 0, sizeof(H)));
  if (H != Expected) {
    printf("FAIL: %s: expected %g, got %g\n", What, Expected, H);
    return 1;
  }
  return 0;
}

int main() {
  float *D;
  CHECK(hipMalloc(&D, sizeof(float)));
  CHECK(hipMemset(D, 0, sizeof(float)));
  V3 V = {1, 2, 3};
  int I = 4;
  float Expected = 1 + 20 + 300 + 4000;

  k<<<1, 1>>>(D, V, I);
  CHECK(hipDeviceSynchronize());
  if (check(D, Expected, "<<<>>>"))
    return 1;

  hiprtcProgram Prog;
  if (hiprtcCreateProgram(&Prog, Source, "v3.hip", 0, nullptr, nullptr) !=
          HIPRTC_SUCCESS ||
      hiprtcCompileProgram(Prog, 0, nullptr) != HIPRTC_SUCCESS) {
    printf("FAIL: hiprtc\n");
    return 1;
  }
  size_t CodeSize;
  hiprtcGetCodeSize(Prog, &CodeSize);
  std::vector<char> Code(CodeSize);
  hiprtcGetCode(Prog, Code.data());
  hipModule_t M;
  hipFunction_t F;
  CHECK(hipModuleLoadData(&M, Code.data()));
  CHECK(hipModuleGetFunction(&F, M, "km"));

  // Packed buffer: V3 is 16 bytes, so I is at offset 32.
  struct {
    float *D;
    V3 V;
    int I;
  } Packed = {D, V, I};
  static_assert(offsetof(decltype(Packed), I) == 32, "layout");
  size_t Size = sizeof(Packed);
  void *Extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &Packed,
                   HIP_LAUNCH_PARAM_BUFFER_SIZE, &Size, HIP_LAUNCH_PARAM_END};
  CHECK(hipModuleLaunchKernel(F, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, Extra));
  CHECK(hipDeviceSynchronize());
  if (check(D, Expected, "packed buffer"))
    return 1;

  printf("PASS\n");
  return 0;
}
