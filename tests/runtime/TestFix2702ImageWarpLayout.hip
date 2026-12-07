// Warps must be linear in the work-group when a kernel has an image argument
// but no global buffer argument (CHIP-SPV/chipStar#2702).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

constexpr int N = 64;

struct Par {
  int *First;
  float *Out;
  hipTextureObject_t T;
};

__device__ int DevFirst[N];
__device__ float DevOut[N];

// Lane 0 of the caller's warp, as a linear thread index.
__device__ int firstOfWarp(int T) { return __shfl(T, 0); }

// All pointers are inside a byval struct, next to the texture handle.
__global__ void inStruct(Par P) {
  int T = threadIdx.y * blockDim.x + threadIdx.x;
  P.First[T] = firstOfWarp(T);
  P.Out[T] = tex1Dfetch<float>(P.T, T);
}

// The only outputs are __device__ variables.
__global__ void deviceVarsOnly(hipTextureObject_t Tex) {
  int T = threadIdx.y * blockDim.x + threadIdx.x;
  DevFirst[T] = firstOfWarp(T);
  DevOut[T] = tex1Dfetch<float>(Tex, T);
}

#define CHECK(call)                                                            \
  do {                                                                         \
    hipError_t E = (call);                                                     \
    if (E != hipSuccess) {                                                     \
      printf("FAIL: %s at line %d\n", hipGetErrorString(E), __LINE__);         \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static int check(const char *Kernel, dim3 B, const int *H, int W) {
  for (int I = 0; I < N; I++)
    if (H[I] != W * (I / W)) {
      printf("FAIL: %s block %ux%u: thread %d reports warp start %d, want %d\n",
             Kernel, B.x, B.y, I, H[I], W * (I / W));
      return 1;
    }
  return 0;
}

int main() {
  hipDeviceProp_t Props;
  CHECK(hipGetDeviceProperties(&Props, 0));
  if (Props.maxTexture1DLinear == 0) {
    printf("HIP_SKIP_THIS_TEST: no texture support on %s\n", Props.name);
    return CHIP_SKIP_TEST;
  }
  int W = Props.warpSize;

  float HF[N] = {};
  int H[N];
  int *DFirst;
  float *DOut, *DSrc;
  CHECK(hipMalloc(&DFirst, sizeof(H)));
  CHECK(hipMalloc(&DOut, sizeof(HF)));
  CHECK(hipMalloc(&DSrc, sizeof(HF)));
  CHECK(hipMemcpy(DSrc, HF, sizeof(HF), hipMemcpyHostToDevice));

  hipResourceDesc Res;
  memset(&Res, 0, sizeof(Res));
  Res.resType = hipResourceTypeLinear;
  Res.res.linear.devPtr = DSrc;
  Res.res.linear.desc =
      hipCreateChannelDesc(32, 0, 0, 0, hipChannelFormatKindFloat);
  Res.res.linear.sizeInBytes = sizeof(HF);
  hipTextureDesc Tex;
  memset(&Tex, 0, sizeof(Tex));
  Tex.readMode = hipReadModeElementType;
  hipTextureObject_t Obj;
  CHECK(hipCreateTextureObject(&Obj, &Res, &Tex, nullptr));

  for (dim3 B : {dim3(8, 8), dim3(16, 4)}) {
    CHECK(hipMemset(DFirst, 0xff, sizeof(H)));
    inStruct<<<1, B>>>(Par{DFirst, DOut, Obj});
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(H, DFirst, sizeof(H), hipMemcpyDeviceToHost));
    if (check("inStruct", B, H, W))
      return 1;

    int Zero[N] = {};
    CHECK(hipMemcpyToSymbol(HIP_SYMBOL(DevFirst), Zero, sizeof(Zero)));
    deviceVarsOnly<<<1, B>>>(Obj);
    CHECK(hipGetLastError());
    CHECK(hipMemcpyFromSymbol(H, HIP_SYMBOL(DevFirst), sizeof(H)));
    if (check("deviceVarsOnly", B, H, W))
      return 1;
  }
  printf("PASSED\n");
  return 0;
}
