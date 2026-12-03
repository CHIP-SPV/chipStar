// Texture handles stored in fields of a byval struct kernel argument.
// https://github.com/CHIP-SPV/chipStar/issues/2567
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

constexpr int N = 16;

struct P {
  int Scale;
  hipTextureObject_t A;
  float *Out;
  hipTextureObject_t B;
};

// Two texture fields, several fetches each, and an unrolled loop sharing one handle load.
__global__ void byvalKernel(P p) {
  int i = threadIdx.x;
  float Acc = p.Scale * (tex1Dfetch<float>(p.A, i) + tex1Dfetch<float>(p.B, i));
#pragma unroll
  for (int j = 0; j < 4; j++)
    Acc += tex1Dfetch<float>(p.A, j) + 10 * tex1Dfetch<float>(p.B, j);
  p.Out[i] = Acc;
}

// Two byval structs among other arguments; the handles come from arguments 1 and 3.
__global__ void twoStructsKernel(float *Out, P p, int K, P q) {
  int i = threadIdx.x;
  Out[i] = tex1Dfetch<float>(p.A, i) + 100 * tex1Dfetch<float>(q.A, i) +
           10000 * tex1Dfetch<float>(q.B, i) + K * tex1Dfetch<float>(p.B, i);
}

// A direct texture argument before the struct shifts the struct's kernel argument index.
__global__ void mixedKernel(hipTextureObject_t D, P p, float *Out) {
  int i = threadIdx.x;
  Out[i] = tex1Dfetch<float>(D, i) + 100 * tex1Dfetch<float>(p.A, i) +
           10000 * tex1Dfetch<float>(p.B, i);
}

static bool makeTex(float *Dev, hipTextureObject_t &Obj) {
  hipResourceDesc Res;
  memset(&Res, 0, sizeof(Res));
  Res.resType = hipResourceTypeLinear;
  Res.res.linear.devPtr = Dev;
  Res.res.linear.desc =
      hipCreateChannelDesc(32, 0, 0, 0, hipChannelFormatKindFloat);
  Res.res.linear.sizeInBytes = N * sizeof(float);
  hipTextureDesc Tex;
  memset(&Tex, 0, sizeof(Tex));
  Tex.readMode = hipReadModeElementType;
  return hipCreateTextureObject(&Obj, &Res, &Tex, nullptr) == hipSuccess;
}

int main() {
  float HA[N], HB[N], HOut[N];
  for (int i = 0; i < N; i++) {
    HA[i] = i + 1;
    HB[i] = i + 1000;
  }
  float *DA, *DB, *DOut;
  (void)hipMalloc(&DA, sizeof(HA));
  (void)hipMalloc(&DB, sizeof(HB));
  (void)hipMalloc(&DOut, sizeof(HOut));
  (void)hipMemcpy(DA, HA, sizeof(HA), hipMemcpyHostToDevice);
  (void)hipMemcpy(DB, HB, sizeof(HB), hipMemcpyHostToDevice);

  hipTextureObject_t TA, TB;
  if (!makeTex(DA, TA) || !makeTex(DB, TB)) {
    printf("FAIL: hipCreateTextureObject\n");
    return 1;
  }

  P Args{3, TA, DOut, TB};
  (void)hipMemset(DOut, 0, sizeof(HOut));
  byvalKernel<<<1, N>>>(Args);
  if (hipMemcpy(HOut, DOut, sizeof(HOut), hipMemcpyDeviceToHost) != hipSuccess) {
    printf("FAIL: byvalKernel\n");
    return 1;
  }
  for (int i = 0; i < N; i++) {
    float Want = 3 * (HA[i] + HB[i]);
    for (int j = 0; j < 4; j++)
      Want += HA[j] + 10 * HB[j];
    if (HOut[i] != Want) {
      printf("FAIL: byvalKernel[%d] = %f, want %f\n", i, HOut[i], Want);
      return 1;
    }
  }

  P Q{0, TB, nullptr, TA};
  (void)hipMemset(DOut, 0, sizeof(HOut));
  twoStructsKernel<<<1, N>>>(DOut, Args, 7, Q);
  if (hipMemcpy(HOut, DOut, sizeof(HOut), hipMemcpyDeviceToHost) != hipSuccess) {
    printf("FAIL: twoStructsKernel\n");
    return 1;
  }
  for (int i = 0; i < N; i++) {
    float Want = HA[i] + 100 * HB[i] + 10000 * HA[i] + 7 * HB[i];
    if (HOut[i] != Want) {
      printf("FAIL: twoStructsKernel[%d] = %f, want %f\n", i, HOut[i], Want);
      return 1;
    }
  }
  (void)hipMemset(DOut, 0, sizeof(HOut));
  mixedKernel<<<1, N>>>(TB, Args, DOut);
  if (hipMemcpy(HOut, DOut, sizeof(HOut), hipMemcpyDeviceToHost) != hipSuccess) {
    printf("FAIL: mixedKernel\n");
    return 1;
  }
  for (int i = 0; i < N; i++) {
    float Want = HB[i] + 100 * HA[i] + 10000 * HB[i];
    if (HOut[i] != Want) {
      printf("FAIL: mixedKernel[%d] = %f, want %f\n", i, HOut[i], Want);
      return 1;
    }
  }
  printf("PASS\n");
  return 0;
}
