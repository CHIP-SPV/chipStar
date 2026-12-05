// Reproduces https://github.com/CHIP-SPV/chipStar/issues/2699: erfinvf, erfcinvf and normcdfinvf need fp64.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>

#define CHECK(X)                                                               \
  if ((X) != hipSuccess) {                                                     \
    printf("FAILED: %s\n", #X);                                                \
    return 1;                                                                  \
  }

constexpr int N = 3;
const float InErfinv[N] = {0.5f, -0.9f, 0.999f};
const float ExpErfinv[N] = {0.476936276f, -1.16308715f, 2.32675377f};
// Covers the three branches of erfcinvf.
const float InErfcinv[N] = {0.1f, 1e-3f, 1e-4f};
const float ExpErfcinv[N] = {1.16308715f, 2.32675377f, 2.75106391f};
const float InNormcdfinv[N] = {0.975f, 0.001f, 0.5f};
const float ExpNormcdfinv[N] = {1.95996398f, -3.09023231f, 0.0f};

__global__ void run(const float *A, const float *B, const float *C,
                    float *Out) {
  for (int I = 0; I < N; ++I) {
    Out[I] = erfinvf(A[I]);
    Out[N + I] = erfcinvf(B[I]);
    Out[2 * N + I] = normcdfinvf(C[I]);
  }
}

int main() {
  float *DevA, *DevB, *DevC, *DevOut;
  CHECK(hipMalloc(&DevA, sizeof(InErfinv)));
  CHECK(hipMalloc(&DevB, sizeof(InErfcinv)));
  CHECK(hipMalloc(&DevC, sizeof(InNormcdfinv)));
  CHECK(hipMalloc(&DevOut, 3 * N * sizeof(float)));
  CHECK(hipMemcpy(DevA, InErfinv, sizeof(InErfinv), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(DevB, InErfcinv, sizeof(InErfcinv), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(DevC, InNormcdfinv, sizeof(InNormcdfinv),
                  hipMemcpyHostToDevice));
  hipLaunchKernelGGL(run, dim3(1), dim3(1), 0, 0, DevA, DevB, DevC, DevOut);
  CHECK(hipGetLastError());
  float Out[3 * N];
  CHECK(hipMemcpy(Out, DevOut, sizeof(Out), hipMemcpyDeviceToHost));

  const float *In[3] = {InErfinv, InErfcinv, InNormcdfinv};
  const float *Exp[3] = {ExpErfinv, ExpErfcinv, ExpNormcdfinv};
  const char *Name[3] = {"erfinvf", "erfcinvf", "normcdfinvf"};
  int Errors = 0;
  for (int F = 0; F < 3; ++F)
    for (int I = 0; I < N; ++I) {
      float Got = Out[F * N + I], Want = Exp[F][I];
      if (!(std::fabs(Got - Want) <= 1e-5f * std::fmax(1.0f, std::fabs(Want)))) {
        printf("%s(%g) = %.9g, expected %.9g\n", Name[F], In[F][I], Got, Want);
        ++Errors;
      }
    }
  printf(Errors ? "FAILED\n" : "PASSED\n");
  return Errors != 0;
}
