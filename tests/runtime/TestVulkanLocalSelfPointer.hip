// A local struct keeping a pointer to its own array, or to a by-value
// argument, next to an array indexed at run time (AMReX, SeisSol,
// chipStar#2864).
#include <hip/hip_runtime.h>
#include <cstdio>

struct Interp {
  float W[6];
  float *P;
  __device__ Interp(float X) : P(W) {
    int Lo = (int)X & 1;
    for (int D = 0; D < 3; D++) {
      P[2 * D + Lo] = X;
      P[2 * D + 1 - Lo] = 1 - X;
    }
  }
};

__global__ void self(float *O, int N) {
  Interp In(0.25f + threadIdx.x);
  float S = 0;
  for (int I = 0; I < N; I++)
    S += In.P[(I + threadIdx.x) % 6] * (I + 1);
  O[threadIdx.x] = S;
}

struct Args {
  float *Q;
  float T;
};
struct Ctx {
  const Args *A;
  float Buf[8];
};

__global__ void arg(const Args A) {
  Ctx C;
  C.A = &A;
  for (int I = 0; I < 8; I++)
    C.Buf[I] = A.Q[I];
  A.Q[8 + threadIdx.x] = C.Buf[threadIdx.x] + C.A->T;
}

int main() {
  float H[16] = {0, 1, 2, 3, 4, 5, 6, 7}, *D;
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess &&
            hipMemcpy(D, H, sizeof(H), hipMemcpyHostToDevice) == hipSuccess;
  arg<<<1, 8>>>(Args{D, 0.5f});
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < 8; I++)
    Ok = Ok && H[8 + I] == I + 0.5f;
  self<<<1, 8>>>(D, 6);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int T = 0; T < 8; T++) {
    float X = 0.25f + T, W[6], S = 0;
    int Lo = (int)X & 1;
    for (int J = 0; J < 3; J++) {
      W[2 * J + Lo] = X;
      W[2 * J + 1 - Lo] = 1 - X;
    }
    for (int I = 0; I < 6; I++)
      S += W[(I + T) % 6] * (I + 1);
    Ok = Ok && H[T] == S;
  }
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
