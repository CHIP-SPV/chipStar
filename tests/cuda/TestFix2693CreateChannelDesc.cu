// cudaCreateChannelDesc<T>() must report component sizes in bits.
// https://github.com/CHIP-SPV/chipStar/issues/2693
#include <cuda_runtime.h>
#include <cstdio>

__global__ void fetch(cudaTextureObject_t T, float *Out) {
  Out[threadIdx.x] = tex1Dfetch<float>(T, threadIdx.x);
}

static bool check(const char *Name, cudaChannelFormatDesc D, int X, int Y,
                  int Z, int W, cudaChannelFormatKind K) {
  if (D.x == X && D.y == Y && D.z == Z && D.w == W && D.f == K)
    return true;
  printf("FAIL: %s is {%d,%d,%d,%d,%d}, want {%d,%d,%d,%d,%d}\n", Name, D.x,
         D.y, D.z, D.w, D.f, X, Y, Z, W, K);
  return false;
}

int main() {
  bool Ok = true;
  Ok &= check("float", cudaCreateChannelDesc<float>(), 32, 0, 0, 0,
              cudaChannelFormatKindFloat);
  Ok &= check("float2", cudaCreateChannelDesc<float2>(), 32, 32, 0, 0,
              cudaChannelFormatKindFloat);
  Ok &= check("float4", cudaCreateChannelDesc<float4>(), 32, 32, 32, 32,
              cudaChannelFormatKindFloat);
  Ok &= check("int", cudaCreateChannelDesc<int>(), 32, 0, 0, 0,
              cudaChannelFormatKindSigned);
  Ok &= check("short", cudaCreateChannelDesc<short>(), 16, 0, 0, 0,
              cudaChannelFormatKindSigned);
  Ok &= check("unsigned char", cudaCreateChannelDesc<unsigned char>(), 8, 0, 0,
              0, cudaChannelFormatKindUnsigned);
  if (!Ok)
    return 1;

  cudaDeviceProp P;
  if (cudaGetDeviceProperties(&P, 0) != cudaSuccess) {
    printf("FAIL: cudaGetDeviceProperties\n");
    return 1;
  }
  if (P.maxTexture1DLinear == 0) {
    printf("HIP_SKIP_THIS_TEST: no texture support\n");
    return 0;
  }

  const int N = 8;
  float H[N], Got[N] = {};
  for (int I = 0; I < N; I++)
    H[I] = I + 0.5f;
  float *D, *DOut;
  cudaMalloc(&D, sizeof(H));
  cudaMalloc(&DOut, sizeof(H));
  cudaMemcpy(D, H, sizeof(H), cudaMemcpyHostToDevice);

  cudaResourceDesc Res = {};
  Res.resType = hipResourceTypeLinear;
  Res.res.linear.devPtr = D;
  Res.res.linear.desc = cudaCreateChannelDesc<float>();
  Res.res.linear.sizeInBytes = sizeof(H);
  cudaTextureDesc Tex = {};
  Tex.readMode = cudaReadModeElementType;
  cudaTextureObject_t T;
  if (cudaCreateTextureObject(&T, &Res, &Tex, nullptr) != cudaSuccess) {
    printf("FAIL: cudaCreateTextureObject\n");
    return 1;
  }
  fetch<<<1, N>>>(T, DOut);
  cudaMemcpy(Got, DOut, sizeof(H), cudaMemcpyDeviceToHost);
  for (int I = 0; I < N; I++)
    if (Got[I] != H[I]) {
      printf("FAIL: tex1Dfetch[%d] = %f, want %f\n", I, Got[I], H[I]);
      return 1;
    }
  printf("PASS\n");
  return 0;
}
