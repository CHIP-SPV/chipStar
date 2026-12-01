// Large private arrays with data-dependent indices, which the Vulkan backend
// moves into a hidden buffer, next to a small one it leaves alone.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

constexpr unsigned N = 2048;

__global__ void big(const unsigned *K, unsigned *Out) {
  unsigned A[N];
  unsigned char B[N];
  unsigned T = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned Kt = K[T] | 1;
  for (unsigned I = 0; I < N; ++I) {
    unsigned J = (I * Kt) & (N - 1);
    A[J] = I + T;
    B[J] = (unsigned char)(I ^ T);
  }
  unsigned S = 0;
  for (unsigned I = 0; I < 64; ++I) {
    unsigned J = (I * Kt * 3 + T) & (N - 1);
    S = S * 31 + A[J] + B[(J + 1) & (N - 1)];
  }
  Out[T] = S;
}

__global__ void small(const unsigned *K, float *Out) {
  float S[16];
  unsigned T = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned I = 0; I < 16; ++I)
    S[I] = I * 0.5f;
  Out[T] = S[K[T] & 15] + S[(K[T] >> 4) & 15];
}

static unsigned expectBig(unsigned T, unsigned K) {
  std::vector<unsigned> A(N);
  std::vector<unsigned char> B(N);
  unsigned Kt = K | 1;
  for (unsigned I = 0; I < N; ++I) {
    unsigned J = (I * Kt) & (N - 1);
    A[J] = I + T;
    B[J] = (unsigned char)(I ^ T);
  }
  unsigned S = 0;
  for (unsigned I = 0; I < 64; ++I) {
    unsigned J = (I * Kt * 3 + T) & (N - 1);
    S = S * 31 + A[J] + B[(J + 1) & (N - 1)];
  }
  return S;
}

int main() {
  constexpr unsigned Blocks = 12, Threads = 96, Total = Blocks * Threads;
  std::vector<unsigned> K(Total), R(Total);
  std::vector<float> F(Total);
  for (unsigned I = 0; I < Total; ++I)
    K[I] = I * 2654435761u + 12345;
  unsigned *DK, *DR;
  float *DF;
  if (hipMalloc(&DK, Total * 4) != hipSuccess ||
      hipMalloc(&DR, Total * 4) != hipSuccess ||
      hipMalloc(&DF, Total * 4) != hipSuccess ||
      hipMemcpy(DK, K.data(), Total * 4, hipMemcpyHostToDevice) != hipSuccess)
    return 1;
  big<<<Blocks, Threads>>>(DK, DR);
  small<<<Blocks, Threads>>>(DK, DF);
  if (hipMemcpy(R.data(), DR, Total * 4, hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(F.data(), DF, Total * 4, hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  unsigned Bad = 0;
  for (unsigned I = 0; I < Total; ++I) {
    float E = (K[I] & 15) * 0.5f + ((K[I] >> 4) & 15) * 0.5f;
    if (R[I] != expectBig(I, K[I]) || F[I] != E) {
      if (Bad++ < 5)
        printf("mismatch at %u: %u vs %u, %g vs %g\n", I, R[I],
               expectBig(I, K[I]), F[I], E);
    }
  }
  hipFree(DK);
  hipFree(DR);
  hipFree(DF);
  printf(Bad ? "FAILED\n" : "PASSED\n");
  return Bad != 0;
}
