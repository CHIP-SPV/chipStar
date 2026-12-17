// A kernel whose threads each keep a 32 KB private array, launched with more
// threads than the Vulkan backend gives such arrays room for in one submit.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

constexpr unsigned N = 32768;

__global__ void k(const unsigned *K, unsigned *Out) {
  unsigned char A[N];
  unsigned T =
      (blockIdx.x + gridDim.x * blockIdx.y) * blockDim.x + threadIdx.x;
  unsigned Kt = K[T] | 1;
  for (unsigned I = 0; I < N; ++I)
    A[(I * Kt) & (N - 1)] = (unsigned char)(I + T);
  unsigned S = 0;
  for (unsigned I = 0; I < 64; ++I)
    S = S * 31 + A[(I * Kt * 3 + T) & (N - 1)];
  Out[T] = S;
}

int main() {
  constexpr unsigned GX = 24, GY = 3, Threads = 256, Total = GX * GY * Threads;
  std::vector<unsigned> K(Total), R(Total);
  for (unsigned I = 0; I < Total; ++I)
    K[I] = I * 2654435761u + 12345;
  unsigned *DK, *DR;
  if (hipMalloc(&DK, Total * sizeof(unsigned)) != hipSuccess ||
      hipMalloc(&DR, Total * sizeof(unsigned)) != hipSuccess)
    return 1;
  hipMemcpy(DK, K.data(), Total * sizeof(unsigned), hipMemcpyHostToDevice);
  k<<<dim3(GX, GY), Threads>>>(DK, DR);
  hipMemcpy(R.data(), DR, Total * sizeof(unsigned), hipMemcpyDeviceToHost);
  unsigned Bad = 0;
  std::vector<unsigned char> A(N);
  for (unsigned T = 0; T < Total; ++T) {
    unsigned Kt = K[T] | 1;
    for (unsigned I = 0; I < N; ++I)
      A[(I * Kt) & (N - 1)] = (unsigned char)(I + T);
    unsigned S = 0;
    for (unsigned I = 0; I < 64; ++I)
      S = S * 31 + A[(I * Kt * 3 + T) & (N - 1)];
    Bad += R[T] != S;
  }
  hipFree(DK);
  hipFree(DR);
  printf("%u of %u wrong\n%s\n", Bad, Total, Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
