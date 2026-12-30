// A module over 1 MiB is pruned to each kernel's part before compiling it.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <utility>

template <int N> __global__ void grind(int *O) {
  unsigned V = O[threadIdx.x];
#pragma unroll
  for (int I = 0; I < 200; I++)
    V = (V * (N * 200 + I + 3)) ^ (V >> 5);
  O[threadIdx.x] = V;
}

__constant__ int Table[4] = {5, 6, 7, 8};

__global__ void shared(int *O) {
  extern __shared__ int S[];
  S[threadIdx.x] = threadIdx.x;
  __syncthreads();
  O[threadIdx.x] = S[blockDim.x - 1 - threadIdx.x] + Table[threadIdx.x % 4];
}

// Instantiates every kernel and launches one.
template <int N> static void launch(int Which, int *D) {
  if (N == Which)
    grind<N><<<1, 64>>>(D);
}
template <int... N>
static int run(std::integer_sequence<int, N...>, int *D) {
  (launch<N>(7, D), ...);
  return sizeof...(N);
}

int main() {
  int *D, H[64] = {};
  (void)hipMalloc(&D, sizeof H);
  (void)hipMemset(D, 0, sizeof H);
  int bad = run(std::make_integer_sequence<int, 400>(), D) != 400;
  shared<<<1, 64, 64 * sizeof(int)>>>(D);
  (void)hipMemcpy(H, D, sizeof H, hipMemcpyDeviceToHost);
  for (int i = 0; i < 64; i++)
    bad += H[i] != 63 - i + 5 + i % 4;
  bad += hipDeviceSynchronize() != hipSuccess;
  printf("%s\n", bad ? "FAIL" : "PASS");
  return bad != 0;
}
