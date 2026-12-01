// Shared pointer slots: one set from a kernel argument, one chosen between two
// shared arrays. Vulkan memory cannot hold pointers.
#include <hip/hip_runtime.h>

#include <cstdio>

constexpr int N = 64;

__global__ void slots(int *Data, int *Out) {
  __shared__ int *Row;
  __shared__ int *Cur, *Next;
  __shared__ int A[N], B[N];
  if (threadIdx.x == 0)
    Row = Data + blockIdx.x * N;
  __syncthreads();
  A[threadIdx.x] = B[threadIdx.x] = Row[threadIdx.x];
  for (int Step = 0; Step < 3; ++Step) {
    __syncthreads();
    if (threadIdx.x == 0) {
      Cur = (Step ^ blockIdx.x) & 1 ? B : A;
      Next = (Step ^ blockIdx.x) & 1 ? A : B;
    }
    __syncthreads();
    Next[threadIdx.x] = Cur[threadIdx.x] + Cur[(threadIdx.x + 1) % N];
  }
  __syncthreads();
  Out[blockIdx.x * N + threadIdx.x] = (blockIdx.x & 1 ? A : B)[threadIdx.x];
}

// The slot is declared right before the arrays it chooses between.
__global__ void choose(int *Out) {
  __shared__ int *P;
  __shared__ int A[N], B[N];
  A[threadIdx.x] = 1;
  B[threadIdx.x] = 2;
  if (threadIdx.x == 0)
    P = blockIdx.x & 1 ? A : B;
  __syncthreads();
  Out[blockIdx.x * N + threadIdx.x] = P[threadIdx.x];
}

int main() {
  constexpr int Blocks = 3;
  int H[Blocks * N], R[Blocks * N] = {};
  for (int I = 0; I < Blocks * N; ++I)
    H[I] = I;
  int *Data, *Out;
  if (hipMalloc(&Data, sizeof(H)) != hipSuccess ||
      hipMalloc(&Out, sizeof(H)) != hipSuccess ||
      hipMemcpy(Data, H, sizeof(H), hipMemcpyHostToDevice) != hipSuccess)
    return 1;
  slots<<<Blocks, N>>>(Data, Out);
  if (hipMemcpy(R, Out, sizeof(R), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  int C[Blocks * N] = {};
  choose<<<Blocks, N>>>(Out);
  if (hipMemcpy(C, Out, sizeof(C), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  hipFree(Data);
  hipFree(Out);
  int Bad = 0;
  for (int I = 0; I < Blocks * N; ++I)
    Bad += C[I] != (I / N & 1 ? 1 : 2);
  for (int Blk = 0; Blk < Blocks; ++Blk) {
    int Cur[N], Next[N];
    for (int I = 0; I < N; ++I)
      Cur[I] = H[Blk * N + I];
    for (int Step = 0; Step < 3; ++Step) {
      for (int I = 0; I < N; ++I)
        Next[I] = Cur[I] + Cur[(I + 1) % N];
      for (int I = 0; I < N; ++I)
        Cur[I] = Next[I];
    }
    for (int I = 0; I < N; ++I)
      Bad += R[Blk * N + I] != Cur[I];
  }
  printf(Bad ? "FAILED: %d mismatches\n" : "PASSED\n", Bad);
  return Bad != 0;
}
