// CUDA warp reduce functions __reduce_{add,min,max,and,or,xor}_sync
// (CHIP-SPV/chipStar#2798), per warp of min(warpSize, 32) lanes, for the full
// mask and for disjoint low/high half masks.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK(call)                                                            \
  do {                                                                         \
    hipError_t E = (call);                                                     \
    if (E != hipSuccess) {                                                     \
      printf("FAIL: %s at %s:%d\n", hipGetErrorString(E), __FILE__, __LINE__); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

constexpr int N = 64;
constexpr int NumRes = 10;

__host__ __device__ int ival(int Tid) { return (Tid % 32) * 3 - 50 + Tid / 32; }
__host__ __device__ unsigned uval(int Tid) {
  return 0x9e3779b1u * (unsigned)(Tid + 1);
}
// Zero bits at a few lanes so the AND is not all zeros.
__host__ __device__ unsigned aval(int Tid) {
  return (Tid % 7 == 3) ? ~(1u << (Tid % 32)) : ~0u;
}

// One instantiation per part: PoCL's barrier tail replication is exponential in
// the number of shuffle loops per kernel.
template <int Part> __global__ void kernel(unsigned *Out) {
  int Tid = threadIdx.x;
  int I = ival(Tid);
  unsigned U = uval(Tid), A = aval(Tid);
  int G = warpSize < 32 ? warpSize : 32;
  unsigned Full = G == 32 ? ~0u : (1u << G) - 1;
  unsigned Low = (1u << (G / 2)) - 1;
  unsigned M = Full;
  unsigned *R = Out + Tid * NumRes;
  if constexpr (Part == 0) {
    R[0] = __reduce_add_sync(M, U);
    R[1] = (unsigned)__reduce_add_sync(M, I);
    R[2] = __reduce_min_sync(M, U);
    R[3] = (unsigned)__reduce_min_sync(M, I);
  } else if constexpr (Part == 1) {
    R[4] = __reduce_max_sync(M, U);
    R[5] = (unsigned)__reduce_max_sync(M, I);
    R[6] = __reduce_and_sync(M, A);
    R[7] = __reduce_or_sync(M, U);
  } else {
    R[8] = __reduce_xor_sync(M, U);
    R[9] = __reduce_add_sync(Tid % G < G / 2 ? Low : Full ^ Low, U);
  }
}

int main() {
  unsigned *D;
  CHECK(hipMalloc(&D, N * NumRes * sizeof(unsigned)));
  hipLaunchKernelGGL(kernel<0>, dim3(1), dim3(N), 0, 0, D);
  hipLaunchKernelGGL(kernel<1>, dim3(1), dim3(N), 0, 0, D);
  hipLaunchKernelGGL(kernel<2>, dim3(1), dim3(N), 0, 0, D);
  unsigned H[N * NumRes];
  CHECK(hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost));
  hipDeviceProp_t P;
  CHECK(hipGetDeviceProperties(&P, 0));
  int G = P.warpSize < 32 ? P.warpSize : 32;
  int Bad = 0;
  for (int W = 0; W < N / G; W++) {
    unsigned E[NumRes] = {0, 0, ~0u, 0, 0, 0, ~0u, 0, 0, 0};
    int EI[3] = {0, 0x7fffffff, (int)0x80000000};
    unsigned EH[2] = {0, 0};
    for (int L = 0; L < G; L++) {
      int T = W * G + L;
      unsigned U = uval(T);
      E[0] += U;
      EI[0] += ival(T);
      E[2] = U < E[2] ? U : E[2];
      EI[1] = ival(T) < EI[1] ? ival(T) : EI[1];
      E[4] = U > E[4] ? U : E[4];
      EI[2] = ival(T) > EI[2] ? ival(T) : EI[2];
      E[6] &= aval(T);
      E[7] |= U;
      E[8] ^= U;
      EH[L < G / 2 ? 0 : 1] += U;
    }
    E[1] = (unsigned)EI[0];
    E[3] = (unsigned)EI[1];
    E[5] = (unsigned)EI[2];
    for (int L = 0; L < G; L++) {
      E[9] = EH[L < G / 2 ? 0 : 1];
      for (int K = 0; K < NumRes; K++) {
        unsigned Got = H[(W * G + L) * NumRes + K];
        if (Got != E[K]) {
          if (Bad++ < 20)
            printf("MISMATCH warp %d lane %d op %d: got %u expected %u\n", W, L,
                   K, Got, E[K]);
        }
      }
    }
  }
  if (!Bad)
    printf("PASS\n");
  return Bad ? 1 : 0;
}
