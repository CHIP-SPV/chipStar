// https://github.com/CHIP-SPV/chipStar/issues/2797: the block-scope atomics
// atomic{Add,Sub,Exch,Min,Max,CAS,And,Or,Xor}_block must exist.
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr int N = 32;

__global__ void k(int *I, unsigned *U, float *F, int *Out) {
  int T = threadIdx.x;
  atomicAdd_block(&I[0], 1);
  atomicSub_block(&I[1], 1);
  atomicMin_block(&I[2], T);
  atomicMax_block(&I[3], T);
  atomicAnd_block(&U[0], ~(1u << T));
  atomicOr_block(&U[1], 1u << T);
  atomicXor_block(&U[2], 1u << T);
  atomicAdd_block(&F[0], 1.0f);
  atomicAdd_block(&U[3], 2u);
  atomicSub_block(&U[4], 1u);
  atomicMin_block(&U[5], (unsigned)T);
  atomicMax_block(&U[6], (unsigned)T);
  atomicAdd_block(&I[4], {1}); // braced argument
  // Exch: every thread swaps in its id; CAS: exactly one thread wins.
  atomicExch_block(&I[5], T);
  if (atomicCAS_block(&I[6], 0, 1) == 0)
    atomicAdd_block(&Out[0], 1);
}

int main() {
  int HI[8] = {0, 0, 1000, -1, 0, -1, 0, 0};
  unsigned HU[8] = {0xffffffffu, 0, 0, 0, 100, 1000, 0, 0};
  float HF[1] = {0};
  int *I, *O;
  unsigned *U;
  float *F;
  hipMalloc(&I, sizeof HI);
  hipMalloc(&U, sizeof HU);
  hipMalloc(&F, sizeof HF);
  hipMalloc(&O, sizeof(int));
  hipMemcpy(I, HI, sizeof HI, hipMemcpyHostToDevice);
  hipMemcpy(U, HU, sizeof HU, hipMemcpyHostToDevice);
  hipMemcpy(F, HF, sizeof HF, hipMemcpyHostToDevice);
  hipMemset(O, 0, sizeof(int));
  k<<<1, N>>>(I, U, F, O);
  int RO;
  hipMemcpy(HI, I, sizeof HI, hipMemcpyDeviceToHost);
  hipMemcpy(HU, U, sizeof HU, hipMemcpyDeviceToHost);
  hipMemcpy(HF, F, sizeof HF, hipMemcpyDeviceToHost);
  hipMemcpy(&RO, O, sizeof RO, hipMemcpyDeviceToHost);

  bool Ok = HI[0] == N && HI[1] == -N && HI[2] == 0 && HI[3] == N - 1 &&
            HU[0] == 0 && HU[1] == 0xffffffffu && HU[2] == 0xffffffffu &&
            HF[0] == (float)N && HU[3] == 2u * N && HU[4] == 100u - N &&
            HU[5] == 0 && HU[6] == N - 1 && HI[4] == N && HI[5] >= 0 &&
            HI[5] < N && HI[6] == 1 && RO == 1;
  if (!Ok) {
    printf("FAIL\n");
    return 1;
  }
  printf("PASS\n");
  return 0;
}
