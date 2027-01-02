// __activemask must return the lanes of the warp that run the same code
// (CHIP-SPV/chipStar#3074).
#include "CHIPDriver.hh"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>

static const int Blocks = 2, Threads = 80, N = Blocks * Threads;

// Out[t * 3 + k]: mask seen by thread t at the top level, in the then and in
// the else branch.
__global__ void k(unsigned *Out, const int *In) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned *O = Out + T * 3;
  O[0] = __activemask();
  if (In[T] & 1)
    O[1] = __activemask();
  else
    O[2] = __activemask();
}

int main() {
  hipDeviceProp_t Props;
  (void)hipGetDeviceProperties(&Props, 0);
  // PoCL ("cpu...") has sub_group_ballot only for uniform calls.
  if (!Props.arch.hasWarpBallot || Props.warpSize != 32 ||
      !strncmp(Props.name, "cpu", 3)) {
    printf("HIP_SKIP_THIS_TEST: needs a divergence-capable ballot and a "
           "32-wide warp\n");
    return CHIP_SKIP_TEST;
  }
  static int InH[N];
  static unsigned OutH[N * 3];
  for (int I = 0; I < N; I++)
    InH[I] = (I * 7919 + I / 5) % 23;
  int *InD;
  unsigned *OutD;
  (void)hipMalloc(&InD, sizeof(InH));
  (void)hipMalloc(&OutD, sizeof(OutH));
  (void)hipMemcpy(InD, InH, sizeof(InH), hipMemcpyHostToDevice);
  (void)hipMemset(OutD, 0, sizeof(OutH));
  k<<<Blocks, Threads>>>(OutD, InD);
  (void)hipMemcpy(OutH, OutD, sizeof(OutH), hipMemcpyDeviceToHost);

  int Bad = 0;
  for (int T = 0; T < N; T++) {
    int Begin = T / Threads * Threads + T % Threads / 32 * 32;
    int End = std::min(Begin + 32, (T / Threads + 1) * Threads);
    unsigned Top = 0, Then = 0, Else = 0;
    for (int L = Begin; L < End; L++) {
      unsigned Bit = 1u << (L - Begin);
      Top |= Bit;
      if (InH[L] & 1)
        Then |= Bit;
      else
        Else |= Bit;
    }
    unsigned Expected[3] = {Top, InH[T] & 1 ? Then : 0, InH[T] & 1 ? 0 : Else};
    for (int J = 0; J < 3; J++)
      if (OutH[T * 3 + J] != Expected[J]) {
        if (Bad++ < 8)
          printf("FAILED: thread %d place %d: expected 0x%x, got 0x%x\n", T, J,
                 Expected[J], OutH[T * 3 + J]);
      }
  }
  if (Bad)
    return 1;
  printf("PASSED\n");
  return 0;
}
