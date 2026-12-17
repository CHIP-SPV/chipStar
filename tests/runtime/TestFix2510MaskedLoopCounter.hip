// An int loop counter LLVM widened to i64 and masked to 32 bits; ANV
// miscomputed the zeroed indices (CHIP-SPV/chipStar#2510).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
struct C { double re, im; };
#define IDX(a, b, c, d)                                                        \
  ((a) + Atoms * (b) + Atoms * Nbors * (c) + Atoms * Nbors * Idx * (d))
__global__ void zero(C *Du, int Atoms, int Nbors, int Idx, int TwoJ) {
  int T = blockIdx.x * blockDim.x + threadIdx.x;
  if (T >= Atoms * Nbors)
    return;
  int Atom = T % Atoms, Nbor = T / Atoms, J0 = 1;
  for (int J = 1; J <= TwoJ; J++)
    for (int Mb = 0; 2 * Mb <= J; Mb++) {
      for (int K = 0; K < 3; ++K)
        Du[IDX(Atom, Nbor, J0, K)] = {0.0, 0.0};
      J0 += J + 1;
    }
}
int main() {
  const int Atoms = 64, Nbors = 4, TwoJ = 14;
  int Idx = 1;
  for (int J = 1; J <= TwoJ; J++)
    for (int Mb = 0; 2 * Mb <= J; Mb++)
      Idx += J + 1;
  size_t N = (size_t)Atoms * Nbors * Idx * 3;
  std::vector<C> H(N, C{7.0, 7.0});
  C *D;
  if (hipMalloc(&D, N * sizeof(C)) != hipSuccess ||
      hipMemcpy(D, H.data(), N * sizeof(C), hipMemcpyHostToDevice) != hipSuccess)
    return 1;
  int T = Atoms * Nbors;
  hipLaunchKernelGGL(zero, dim3((T + 63) / 64), dim3(64), 0, 0, D, Atoms, Nbors,
                     Idx, TwoJ);
  if (hipMemcpy(H.data(), D, N * sizeof(C), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  long Bad = 0;
  for (int T = 0; T < Atoms * Nbors; T++) {
    int Atom = T % Atoms, Nbor = T / Atoms, J0 = 1;
    for (int J = 1; J <= TwoJ; J++)
      for (int Mb = 0; 2 * Mb <= J; Mb++) {
        for (int K = 0; K < 3; K++) {
          const C &V = H[IDX(Atom, Nbor, J0, K)];
          Bad += V.re != 0.0 || V.im != 0.0;
        }
        J0 += J + 1;
      }
  }
  (void)hipFree(D);
  printf("%ld wrong\n%s\n", Bad, Bad ? "FAILED" : "PASSED");
  return Bad != 0;
}
