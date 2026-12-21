// A kernel that loads a pointer to hipMallocManaged memory from device memory,
// a managed table or a __constant__ struct must read the managed memory.
// https://github.com/CHIP-SPV/chipStar/issues/2794
#include <hip/hip_runtime.h>
#include <cstdio>
struct Node { Node *Next; unsigned Val; };
struct Tab { unsigned *Dev; unsigned *Man; };
__constant__ Tab CTab;
__global__ void viaTable(unsigned **Table, int N) {
  int I = threadIdx.x;
  if (I < N) ++*Table[I];
}
__global__ void viaConst(int N) {
  int I = threadIdx.x;
  if (I < N) CTab.Man[I] += CTab.Dev[I];
}
__global__ void link(Node *Nodes, int N) {
  int I = threadIdx.x;
  if (I < N) Nodes[I].Next = I + 1 < N ? &Nodes[I + 1] : nullptr;
}
__global__ void walk(Node *Head, unsigned *Out) {
  unsigned Sum = 0;
  for (Node *P = Head; P; P = P->Next) Sum += P->Val;
  *Out = Sum;
}
int main() {
  constexpr int N = 64;
  unsigned *D, *M, **T, **MT, *O;
  Node *Nodes;
  bool Ok = hipMalloc(&D, N * 4) == hipSuccess && hipMallocManaged(&M, N * 4) == hipSuccess &&
            hipMalloc(&T, N * 8) == hipSuccess && hipMallocManaged(&MT, N * 8) == hipSuccess &&
            hipMallocManaged(&O, 4) == hipSuccess && hipMallocManaged(&Nodes, N * sizeof(Node)) == hipSuccess;
  unsigned H[N]; unsigned *HT[N];
  for (int I = 0; I < N; I++) { H[I] = I; M[I] = 100 + I; HT[I] = I % 2 ? D + I : M + I; MT[I] = HT[I]; Nodes[I] = {nullptr, (unsigned)I + 1}; }
  Ok = Ok && hipMemcpy(D, H, sizeof H, hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(T, HT, sizeof HT, hipMemcpyHostToDevice) == hipSuccess;
  // device table with managed entries, then managed table
  hipLaunchKernelGGL(viaTable, dim3(1), dim3(N), 0, 0, T, N);
  hipLaunchKernelGGL(viaTable, dim3(1), dim3(N), 0, 0, MT, N);
  Tab C{D, M};
  Ok = Ok && hipMemcpyToSymbol(HIP_SYMBOL(CTab), &C, sizeof C) == hipSuccess;
  hipLaunchKernelGGL(viaConst, dim3(1), dim3(N), 0, 0, N);
  hipLaunchKernelGGL(link, dim3(1), dim3(N), 0, 0, Nodes, N);
  hipLaunchKernelGGL(walk, dim3(1), dim3(1), 0, 0, Nodes, O);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess && hipMemcpy(H, D, sizeof H, hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < N; I++) {
    unsigned Dv = I + (I % 2 ? 2 : 0), Mv = 100 + I + (I % 2 ? 0 : 2) + Dv;
    if (H[I] != Dv || M[I] != Mv) { printf("bad %d: D %u (want %u) M %u (want %u)\n", I, H[I], Dv, M[I], Mv); Ok = false; break; }
    if (Nodes[I].Next != (I + 1 < N ? Nodes + I + 1 : nullptr)) { printf("bad link %d\n", I); Ok = false; break; }
  }
  if (*O != N * (N + 1) / 2) { printf("bad sum %u\n", *O); Ok = false; }
  // One allocation per element, in a managed table.
  unsigned **Many;
  Ok = Ok && hipMallocManaged(&Many, N * 8) == hipSuccess;
  for (int I = 0; Ok && I < N; I++) {
    Ok = hipMallocManaged(&Many[I], 4) == hipSuccess;
    if (Ok)
      *Many[I] = 7 * I;
  }
  if (Ok) {
    hipLaunchKernelGGL(viaTable, dim3(1), dim3(N), 0, 0, Many, N);
    Ok = hipDeviceSynchronize() == hipSuccess;
    for (int I = 0; Ok && I < N; I++)
      if (*Many[I] != 7u * I + 1) { printf("bad many %d: %u\n", I, *Many[I]); Ok = false; }
  }
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
