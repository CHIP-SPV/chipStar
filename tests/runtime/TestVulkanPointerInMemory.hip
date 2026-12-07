// Kernels that load a pointer to device memory from device memory, a table
// of pointers and a linked list, must compile and run. Through such a pointer
// threads must also see each other's writes across __syncthreads, and a float
// atomicAdd must not lose updates.
// https://github.com/CHIP-SPV/chipStar/issues/2175
#include <hip/hip_runtime.h>
#include <cstdio>
struct Node {
  Node *Next;
  unsigned Val;
};
__global__ void incrementViaTable(unsigned **Table, int N) {
  int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < N)
    ++*Table[I];
}
__global__ void link(Node *Nodes, int N) {
  int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < N)
    Nodes[I].Next = I + 1 < N ? &Nodes[I + 1] : nullptr;
}
__global__ void walk(Node *Head, unsigned *Out) {
  unsigned Sum = 0;
  for (Node *P = Head; P; P = P->Next)
    Sum += P->Val;
  *Out = Sum;
}
__global__ void rotate(unsigned **Table, float **Sums, int Rounds) {
  unsigned *A = Table[0];
  int I = threadIdx.x, N = blockDim.x;
  for (int R = 0; R < Rounds; R++) {
    unsigned V = A[(I + 1) % N];
    __syncthreads();
    A[I] = V + 1;
    __syncthreads();
  }
  atomicAdd(Sums[0], 1.0f);
}
static bool testRotate() {
  constexpr int N = 256, Rounds = 37;
  unsigned *A, **T, H[N];
  float *F, **FT, Sum = 0;
  bool Ok = hipMalloc(&A, sizeof(H)) == hipSuccess &&
            hipMalloc(&T, sizeof(A)) == hipSuccess &&
            hipMalloc(&F, sizeof(Sum)) == hipSuccess &&
            hipMalloc(&FT, sizeof(F)) == hipSuccess;
  for (int I = 0; I < N; I++)
    H[I] = I * 1000;
  Ok = Ok && hipMemcpy(A, H, sizeof(H), hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(T, &A, sizeof(A), hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(F, &Sum, sizeof(Sum), hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(FT, &F, sizeof(F), hipMemcpyHostToDevice) == hipSuccess;
  hipLaunchKernelGGL(rotate, dim3(1), dim3(N), 0, 0, T, FT, Rounds);
  Ok = Ok && hipMemcpy(H, A, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess &&
       hipMemcpy(&Sum, F, sizeof(Sum), hipMemcpyDeviceToHost) == hipSuccess;
  Ok = Ok && Sum == (float)N;
  for (int I = 0; I < N; I++)
    Ok = Ok && H[I] == (unsigned)(((I + Rounds) % N) * 1000 + Rounds);
  return Ok;
}
int main() {
  constexpr int N = 64;
  unsigned *D, **T, *O, H[N], Sum = 0;
  unsigned *HT[N];
  Node *Nodes, HN[N];
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess &&
            hipMalloc(&T, sizeof(HT)) == hipSuccess &&
            hipMalloc(&O, sizeof(Sum)) == hipSuccess &&
            hipMalloc(&Nodes, sizeof(HN)) == hipSuccess;
  for (int I = 0; I < N; I++) {
    H[I] = I;
    HT[I] = D + (N - 1 - I);
    HN[I] = {nullptr, (unsigned)I + 1};
  }
  Ok = Ok && hipMemcpy(D, H, sizeof(H), hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(T, HT, sizeof(HT), hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(Nodes, HN, sizeof(HN), hipMemcpyHostToDevice) == hipSuccess;
  hipLaunchKernelGGL(incrementViaTable, dim3(1), dim3(N), 0, 0, T, N);
  hipLaunchKernelGGL(link, dim3(1), dim3(N), 0, 0, Nodes, N);
  hipLaunchKernelGGL(walk, dim3(1), dim3(1), 0, 0, Nodes, O);
  Ok = Ok && hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess &&
       hipMemcpy(&Sum, O, sizeof(Sum), hipMemcpyDeviceToHost) == hipSuccess &&
       hipMemcpy(HN, Nodes, sizeof(HN), hipMemcpyDeviceToHost) == hipSuccess;
  Ok = Ok && Sum == N * (N + 1) / 2;
  for (int I = 0; I < N; I++)
    Ok = Ok && H[I] == (unsigned)I + 1 &&
         HN[I].Next == (I + 1 < N ? Nodes + I + 1 : nullptr);
  Ok = Ok && testRotate();
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
