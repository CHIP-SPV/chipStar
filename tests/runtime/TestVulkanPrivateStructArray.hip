// A private struct holding an array plus an int, indexed at run time and
// copied whole; Vulkan cannot index a struct by bytes.
#include <hip/hip_runtime.h>

#include <cstdio>

struct Pair {
  unsigned Lo, Hi;
};

struct __attribute__((packed, aligned(8))) Stack {
  Pair Items[128];
  int Top;
  char Pad[4];
};

__global__ void run(const Pair *In, unsigned *Out, int Count) {
  Stack S;
  S.Top = 0;
  S.Items[0] = In[threadIdx.x];
  // Pushes Count halvings of the item, then pops and sums them all.
  for (int I = 0; I < Count; ++I) {
    Pair P = S.Items[S.Top];
    S.Items[++S.Top] = Pair{P.Lo, P.Lo + (P.Hi - P.Lo) / 2};
  }
  unsigned Sum = 0;
  while (S.Top >= 0) {
    Pair P = S.Items[S.Top--];
    Sum += P.Lo + P.Hi;
  }
  Out[threadIdx.x] = Sum;
}

int main() {
  constexpr int N = 32, Count = 20;
  Pair H[N];
  unsigned R[N] = {}, E[N];
  for (int I = 0; I < N; ++I)
    H[I] = Pair{(unsigned)I, (unsigned)(I + 1)};
  // Host replay of the kernel.
  for (int I = 0; I < N; ++I) {
    Pair St[128];
    int Top = 0;
    St[0] = H[I];
    for (int J = 0; J < Count; ++J) {
      Pair P = St[Top];
      St[++Top] = Pair{P.Lo, P.Lo + (P.Hi - P.Lo) / 2};
    }
    unsigned Sum = 0;
    while (Top >= 0) {
      Pair P = St[Top--];
      Sum += P.Lo + P.Hi;
    }
    E[I] = Sum;
  }
  Pair *In;
  unsigned *Out;
  if (hipMalloc(&In, sizeof(H)) != hipSuccess ||
      hipMalloc(&Out, sizeof(R)) != hipSuccess ||
      hipMemcpy(In, H, sizeof(H), hipMemcpyHostToDevice) != hipSuccess)
    return 1;
  run<<<1, N>>>(In, Out, Count);
  if (hipMemcpy(R, Out, sizeof(R), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  hipFree(In);
  hipFree(Out);
  for (int I = 0; I < N; ++I)
    if (R[I] != E[I]) {
      printf("FAIL: %d got %u expected %u\n", I, R[I], E[I]);
      return 1;
    }
  printf("PASS\n");
  return 0;
}
