// A private array of 64-bit pairs used as a stack with a run-time index.
#include <hip/hip_runtime.h>

#include <cstdio>

struct Pair {
  unsigned long long Lo, Hi;
};

__global__ void run(const Pair *In, unsigned long long *Out, int Count) {
  Pair Items[128];
  int Top = 0;
  Items[0] = In[threadIdx.x];
  // Pushes Count halvings of the item, then pops and sums them all.
  for (int I = 0; I < Count; ++I) {
    Pair P = Items[Top];
    Items[++Top] = Pair{P.Lo, P.Lo + (P.Hi - P.Lo) / 2};
  }
  unsigned long long Sum = 0;
  while (Top >= 0) {
    Pair P = Items[Top--];
    Sum += P.Lo + P.Hi;
  }
  Out[threadIdx.x] = Sum;
}

int main() {
  constexpr int N = 32, Count = 20;
  Pair H[N];
  unsigned long long R[N] = {}, E[N];
  for (int I = 0; I < N; ++I) {
    H[I] = Pair{(unsigned long long)I, (unsigned long long)(I + 1)};
    // Halving 1 leaves 0, so the pushed items are {I, I + 1}, then {I, I}.
    E[I] = 2 * I + 1 + Count * 2ull * I;
  }
  Pair *In;
  unsigned long long *Out;
  if (hipMalloc(&In, sizeof(H)) != hipSuccess ||
      hipMalloc(&Out, sizeof(R)) != hipSuccess ||
      hipMemcpy(In, H, sizeof(H), hipMemcpyHostToDevice) != hipSuccess)
    return 1;
  run<<<1, N>>>(In, Out, Count);
  if (hipMemcpy(R, Out, sizeof(R), hipMemcpyDeviceToHost) != hipSuccess)
    return 1;
  (void)hipFree(In);
  (void)hipFree(Out);
  for (int I = 0; I < N; ++I)
    if (R[I] != E[I]) {
      printf("FAIL: %d got %llu expected %llu\n", I, R[I], E[I]);
      return 1;
    }
  printf("PASS\n");
  return 0;
}
