// https://github.com/CHIP-SPV/chipStar/issues/2957: A one-past-end pointer argument must reach the allocation it ends.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void last(const long *Begin, const long *End, long *Out) {
  Out[0] = *(End - 1);
  Out[1] = End - Begin;
}

int main() {
  // 512 elements fill a multiple of any allocation alignment.
  constexpr int N = 512, Allocs = 4;
  long *Data[Allocs], *Out, Host[N], Got[2];
  if (hipMalloc(&Out, sizeof(Got)))
    return 1;
  for (int A = 0; A < Allocs; ++A) {
    for (int I = 0; I < N; ++I)
      Host[I] = 1000 * A + I;
    if (hipMalloc(&Data[A], sizeof(Host)) ||
        hipMemcpy(Data[A], Host, sizeof(Host), hipMemcpyHostToDevice))
      return 1;
  }
  for (int A = 0; A < Allocs; ++A) {
    last<<<1, 1>>>(Data[A], Data[A] + N, Out);
    if (hipMemcpy(Got, Out, sizeof(Got), hipMemcpyDeviceToHost))
      return 1;
    if (Got[0] != 1000 * A + N - 1 || Got[1] != N) {
      printf("FAIL allocation %d: last %ld count %ld\n", A, Got[0], Got[1]);
      return 1;
    }
  }
  puts("PASS");
  return 0;
}
