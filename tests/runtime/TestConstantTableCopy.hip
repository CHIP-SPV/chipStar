// Copies of 8 and 12 bytes out of a constant table at a run-time index (#3172).
#include <hip/hip_runtime.h>
#include <cstdio>

struct Pair {
  int A, B;
};
static __constant__ int const Ints[] = {0, 1, 2, 3, 4, 0, 1, 2};
static __constant__ Pair const Pairs[] = {{5, 6}, {7, 8}, {9, 10}};

__global__ void copy(int *Out, int I) {
  __builtin_memcpy(Out, Ints + I, 12);
  *reinterpret_cast<Pair *>(Out + 3) = Pairs[I];
}

int main() {
  int *Dev, Out[5];
  hipMalloc(&Dev, sizeof(Out));
  copy<<<1, 1>>>(Dev, 2);
  hipMemcpy(Out, Dev, sizeof(Out), hipMemcpyDeviceToHost);
  hipFree(Dev);
  bool Ok = Out[0] == 2 && Out[1] == 3 && Out[2] == 4 && Out[3] == 9 &&
            Out[4] == 10;
  if (!Ok)
    printf("got %d %d %d %d %d\n", Out[0], Out[1], Out[2], Out[3], Out[4]);
  printf("%s\n", Ok ? "PASSED" : "FAILED");
  return !Ok;
}
