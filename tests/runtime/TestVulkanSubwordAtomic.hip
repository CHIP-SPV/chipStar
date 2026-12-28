// 8 bit atomics on a buffer whose size is not a multiple of a word.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

__global__ void k(int8_t *V, int8_t *Old) {
  Old[0] = __atomic_fetch_add(V, 3, __ATOMIC_RELAXED);
  int8_t E = *V;
  __atomic_compare_exchange_n(V, &E, int8_t(E * 2), false, __ATOMIC_RELAXED,
                              __ATOMIC_RELAXED);
}

int main() {
  int8_t *D, H[2] = {4, 0};
  if (hipMalloc(&D, 2) || hipMemcpy(D, H, 2, hipMemcpyHostToDevice))
    return 1;
  k<<<1, 1>>>(D, D + 1);
  if (hipMemcpy(H, D, 2, hipMemcpyDeviceToHost))
    return 1;
  if (H[0] != 14 || H[1] != 4) {
    printf("FAIL: %d %d, expected 14 4\n", H[0], H[1]);
    return 1;
  }
  puts("PASS");
  return 0;
}
