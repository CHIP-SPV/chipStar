// chipStar#2634: __syncwarp takes a thread mask like CUDA.
#include <cuda_runtime.h>

constexpr unsigned FullMask = 0xffffffffu;

__global__ void test(unsigned RuntimeMask) {
  __syncwarp();
  __syncwarp(0xffffffff);
  __syncwarp(FullMask);
  __syncwarp(RuntimeMask);
#ifdef PARTIAL_MASK
  __syncwarp(0x0000ffff);
#endif
}

int main() {
  test<<<1, 32>>>(0xffffffffu);
  return 0;
}
