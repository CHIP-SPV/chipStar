// Stand-in for the few hipCUB declarations that TestFix2687CubHeaders uses.
#pragma once
#include <hip/hip_runtime.h>

namespace hipcub {
struct DeviceScan {
  static hipError_t ExclusiveSum(void *, size_t &, int *, int *, int,
                                 hipStream_t = 0, bool = false) {
    return hipSuccess;
  }
};
template <int Width, typename T>
__device__ T ShuffleIndex(T v, int, unsigned) { return v; }
} // namespace hipcub
