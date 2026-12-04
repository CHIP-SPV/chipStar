#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/device/device_scan.cuh>

namespace cub {
struct Reopened { int x; };
} // namespace cub

__global__ void k(int *o) {
  o[0] = cub::ShuffleIndex<32>(o[0], 0, 0xffffffffu);
}

cudaError_t scan(void *tmp, size_t &n, int *in, int *out, cudaStream_t s) {
  return cub::DeviceScan::ExclusiveSum(tmp, n, in, out, 64, s);
}

cub::Reopened r;
