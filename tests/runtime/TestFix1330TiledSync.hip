// Fails if tiled_group::sync() is empty: the compiler drops __shared__ stores
// that other lanes read (CHIP-SPV/chipStar#1330, TNL's tree reduction).
// The block is one warp: PoCL needs the whole block at a sub-group barrier.

#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>

#include <cstdio>

namespace cg = cooperative_groups;

constexpr int Warp = 32;
constexpr int N = 2 * Warp;

__global__ void k(int *Out) {
  __shared__ int Data[N];
  int Tid = threadIdx.x;
  Data[Tid] = Tid + 1;
  Data[Tid + Warp] = Tid + Warp + 1;
  __syncthreads();
  auto Tile = cg::tiled_partition<Warp>(cg::this_thread_block());
  int Value = Data[Tid];
  // Written out: as a loop, no store is dropped with an empty sync().
  Value += Data[Tid + 16];
  Tile.sync();
  Data[Tid] = Value;
  Tile.sync();
  Value += Data[Tid + 8];
  Tile.sync();
  Data[Tid] = Value;
  Tile.sync();
  Value += Data[Tid + 4];
  Tile.sync();
  Data[Tid] = Value;
  Tile.sync();
  Value += Data[Tid + 2];
  Tile.sync();
  Data[Tid] = Value;
  Tile.sync();
  Value += Data[Tid + 1];
  Tile.sync();
  Data[Tid] = Value;
  Tile.sync();
  __syncthreads();
  if (Tid == 0)
    *Out = Data[0];
}

int main() {
  hipDeviceProp_t Props;
  if (hipGetDeviceProperties(&Props, 0) != hipSuccess) {
    printf("FAIL: hipGetDeviceProperties\n");
    return 1;
  }
  if (Props.warpSize != Warp) {
    printf("HIP_SKIP_THIS_TEST: warpSize is %d, not %d\n", Props.warpSize,
           Warp);
    return CHIP_SKIP_TEST;
  }

  // The same tree on the host: all lanes read before any lane writes.
  int Data[N];
  for (int I = 0; I < N; I++)
    Data[I] = I + 1;
  int Value[Warp];
  for (int L = 0; L < Warp; L++)
    Value[L] = Data[L];
  for (int Offset = Warp / 2; Offset > 0; Offset /= 2) {
    for (int L = 0; L < Warp; L++)
      Value[L] += Data[L + Offset];
    for (int L = 0; L < Warp; L++)
      Data[L] = Value[L];
  }

  int *D = nullptr, Got = 0;
  if (hipMalloc(&D, sizeof(int)) != hipSuccess) {
    printf("FAIL: hipMalloc\n");
    return 1;
  }
  k<<<1, Warp>>>(D);
  hipError_t Err = hipMemcpy(&Got, D, sizeof(int), hipMemcpyDeviceToHost);
  (void)hipFree(D);

  if (Err != hipSuccess || Got != Data[0]) {
    printf("FAIL: got %d, expected %d (%s)\n", Got, Data[0],
           hipGetErrorString(Err));
    return 1;
  }
  printf("PASSED (%d)\n", Got);
  return 0;
}
