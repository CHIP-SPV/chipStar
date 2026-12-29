// A slow kernel, which the Vulkan backend launches in small slices when the
// first, timed one is late, on a grid those slices cut in every dimension.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

template <int Shape> __global__ void k(unsigned Seed, unsigned Rounds, unsigned *Out) {
  unsigned H = Seed;
  for (unsigned I = 0; I < Rounds; ++I)
    H = H * 1664525u + 1013904223u + (H >> 13);
  unsigned B = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  unsigned T = B * blockDim.x + threadIdx.x;
  Out[T] = H + T;
}

template <int Shape> static unsigned check(dim3 Grid, unsigned Seed,
                                          unsigned Rounds) {
  constexpr unsigned Threads = 64;
  const unsigned Total = Grid.x * Grid.y * Grid.z * Threads;
  unsigned *DR;
  if (hipMalloc(&DR, Total * sizeof(unsigned)) != hipSuccess)
    return Total;
  std::vector<unsigned> R(Total);
  unsigned Bad = 0;
  // The second launch starts at the slice size the first one settled on.
  for (unsigned Launch = 0; Launch < 2; ++Launch) {
    hipMemset(DR, 0, Total * sizeof(unsigned));
    k<Shape><<<Grid, Threads>>>(Seed, Rounds, DR);
    hipMemcpy(R.data(), DR, Total * sizeof(unsigned), hipMemcpyDeviceToHost);
    unsigned H = Seed;
    for (unsigned I = 0; I < Rounds; ++I)
      H = H * 1664525u + 1013904223u + (H >> 13);
    for (unsigned T = 0; T < Total; ++T)
      Bad += R[T] != H + T;
  }
  hipFree(DR);
  return Bad;
}

int main(int Argc, char **Argv) {
  // Run time values: the loop is not folded at compile time.
  unsigned Seed = 12345 + Argc, Rounds = 8000000 + Argc;
  // A grid cut in every dimension, and one in x only, whose slices grow.
  unsigned Bad = check<3>(dim3(20, 5, 3), Seed, Rounds) +
                 check<1>(dim3(360), Seed, Rounds);
  printf("%u wrong\n%s\n", Bad, Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
