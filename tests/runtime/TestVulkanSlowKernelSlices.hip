// A slow kernel, which the Vulkan backend launches in small slices when the
// first, timed one is late, on a grid those slices cut in every dimension.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

__global__ void k(unsigned Seed, unsigned Rounds, unsigned *Out) {
  unsigned H = Seed;
  for (unsigned I = 0; I < Rounds; ++I)
    H = H * 1664525u + 1013904223u + (H >> 13);
  unsigned B = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  unsigned T = B * blockDim.x + threadIdx.x;
  Out[T] = H + T;
}

int main(int Argc, char **Argv) {
  constexpr unsigned GX = 20, GY = 3, GZ = 2, Threads = 64,
                     Total = GX * GY * GZ * Threads;
  // Run time values: the loop is not folded at compile time.
  unsigned Seed = 12345 + Argc, Rounds = 12000000 + Argc;
  unsigned *DR;
  if (hipMalloc(&DR, Total * sizeof(unsigned)) != hipSuccess)
    return 1;
  std::vector<unsigned> R(Total);
  unsigned Bad = 0;
  // The second launch starts at the slice size the first one settled on.
  for (unsigned Launch = 0; Launch < 2; ++Launch) {
    hipMemset(DR, 0, Total * sizeof(unsigned));
    k<<<dim3(GX, GY, GZ), Threads>>>(Seed, Rounds, DR);
    hipMemcpy(R.data(), DR, Total * sizeof(unsigned), hipMemcpyDeviceToHost);
    unsigned H = Seed;
    for (unsigned I = 0; I < Rounds; ++I)
      H = H * 1664525u + 1013904223u + (H >> 13);
    for (unsigned T = 0; T < Total; ++T)
      Bad += R[T] != H + T;
  }
  hipFree(DR);
  printf("%u of %u wrong\n%s\n", Bad, 2 * Total, Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
