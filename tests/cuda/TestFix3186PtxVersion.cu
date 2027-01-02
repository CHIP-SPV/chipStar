// https://github.com/CHIP-SPV/chipStar/issues/3186
#include <cuda_runtime.h>
#include <cstdio>

__global__ void getArch(int *Out) {
#ifdef __CUDA_ARCH__
  *Out = __CUDA_ARCH__ / 10;
#endif
}

int main() {
  int *Dev, Arch = 0;
  cudaFuncAttributes Attr;
  if (cudaMalloc(&Dev, sizeof(int)) != cudaSuccess)
    return 1;
  getArch<<<1, 1>>>(Dev);
  if (cudaMemcpy(&Arch, Dev, sizeof(int), cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      cudaFuncGetAttributes(&Attr, getArch) != cudaSuccess)
    return 1;
  printf("arch %d ptxVersion %d binaryVersion %d\n", Arch, Attr.ptxVersion,
         Attr.binaryVersion);
  return Attr.ptxVersion != Arch || Attr.binaryVersion != Arch;
}
