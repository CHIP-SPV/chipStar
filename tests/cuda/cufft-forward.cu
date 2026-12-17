#include <cuda_runtime.h>
#include <cufft.h>

static void check(cufftResult_t status) {
  if (status != CUFFT_SUCCESS) {}
}

void run(cudaStream_t stream, cufftReal *real, void *complex) {
  cufftHandle r2c, c2r;
  int n[3] = {8, 6, 10};
  check(cufftPlan3d(&r2c, 8, 6, 10, CUFFT_R2C));
  check(cufftPlanMany(&r2c, 3, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_R2C, 1));
  check(cufftPlanMany(&c2r, 3, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2R, 1));
  check(cufftSetStream(r2c, stream));
  check(cufftSetStream(c2r, stream));
  check(cufftExecR2C(r2c, real, reinterpret_cast<cufftComplex *>(complex)));
  check(cufftExecC2R(c2r, reinterpret_cast<cufftComplex *>(complex), real));
  check(cufftDestroy(r2c));
  check(cufftDestroy(c2r));
}
