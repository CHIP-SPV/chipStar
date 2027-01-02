// CUDA has float forms of sincos and sincospi in device code.
// https://github.com/CHIP-SPV/chipStar/issues/3206
#include <cuda_runtime.h>

__global__ void k(float x, float *s, float *c, double y, double *ds,
                  double *dc) {
  sincos(x, s, c);
  sincospi(x, s, c);
  sincos(y, ds, dc);
  sincospi(y, ds, dc);
}
