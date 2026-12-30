// Reproduces CHIP-SPV/chipStar#3124: __powf computes in double precision.
#include <hip/hip_runtime.h>

extern "C" __global__ void k(float *o, float a, float b) { o[0] = __powf(a, b); }
