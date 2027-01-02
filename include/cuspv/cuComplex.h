// CUDA's cuComplex.h names mapped to hip/spirv_hip_complex.h.
#pragma once
#define CU_COMPLEX_H_
#include <hip/spirv_hip_complex.h>

typedef hipFloatComplex cuFloatComplex;
typedef hipDoubleComplex cuDoubleComplex;
typedef hipComplex cuComplex;

#define make_cuFloatComplex make_hipFloatComplex
#define cuCrealf hipCrealf
#define cuCimagf hipCimagf
#define cuConjf hipConjf
#define cuCaddf hipCaddf
#define cuCsubf hipCsubf
#define cuCmulf hipCmulf

#define make_cuDoubleComplex make_hipDoubleComplex
#define cuCreal hipCreal
#define cuCimag hipCimag
#define cuConj hipConj
#define cuCadd hipCadd
#define cuCsub hipCsub
#define cuCmul hipCmul

#define make_cuComplex make_hipComplex
#define cuComplexFloatToDouble hipComplexFloatToDouble
#define cuComplexDoubleToFloat hipComplexDoubleToFloat
#define cuCfmaf hipCfmaf
#define cuCfma hipCfma

// Not the hip versions: their sums of squares overflow.
__HOST_DEVICE__ static inline float cuCabsf(cuFloatComplex z) {
  return hypotf(z.x, z.y);
}

__HOST_DEVICE__ static inline double cuCabs(cuDoubleComplex z) {
  return hypot(z.x, z.y);
}

__HOST_DEVICE__ static inline cuFloatComplex cuCdivf(cuFloatComplex p,
                                                     cuFloatComplex q) {
  float s = 1 / (fabsf(q.x) + fabsf(q.y));
  float px = p.x * s, py = p.y * s, qx = q.x * s, qy = q.y * s;
  float d = 1 / (qx * qx + qy * qy);
  return make_cuFloatComplex((px * qx + py * qy) * d, (py * qx - px * qy) * d);
}

__HOST_DEVICE__ static inline cuDoubleComplex cuCdiv(cuDoubleComplex p,
                                                     cuDoubleComplex q) {
  double s = 1 / (fabs(q.x) + fabs(q.y));
  double px = p.x * s, py = p.y * s, qx = q.x * s, qy = q.y * s;
  double d = 1 / (qx * qx + qy * qy);
  return make_cuDoubleComplex((px * qx + py * qy) * d, (py * qx - px * qy) * d);
}
