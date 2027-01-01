// https://github.com/CHIP-SPV/chipStar/issues/3189
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <type_traits>

static_assert(std::is_same<cuComplex, cuFloatComplex>::value, "cuComplex");

// A is within a few units in the last place of the non-zero B.
__host__ __device__ bool isNear(double A, double B, double Eps) {
  return fabs(A - B) <= 4 * Eps * fabs(B);
}

__host__ __device__ int checkFloat() {
  cuFloatComplex P = make_cuFloatComplex(1, 2), Q = make_cuComplex(3, 4);
  cuFloatComplex S = cuCaddf(P, Q), D = cuCsubf(P, Q), M = cuCmulf(P, Q);
  cuFloatComplex V = cuCdivf(M, Q), C = cuConjf(Q), F = cuCfmaf(P, Q, S);
  // Squaring these overflows a float.
  cuFloatComplex Big = make_cuFloatComplex(3e20f, 4e20f);
  cuFloatComplex W = cuCdivf(make_cuFloatComplex(-1e20f, 3e20f),
                             make_cuFloatComplex(1e20f, 1e20f));
  const float E = __FLT_EPSILON__;
  return isNear(cuCabsf(Big), 5e20f, E) && isNear(cuCrealf(W), 1, E) &&
         isNear(cuCimagf(W), 2, E) && cuCrealf(S) == 4 && cuCimagf(S) == 6 &&
         cuCrealf(D) == -2 && cuCimagf(D) == -2 && cuCrealf(M) == -5 &&
         cuCimagf(M) == 10 && isNear(cuCrealf(V), 1, E) &&
         isNear(cuCimagf(V), 2, E) && cuCrealf(C) == 3 && cuCimagf(C) == -4 &&
         cuCrealf(F) == -1 && cuCimagf(F) == 16 && cuCabsf(Q) == 5;
}

__host__ __device__ int checkDouble() {
  cuDoubleComplex P = make_cuDoubleComplex(1, 2);
  cuDoubleComplex Q = cuComplexFloatToDouble(make_cuFloatComplex(3, 4));
  cuDoubleComplex S = cuCadd(P, Q), D = cuCsub(P, Q), M = cuCmul(P, Q);
  cuDoubleComplex V = cuCdiv(M, Q), C = cuConj(Q), F = cuCfma(P, Q, S);
  cuFloatComplex N = cuComplexDoubleToFloat(Q);
  cuDoubleComplex Big = make_cuDoubleComplex(3e200, 4e200);
  cuDoubleComplex W = cuCdiv(make_cuDoubleComplex(-1e200, 3e200),
                             make_cuDoubleComplex(1e200, 1e200));
  const double E = __DBL_EPSILON__;
  return isNear(cuCabs(Big), 5e200, E) && isNear(cuCreal(W), 1, E) &&
         isNear(cuCimag(W), 2, E) && cuCreal(S) == 4 && cuCimag(S) == 6 &&
         cuCreal(D) == -2 && cuCimag(D) == -2 && cuCreal(M) == -5 &&
         cuCimag(M) == 10 && isNear(cuCreal(V), 1, E) &&
         isNear(cuCimag(V), 2, E) && cuCreal(C) == 3 && cuCimag(C) == -4 &&
         cuCreal(F) == -1 && cuCimag(F) == 16 && cuCabs(Q) == 5 &&
         cuCrealf(N) == 3 && cuCimagf(N) == 4;
}

// Never launched (no fp64 on some devices); only compiled for the device.
__global__ void check(int *Out) { *Out = checkFloat() && checkDouble(); }

int main() {
  int Float = checkFloat(), Double = checkDouble();
  printf("float %d double %d\n", Float, Double);
  return !(Float && Double);
}
