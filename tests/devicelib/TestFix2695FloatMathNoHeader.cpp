// CHIP-SPV/chipStar#2695: float arguments must pick float overloads without <math.h>.
#include <hip/hip_runtime.h>

#define IS_FLOAT(EXPR) static_assert(__is_same(decltype(EXPR), float), #EXPR)
#define IS_DOUBLE(EXPR) static_assert(__is_same(decltype(EXPR), double), #EXPR)

__device__ void floatArgs(float F, float G, int I) {
  IS_FLOAT(acos(F));
  IS_FLOAT(asin(F));
  IS_FLOAT(atan(F));
  IS_FLOAT(cbrt(F));
  IS_FLOAT(ceil(F));
  IS_FLOAT(cosh(F));
  IS_FLOAT(erfc(F));
  IS_FLOAT(expm1(F));
  IS_FLOAT(fabs(F));
  IS_FLOAT(floor(F));
  IS_FLOAT(rint(F));
  IS_FLOAT(round(F));
  IS_FLOAT(sinh(F));
  IS_FLOAT(sqrt(F));
  IS_FLOAT(tanh(F));
  IS_FLOAT(trunc(F));
  IS_FLOAT(fmax(F, G));
  IS_FLOAT(fmod(F, G));
  IS_FLOAT(hypot(F, G));
  IS_FLOAT(pow(F, G));
  IS_FLOAT(scalbn(F, I));
  IS_FLOAT(scalbln(F, 2L));
}

// Double, integer and mixed arguments must keep resolving to the double overload.
__device__ void otherArgs(float F, double D, int I, short S, unsigned char C,
                          _Float16 H) {
  IS_DOUBLE(sqrt(D));
  IS_DOUBLE(sqrt(I));
  IS_DOUBLE(fabs(I));
  IS_DOUBLE(fmax(F, D));
  IS_DOUBLE(fmax(F, I));
  IS_DOUBLE(fmax(I, I));
  IS_DOUBLE(hypot(F, D));
  IS_DOUBLE(pow(D, D));
  IS_DOUBLE(pow(F, D));
  IS_DOUBLE(pow(F, I));
  IS_DOUBLE(pow(I, I));
  IS_DOUBLE(scalbn(D, I));
  IS_DOUBLE(scalbn(I, I));
  IS_DOUBLE(pow(S, S));
  IS_DOUBLE(pow(C, I));
  IS_DOUBLE(pow(F, S));
  IS_DOUBLE(pow(H, H));
  IS_DOUBLE(fmin(sqrt(F), D));
  IS_DOUBLE(atan2(sqrt(F), D));
  IS_DOUBLE(copysign(fabs(F), D));
  IS_DOUBLE(fdim(round(F), D));
  IS_DOUBLE(nextafter(floor(F), D));
  IS_DOUBLE(remainder(D, floor(F)));
  IS_DOUBLE(fma(sqrt(F), D, D));
  IS_DOUBLE(fma(D, D, sqrt(F)));
  int Q;
  IS_DOUBLE(remquo(sqrt(F), D, &Q));
}

int main() { return 0; }
