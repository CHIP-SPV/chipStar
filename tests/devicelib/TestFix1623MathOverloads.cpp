// Reproduces CHIP-SPV/chipStar#1623: an integer argument, or a float mixed
// with a double, ties the float and double overloads of these device math
// functions. [cmath.syn] gives such a call the type double. Compile-only test.
#include <hip/hip_runtime.h>
#include <cmath>

#define IS_FLOAT(E)                                                            \
  do {                                                                         \
    static_assert(__is_same(decltype(E), float), "");                          \
    (void)(E);                                                                 \
  } while (0)
#define IS_DOUBLE(E)                                                           \
  do {                                                                         \
    static_assert(__is_same(decltype(E), double), "");                         \
    (void)(E);                                                                 \
  } while (0)

#define CHECK_UNARY(NAME)                                                      \
  __device__ void unary_##NAME(int I, float F, double D) {                     \
    IS_DOUBLE(NAME(I));                                                        \
    IS_DOUBLE(std::NAME(I));                                                   \
    IS_FLOAT(NAME(F));                                                         \
    IS_DOUBLE(NAME(D));                                                        \
  }

#define CHECK_BINARY(NAME)                                                     \
  __device__ void binary_##NAME(int I, float F, double D) {                    \
    IS_DOUBLE(NAME(I, I));                                                     \
    IS_DOUBLE(NAME(F, D));                                                     \
    IS_DOUBLE(NAME(D, F));                                                     \
    IS_DOUBLE(std::NAME(I, I));                                                \
    IS_DOUBLE(std::NAME(F, D));                                                \
    IS_DOUBLE(std::NAME(D, F));                                                \
    IS_FLOAT(NAME(F, F));                                                      \
    IS_DOUBLE(NAME(D, D));                                                     \
  }

CHECK_UNARY(acosh)
CHECK_UNARY(asinh)
CHECK_UNARY(atanh)
CHECK_UNARY(erf)
CHECK_UNARY(exp2)
CHECK_UNARY(lgamma)
CHECK_UNARY(log1p)
CHECK_UNARY(logb)
CHECK_UNARY(nearbyint)
CHECK_UNARY(tan)
CHECK_UNARY(tgamma)

CHECK_BINARY(atan2)
CHECK_BINARY(copysign)
CHECK_BINARY(fdim)
CHECK_BINARY(fmin)
CHECK_BINARY(nextafter)
CHECK_BINARY(remainder)

// The exponent of ldexp is an int, so only the first argument is promoted.
__device__ void ldexpArgs(int I, float F, double D) {
  IS_DOUBLE(ldexp(I, 2));
  IS_FLOAT(ldexp(F, 2));
  IS_DOUBLE(ldexp(D, 2));
}

__device__ void fmaArgs(int I, float F, double D) {
  IS_DOUBLE(fma(I, I, I));
  IS_DOUBLE(fma(F, D, D));
  IS_DOUBLE(fma(D, F, D));
  IS_DOUBLE(fma(D, D, F));
  IS_DOUBLE(fma(F, F, D));
  IS_DOUBLE(fma(F, D, F));
  IS_DOUBLE(fma(D, F, F));
  IS_DOUBLE(fma(I, F, D));
  IS_DOUBLE(std::fma(F, D, D));
  IS_FLOAT(fma(F, F, F));
  IS_DOUBLE(fma(D, D, D));
}

// Other integer types resolve the same way.
__device__ void otherIntegerTypes(short S, char C, bool B) {
  IS_DOUBLE(tan(S));
  IS_DOUBLE(tan(C));
  IS_DOUBLE(tan(B));
}

int main() { return 0; }
