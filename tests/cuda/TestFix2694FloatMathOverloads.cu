// CUDA has float overloads of these math functions, so a float call must
// return float and a double call double.
// https://github.com/CHIP-SPV/chipStar/issues/2694
#include <cuda_runtime.h>
#include <type_traits>

#define CHECK1(F)                                                              \
  static_assert(std::is_same<decltype(F(1.0f)), float>::value, #F " float");   \
  static_assert(std::is_same<decltype(F(1.0)), double>::value, #F " double")

__global__ void k() {
  CHECK1(rcbrt);
  CHECK1(erfinv);
  CHECK1(erfcinv);
  CHECK1(erfcx);
  CHECK1(normcdf);
  CHECK1(normcdfinv);
  CHECK1(j0);
  CHECK1(j1);
  CHECK1(y0);
  CHECK1(y1);
  CHECK1(cyl_bessel_i0);
  CHECK1(cyl_bessel_i1);
  static_assert(std::is_same<decltype(jn(1, 1.0f)), float>::value, "jn float");
  static_assert(std::is_same<decltype(jn(1, 1.0)), double>::value, "jn double");
  static_assert(std::is_same<decltype(yn(1, 1.0f)), float>::value, "yn float");
  static_assert(std::is_same<decltype(yn(1, 1.0)), double>::value, "yn double");
}

int main() { return 0; }
