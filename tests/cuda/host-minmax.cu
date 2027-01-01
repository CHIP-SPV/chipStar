// Host code calls max/min on float and double arguments.
#include <algorithm>
#include <cstdio>
#include <type_traits>
using namespace std;

#define CHECK(expr, type, want)                                                \
  do {                                                                         \
    static_assert(is_same<decltype(expr), type>::value, #expr);                \
    if ((expr) != (want)) {                                                    \
      printf("FAIL: %s\n", #expr);                                             \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__host__ __device__ double sum(double a, double b) {
  return max(a, b) + min(a, b);
}

int main() {
  float f = 0.1f; // greater than the double 0.1
  double d = 0.1, e = d + 1e-12;
  CHECK(max(1.0f, f), float, 1.0f);
  CHECK(min(1.0f, f), float, f);
  CHECK(max(d, e), double, e);
  CHECK(min(d, e), double, d);
  CHECK(max(f, d), double, (double)f);
  CHECK(min(f, d), double, d);
  CHECK(max(d, f), double, (double)f);
  CHECK(min(d, f), double, d);
  CHECK(max((float)NAN, f), float, f);
  CHECK(min((double)NAN, d), double, d);
  CHECK(max(1, 2), int, 2);
  CHECK(min(1, 2), int, 1);
  CHECK(sum(1.0, 2.0), double, 3.0);
  return 0;
}
