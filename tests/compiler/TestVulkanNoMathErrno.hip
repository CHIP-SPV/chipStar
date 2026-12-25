#include <hip/hip_runtime.h>
#include <cmath>
__global__ void k(double *p) {
  double x = p[0];
  p[1] = std::sin(x);
  p[2] = std::cos(x);
  p[3] = std::exp(x);
  p[4] = std::log(x);
}
int main() { k<<<1, 1>>>(nullptr); }
