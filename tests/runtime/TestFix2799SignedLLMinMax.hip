// https://github.com/CHIP-SPV/chipStar/issues/2799: atomicMin/atomicMax
// (and _system) on signed long long.
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr long long B = 1LL << 40;

__global__ void k(long long *p, long long *old) {
  old[0] = atomicMin(p + 0, -B);
  old[1] = atomicMax(p + 1, B);
  old[2] = atomicMin(p + 2, B);
  old[3] = atomicMax(p + 3, -B);
  old[4] = atomicMin_system(p + 4, -B);
  old[5] = atomicMax_system(p + 5, B);
  old[6] = atomicMin_system(p + 6, B);
  old[7] = atomicMax_system(p + 7, -B);
}

int main() {
  long long h[8] = {B, -B, -B, B, B, -B, -B, B};
  const long long wantNew[8] = {-B, B, -B, B, -B, B, -B, B};
  const long long wantOld[8] = {B, -B, -B, B, B, -B, -B, B};
  long long o[8] = {};
  long long *d, *dold;
  hipMalloc(&d, sizeof h);
  hipMalloc(&dold, sizeof o);
  hipMemcpy(d, h, sizeof h, hipMemcpyHostToDevice);
  k<<<1, 1>>>(d, dold);
  hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  hipMemcpy(o, dold, sizeof o, hipMemcpyDeviceToHost);
  bool ok = true;
  for (int i = 0; i < 8; i++)
    ok &= h[i] == wantNew[i] && o[i] == wantOld[i];
  puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
