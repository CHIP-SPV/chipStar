// https://github.com/CHIP-SPV/chipStar/issues/3219: the 64-bit atomics that
// were missing.
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr long long B = 1LL << 40;
constexpr long long V = 3 * B + (1LL << 36) + 6;

__global__ void k(long long *p, long long *old) {
  old[0] = atomicMin_block(p + 0, -B);
  old[1] = atomicMax_block(p + 1, B);
  old[2] = atomicAnd(p + 2, V);
  old[3] = atomicAnd_system(p + 3, V);
  old[4] = atomicAnd_block(p + 4, V);
  old[5] = atomicOr(p + 5, V);
  old[6] = atomicOr_system(p + 6, V);
  old[7] = atomicOr_block(p + 7, V);
  old[8] = atomicXor(p + 8, V);
  old[9] = atomicXor_system(p + 9, V);
  old[10] = atomicXor_block(p + 10, V);
  auto *u = reinterpret_cast<unsigned long long *>(p);
  old[11] = atomicMin_system(u + 11, B);
  old[12] = atomicMax_system(u + 12, -B);
}

int main() {
  constexpr long long A = 5 - B;
  long long h[13] = {B, -B, A, A, A, A, A, A, A, A, A, -B, B};
  const long long wantOld[13] = {B, -B, A, A, A, A, A, A, A, A, A, -B, B};
  const long long wantNew[13] = {-B,    B,     A & V, A & V, A & V,
                                 A | V, A | V, A | V, A ^ V, A ^ V,
                                 A ^ V, B,     -B};
  long long o[13] = {};
  long long *d, *dold;
  hipMalloc(&d, sizeof h);
  hipMalloc(&dold, sizeof o);
  hipMemcpy(d, h, sizeof h, hipMemcpyHostToDevice);
  k<<<1, 1>>>(d, dold);
  hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  hipMemcpy(o, dold, sizeof o, hipMemcpyDeviceToHost);
  bool ok = true;
  for (int i = 0; i < 13; i++)
    ok &= h[i] == wantNew[i] && o[i] == wantOld[i];
  puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
