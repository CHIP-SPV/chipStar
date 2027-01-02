// https://github.com/CHIP-SPV/chipStar/issues/3230: min/max of long long.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>

// Host code must keep compiling with std::min in scope.
__host__ __device__ long long clampll(long long v, long long hi) {
  using namespace std;
  return min(v, hi);
}

__global__ void k(long long *p, unsigned long long *u) {
  long long a = p[0], b = p[1], n = p[2], *r = p + 3;
  unsigned long long ua = a, ub = b;
  r[0] = min(a, b), r[1] = max(a, b), r[2] = min(b, n), r[3] = max(b, n);
  r[4] = clampll(b, a);
  u[0] = min(ua, b), u[1] = max(ua, b), u[2] = min(n, ub), u[3] = max(n, ub);
}

int main() {
  constexpr long long A = (1LL << 60) + 1, B = (1LL << 60) + 3, N = -3;
  long long h[8] = {A, B, N}, *d;
  unsigned long long o[4] = {}, *u;
  if (hipMalloc(&d, sizeof h) || hipMalloc(&u, sizeof o) ||
      hipMemcpy(d, h, sizeof h, hipMemcpyHostToDevice))
    return 1;
  k<<<1, 1>>>(d, u);
  if (hipGetLastError() || hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost) ||
      hipMemcpy(o, u, sizeof o, hipMemcpyDeviceToHost))
    return 1;
  bool ok = h[3] == A && h[4] == B && h[5] == N && h[6] == B && o[0] == A &&
            o[1] == B && o[2] == B && o[3] == (unsigned long long)N &&
            h[7] == A && clampll(B, A) == A;
  puts(ok ? "PASSED" : "FAILED");
  return ok ? 0 : 1;
}
