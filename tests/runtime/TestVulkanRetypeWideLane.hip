// A double2 stored into a private unsigned array at a dynamic index reads back
// word by word.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void k(unsigned *o, int i, double a, double b) {
  unsigned buf[128];
  for (int j = 0; j < 128; j++)
    buf[j] = o[j];
  *reinterpret_cast<double2 *>(&buf[(i & 31) * 4]) = make_double2(a, b);
  for (int j = 0; j < 4; j++)
    o[128 + j] = buf[(i & 31) * 4 + j];
  o[132] = buf[(i & 31) * 4 + (i & 3)];
}

int main() {
  unsigned h[133] = {};
  unsigned *d;
  if (hipMalloc(&d, sizeof h) != hipSuccess)
    return 1;
  hipMemcpy(d, h, sizeof h, hipMemcpyHostToDevice);
  double a = 1.5, b = -2.25;
  int i = 37;
  k<<<1, 1>>>(d, i, a, b);
  hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  unsigned e[4];
  memcpy(e, &a, 8);
  memcpy(e + 2, &b, 8);
  unsigned Bad = 0;
  for (int j = 0; j < 4; j++)
    Bad += h[128 + j] != e[j];
  Bad += h[132] != e[i & 3];
  hipFree(d);
  printf("%u wrong\n%s\n", Bad, Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
