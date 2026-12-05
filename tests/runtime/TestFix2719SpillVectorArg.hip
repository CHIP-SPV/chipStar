// Reproducer for CHIP-SPV/chipStar#2719: spilling a vector-typed kernel
// parameter aborted the compiler ("Calling a function with a bad signature!").
#include <hip/hip_runtime.h>
#include <cstdio>

typedef float V3 __attribute__((ext_vector_type(3)));
typedef float V4 __attribute__((ext_vector_type(4)));

struct Big {
  int Arr[300]; // Pushes the parameter list over the 1024 byte limit.
};

__global__ void k(float *Out, V3 V, V4 W, Big B, int I) {
  Out[0] = V.x;
  Out[1] = V.y;
  Out[2] = V.z;
  Out[3] = W.x;
  Out[4] = W.y;
  Out[5] = W.z;
  Out[6] = W.w;
  Out[7] = B.Arr[0] + B.Arr[299];
  Out[8] = I;
}

int main() {
  float *Out;
  (void)hipMalloc(&Out, 9 * sizeof(float));
  V3 V = {1, 2, 3};
  V4 W = {4, 5, 6, 7};
  Big B;
  for (int i = 0; i < 300; i++)
    B.Arr[i] = i == 0 ? 3 : (i == 299 ? 5 : 0);
  k<<<1, 1>>>(Out, V, W, B, 9);
  float H[9];
  (void)hipMemcpy(H, Out, sizeof(H), hipMemcpyDeviceToHost);
  (void)hipFree(Out);
  for (int i = 0; i < 9; i++)
    if (H[i] != i + 1) {
      printf("FAIL: Out[%d] = %f\n", i, H[i]);
      return 1;
    }
  printf("PASS\n");
  return 0;
}
