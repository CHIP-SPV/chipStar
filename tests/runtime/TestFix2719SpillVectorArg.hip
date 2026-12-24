// Reproducer for CHIP-SPV/chipStar#2719: spilling a vector-typed kernel
// parameter aborted the compiler ("Calling a function with a bad signature!").
#include <hip/hip_runtime.h>
#include <cstdio>

typedef float V4 __attribute__((ext_vector_type(4)));

struct Big {
  int Arr[300]; // Pushes the parameter list over the 1024 byte limit.
};

__global__ void k(float *Out, V4 W, Big B, int I) {
  Out[0] = W.x;
  Out[1] = W.y;
  Out[2] = W.z;
  Out[3] = W.w;
  Out[4] = B.Arr[0] + B.Arr[299];
  Out[5] = I;
}

int main() {
  float *Out;
  (void)hipMalloc(&Out, 6 * sizeof(float));
  V4 W = {1, 2, 3, 4};
  Big B;
  for (int i = 0; i < 300; i++)
    B.Arr[i] = i == 0 ? 2 : (i == 299 ? 3 : 0);
  k<<<1, 1>>>(Out, W, B, 6);
  float H[6];
  (void)hipMemcpy(H, Out, sizeof(H), hipMemcpyDeviceToHost);
  (void)hipFree(Out);
  for (int i = 0; i < 6; i++)
    if (H[i] != i + 1) {
      printf("FAIL: Out[%d] = %f\n", i, H[i]);
      return 1;
    }
  printf("PASS\n");
  return 0;
}
