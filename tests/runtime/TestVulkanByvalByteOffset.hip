// A by-value kernel argument struct read through a char pointer at a byte
// offset known only at run time (WarpX, chipStar#2890).
#include <hip/hip_runtime.h>
#include <cstdio>

struct Args {
  int M;
  float F[200]; // Past the size from which the backend copies the argument.
  int N;
};

__global__ void k(Args A, float *O) {
  long Off = sizeof(int) + sizeof(float) * threadIdx.x; // byte offset of F[i]
  O[threadIdx.x] =
      *(const float *)((const char *)&A + Off) + A.M + A.N;
}

int main() {
  Args A = {100, {1, 2, 3, 4}, 1000};
  float H[4] = {}, *D;
  bool Ok = hipMalloc(&D, sizeof(H)) == hipSuccess;
  k<<<1, 4>>>(A, D);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(H, D, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  for (int I = 0; I < 4; I++)
    Ok = Ok && H[I] == 1101 + I;
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
