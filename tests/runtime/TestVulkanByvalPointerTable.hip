// A kernel argument struct holding an array of pointers that the kernel
// indexes at run time (SIMULATeQCD's halo extraction, chipStar#2781).
#include <hip/hip_runtime.h>
#include <cstdio>

constexpr int Tables = 80, Len = 10, N = Tables * Len;

struct Extract {
  const double *Src;
  double *Ptr[Tables];
  size_t Sz[Tables];
  __device__ void operator()(int Site, int T) const {
    Ptr[T][(Site / Tables) % Sz[T]] = Src[Site];
  }
};

template <class F> __global__ void run(F Fn, int Count) {
  int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < Count)
    Fn(I, I % Tables);
}

int main() {
  double *Src, *Buf;
  static double H[N], R[N];
  for (int I = 0; I < N; I++)
    H[I] = I;
  bool Ok = hipMalloc(&Src, sizeof(H)) == hipSuccess &&
            hipMalloc(&Buf, sizeof(R)) == hipSuccess &&
            hipMemcpy(Src, H, sizeof(H), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemset(Buf, 0, sizeof(R)) == hipSuccess;
  Extract E;
  E.Src = Src;
  for (int T = 0; T < Tables; T++) {
    E.Ptr[T] = Buf + T * Len;
    E.Sz[T] = Len;
  }
  run<<<8, 100>>>(E, N);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(R, Buf, sizeof(R), hipMemcpyDeviceToHost) == hipSuccess;
  // Site Q * Tables + T lands in table T at index Q.
  for (int J = 0; J < N; J++)
    Ok = Ok && R[J] == (J % Len) * Tables + J / Len;
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
