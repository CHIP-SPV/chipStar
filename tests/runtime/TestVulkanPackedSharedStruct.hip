// A packed struct with bitfields in shared memory: one member store carries
// alignment 1 although its offset is aligned (chipStar#2863, cuSZ).
#include <hip/hip_runtime.h>
#include <cstdio>

struct H {
  union {
    unsigned t;
    struct {
      unsigned n : 12, m : 8, id : 5, d : 7;
    };
  };
  unsigned entry : 32;
} __attribute__((packed));

__global__ void k(const H *In, H *Out) {
  __shared__ H S;
  if (threadIdx.x == 0)
    S = {};
  __syncthreads();
  if (threadIdx.x == 0) {
    S.n = In[0].n;
    S.id = 3;
  }
  __syncthreads();
  if (threadIdx.x == 1)
    S.entry = 7;
  __syncthreads();
  if (threadIdx.x == 0)
    Out[0] = S;
}

int main() {
  H Host = {}, R = {};
  Host.n = 5;
  H *In, *Out;
  bool Ok = hipMalloc(&In, sizeof(H)) == hipSuccess &&
            hipMalloc(&Out, sizeof(H)) == hipSuccess &&
            hipMemcpy(In, &Host, sizeof(H), hipMemcpyHostToDevice) == hipSuccess;
  k<<<1, 64>>>(In, Out);
  Ok = Ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(&R, Out, sizeof(H), hipMemcpyDeviceToHost) == hipSuccess;
  Ok = Ok && R.n == 5 && R.id == 3 && R.entry == 7;
  puts(Ok ? "PASS" : "FAIL");
  return !Ok;
}
