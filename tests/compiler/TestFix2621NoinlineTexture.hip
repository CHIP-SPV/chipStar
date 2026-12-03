// https://github.com/CHIP-SPV/chipStar/issues/2621
#include <hip/hip_runtime.h>

struct Holder {
  hipTextureObject_t Tex;
  int Off;
};

__device__ HELPER_ATTR float fetchHelper(Holder H, int I) {
  return tex1Dfetch<float>(H.Tex, I + H.Off);
}

__global__ void k(float *Out, hipTextureObject_t Tex) {
#ifndef NO_CALL
  Holder H{Tex, 0};
  Out[threadIdx.x] = fetchHelper(H, threadIdx.x);
#endif
}
