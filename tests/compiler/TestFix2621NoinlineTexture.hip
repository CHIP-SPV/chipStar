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

#ifdef NO_CALL
// The constructor's C1 alias must not keep this uncalled C2 alive.
struct Ctor {
  float V;
  __device__ Ctor(hipTextureObject_t Tex, int I);
};
__device__ Ctor::Ctor(hipTextureObject_t Tex, int I) {
  V = tex1Dfetch<float>(Tex, I);
}
#endif
