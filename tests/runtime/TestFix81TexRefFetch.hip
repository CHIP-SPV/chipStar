// https://github.com/CHIP-SPV/chipStar/issues/81
#include <hip/hip_runtime.h>
#include <cstdio>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  printf("FAIL: %s = %s\n", #x, hipGetErrorName(e_)); return 1; } } while (0)
// LAMMPS lib/gpu/lal_pre_cuda_hip.h
#define _texture(name, type) texture<type> name
#define fetch4(ans, i, pos_tex) ans = tex1Dfetch(pos_tex, i);
_texture(pos_tex, float4);

constexpr int N = 64;

__global__ void k(float4 *out) {
  int i = threadIdx.x;
  float4 ix; fetch4(ix, i, pos_tex);
  out[i] = ix;
}

static int run(float4 *Tex, float Base) {
  float4 *O, R[N];
  size_t Off = 1;
  CHECK(hipMalloc(&O, sizeof(R)));
  CHECK(hipBindTexture(&Off, pos_tex, Tex, N * sizeof(float4)));
  k<<<1, N>>>(O);
  CHECK(hipMemcpy(R, O, sizeof(R), hipMemcpyDeviceToHost));
  CHECK(hipFree(O));
  int Bad = Off != 0;
  for (int i = 0; i < N; i++)
    Bad += R[i].x != Base + i || R[i].y != Base + i + .25f ||
           R[i].z != Base + i + .5f || R[i].w != Base + i + .75f;
  return Bad;
}

int main() {
  float4 H[2][N], *T[2];
  for (int b = 0; b < 2; b++) {
    for (int i = 0; i < N; i++)
      H[b][i] = make_float4(b * 100 + i, b * 100 + i + .25f,
                            b * 100 + i + .5f, b * 100 + i + .75f);
    CHECK(hipMalloc(&T[b], sizeof(H[b])));
    CHECK(hipMemcpy(T[b], H[b], sizeof(H[b]), hipMemcpyHostToDevice));
  }
  int Bad = run(T[0], 0) + run(T[1], 100); // second bind replaces the first
  CHECK(hipUnbindTexture(pos_tex));
  CHECK(hipFree(T[0]));
  CHECK(hipFree(T[1]));
  puts(Bad ? "FAIL" : "PASS");
  return Bad != 0;
}
