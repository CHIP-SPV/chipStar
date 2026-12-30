// A function pointer stored in device memory can be stored, null checked and called.
#include <hip/hip_runtime.h>
#include <cstdio>
struct vt_t { void (*f)(int *); };
struct fe_t { vt_t *func; };
__device__ void one(int *o) { *o += 1; }
__global__ void init(vt_t *v, int set) {
  if (set)
    v->f = one;
  else
    v->f = nullptr;
}
__global__ void clear(vt_t *v) { v->f = nullptr; }
__global__ void k(fe_t *fe, int *out) {
  *out = 1;
  if (fe->func->f)
    fe->func->f(out);
}
int main() {
  vt_t *v;
  fe_t *fe;
  int *out, got[2] = {0, 0};
  (void)hipMalloc(&v, sizeof *v);
  (void)hipMalloc(&fe, sizeof *fe);
  (void)hipMalloc(&out, sizeof *out);
  (void)hipMemcpy(&fe->func, &v, sizeof v, hipMemcpyHostToDevice);
  for (int set = 0; set < 2; set++) {
    clear<<<1, 1>>>(v);
    init<<<1, 1>>>(v, set);
    k<<<1, 1>>>(fe, out);
    (void)hipMemcpy(&got[set], out, 4, hipMemcpyDeviceToHost);
  }
  bool ok = hipDeviceSynchronize() == hipSuccess && got[0] == 1 && got[1] == 2;
  printf("%s %d %d\n", ok ? "PASS" : "FAIL", got[0], got[1]);
  return !ok;
}
