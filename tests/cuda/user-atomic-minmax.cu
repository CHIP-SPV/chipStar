// CUDA has no float/double atomicMin/atomicMax; user code may define them.
__device__ double atomicMin(double *a, double v) { return v; }
__device__ double atomicMax(double *a, double v) { return v; }
__device__ float atomicMin(float *a, float v) { return v; }
__device__ float atomicMax(float *a, float v) { return v; }
__global__ void k(double *p, float *q, int *i, unsigned long long *u) {
  atomicMin(p, 1.0);
  atomicMax(p, 1.0);
  atomicMin(q, 1.0f);
  atomicMax(q, 1.0f);
  atomicMin(i, 1);
  atomicMax(u, 1ull);
}
