#include <cuda_runtime.h>

void test(cudaStream_t s, cudaMemPool_t pool) {
  void *h;
  void *v;
  float *f;
  size_t pitch;
  cudaMallocHost(&h, 64);
  cudaHostGetDevicePointer(&f, h, 0);
  cudaHostGetDevicePointer(&v, h, 0);

  cudaMallocAsync(&f, 64, s);
  cudaMallocAsync(&v, 64, s);
  cudaMallocAsync(&f, 64, 0);
  cudaMallocAsync(&v, 64, 0);
  cudaMallocAsync(&f, 64, pool, s);
  cudaMallocAsync(&v, 64, pool, s);
  cudaMallocFromPoolAsync(&f, 64, pool, s);
  cudaMallocFromPoolAsync(&v, 64, pool, s);
  cudaMallocPitch(&f, &pitch, 64, 4);
  cudaMallocPitch(&v, &pitch, 64, 4);
}
