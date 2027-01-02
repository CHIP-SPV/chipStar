#include <cuda_runtime.h>
#include <type_traits>

typedef cudaError_t (*CopyFn)(void *, const void *, size_t, enum cudaMemcpyKind);

struct S {
  enum cudaMemcpyKind kind;
};

template <enum cudaMemcpyKind K> struct T {
  static constexpr cudaMemcpyKind value = K;
};

template <typename E> constexpr bool isKind() {
  return std::is_same<E, enum cudaMemcpyKind>::value &&
         std::is_same<E, cudaMemcpyKind>::value;
}
static_assert(isKind<cudaMemcpyKind>(), "");
static_assert(T<cudaMemcpyDeviceToHost>::value == cudaMemcpyDeviceToHost, "");
static_assert(cudaMemcpyHostToHost == 0 && cudaMemcpyHostToDevice == 1 &&
                  cudaMemcpyDeviceToHost == 2 && cudaMemcpyDeviceToDevice == 3 &&
                  cudaMemcpyDefault == 4,
              "");

cudaError_t f(void *d, void *s) {
  enum cudaMemcpyKind k = cudaMemcpyHostToDevice;
  cudaMemcpyKind k2 = cudaMemcpyDeviceToHost;
  S st = {k2};
  CopyFn fn = cudaMemcpy;
  cudaMemcpy3DParms p = {};
  p.kind = k;
  cudaError_t e = cudaMemcpy(d, s, 4, k);
  return e != cudaSuccess ? e : fn(d, s, 4, st.kind);
}
