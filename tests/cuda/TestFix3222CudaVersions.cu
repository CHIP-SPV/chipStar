#include <cuda_runtime.h>

int main() {
  int D = 0, R = 0;
  bool Ok = cudaDriverGetVersion(&D) == cudaSuccess && D == CUDART_VERSION &&
            cudaRuntimeGetVersion(&R) == cudaSuccess && R == CUDART_VERSION &&
            cudaDriverGetVersion(nullptr) == cudaErrorInvalidValue &&
            cudaRuntimeGetVersion(nullptr) == cudaErrorInvalidValue;
  return Ok ? 0 : 1;
}
