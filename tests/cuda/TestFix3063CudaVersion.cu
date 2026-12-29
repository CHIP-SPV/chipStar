#include <cuda.h>

#ifndef CUDA_VERSION
#  error "CUDA_VERSION is not defined by cuda.h"
#endif

#ifdef EXPECT_COMMAND_LINE_VALUE
#  if CUDA_VERSION != 1234
#    error "-DCUDA_VERSION on the command line was overridden by cuda.h"
#  endif
#else
#  if CUDA_VERSION != CUDART_VERSION
#    error "CUDA_VERSION differs from CUDART_VERSION"
#  endif
#  if CUDA_VERSION < 5000
#    error "CUDA_VERSION is below 5000"
#  endif
#endif

int main() { return 0; }
