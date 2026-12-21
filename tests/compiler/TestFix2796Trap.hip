// Regression test for issue #2796: __trap() must be declared in device code.
#include <hip/hip_runtime.h>
__global__ void K(int *P) { if (*P < 0) __trap(); }
