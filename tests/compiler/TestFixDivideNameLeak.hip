// chipStar's headers must not declare a global divide(): user code may use the name.
#include <hip/hip_runtime.h>
enum Operation { add, divide };
__global__ void k(int *o) { *o = divide; }
