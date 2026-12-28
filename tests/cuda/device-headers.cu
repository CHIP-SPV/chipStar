#include <device_launch_parameters.h>
#include <device_functions.h>
__global__ void k(int *p) { p[threadIdx.x] = blockIdx.x; }
