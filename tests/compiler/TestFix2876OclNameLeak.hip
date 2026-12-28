// chipStar's headers must not declare global hadd/mul24/mul_hi/rhadd (#2876).
#include <hip/hip_runtime.h>
enum Operation { hadd, mul24, mul_hi, rhadd };
__global__ void k(int *o, unsigned *u) {
  *o = __hadd(*o, mul24) + __mul24(*o, hadd) + __mulhi(*o, mul_hi) +
       __rhadd(*o, rhadd);
  *u = __uhadd(*u, *u) + __umul24(*u, *u) + __umulhi(*u, *u) +
       __urhadd(*u, *u);
}
