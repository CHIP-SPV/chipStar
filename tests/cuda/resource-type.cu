// chipStar#2636: cudaResourceType and its enumerators must exist.
#include <cuda_runtime.h>

static_assert(cudaResourceTypeArray == 0x00, "");
static_assert(cudaResourceTypeMipmappedArray == 0x01, "");
static_assert(cudaResourceTypeLinear == 0x02, "");
static_assert(cudaResourceTypePitch2D == 0x03, "");

cudaResourceType T1 = cudaResourceTypeArray;
enum cudaResourceType T2 = cudaResourceTypePitch2D;

void fill(cudaResourceDesc &rd) { rd.resType = cudaResourceTypeLinear; }
