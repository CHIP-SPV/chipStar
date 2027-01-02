#include <cuda_runtime.h>
#include <type_traits>

// cudaDeviceProp must be hipDeviceProp_t itself, so no field is hidden.
static_assert(std::is_same<cudaDeviceProp, hipDeviceProp_t>::value,
              "cudaDeviceProp is not hipDeviceProp_t");

int main() {
  struct cudaDeviceProp Prop;
  int Dev = 0;
  (void)cudaGetDeviceProperties(&Prop, 0);
  (void)cudaChooseDevice(&Dev, &Prop);
  return Prop.unifiedAddressing;
}
