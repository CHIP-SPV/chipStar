// sharedMemPerMultiprocessor must be reported (equal to
// maxSharedMemoryPerMultiProcessor) by both the props struct and the
// attribute query.

#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
  hipDeviceProp_t Props;
  if (hipGetDeviceProperties(&Props, 0) != hipSuccess)
    return 1;
  int Attr = 0;
  if (hipDeviceGetAttribute(&Attr, hipDeviceAttributeSharedMemPerMultiprocessor,
                            0) != hipSuccess)
    return 1;
  if (Props.sharedMemPerMultiprocessor == 0 ||
      Props.sharedMemPerMultiprocessor !=
          Props.maxSharedMemoryPerMultiProcessor ||
      (size_t)Attr != Props.maxSharedMemoryPerMultiProcessor) {
    printf("FAIL: perMP=%zu attr=%d maxPerMP=%zu\n",
           Props.sharedMemPerMultiprocessor, Attr,
           Props.maxSharedMemoryPerMultiProcessor);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
