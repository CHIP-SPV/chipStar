// Fails clSetKernelArg with CL_OUT_OF_RESOURCES while CLSETKERNELARG_FAIL is set.
#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

extern "C" int clSetKernelArg(void *Kernel, unsigned Index, size_t Size,
                              const void *Value) {
  if (getenv("CLSETKERNELARG_FAIL")) {
    std::fprintf(stderr, "interposer: failing clSetKernelArg\n");
    setenv("CLSETKERNELARG_FAILED", "1", 1);
    return -5; // CL_OUT_OF_RESOURCES
  }
  using Fn = int (*)(void *, unsigned, size_t, const void *);
  static auto Real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "clSetKernelArg"));
  return Real(Kernel, Index, Size, Value);
}
