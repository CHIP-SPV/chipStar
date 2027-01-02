// Compile only: CUdeviceptr is an unsigned integer, as in CUDA.
#include <cuda.h>
#include <type_traits>

static_assert(std::is_unsigned<CUdeviceptr>::value &&
                  sizeof(CUdeviceptr) == sizeof(void *),
              "CUdeviceptr");

// Two overloads: CUdeviceptr is not void *.
static void take(void *) {}
static void take(CUdeviceptr) {}

void copies(CUmodule Module, CUstream Stream) {
  float *P = nullptr;
  cudaMalloc(&P, 128);
  CUdeviceptr Ptr = reinterpret_cast<CUdeviceptr>(P);
  take(Ptr + 16);
  take(reinterpret_cast<float *>(Ptr));

  const int In[4] = {1, 2, 3, 4};
  int Out[4];
  cuMemcpyHtoD(Ptr + 16, In, sizeof In);
  cuMemcpyHtoDAsync(Ptr + 32, In, sizeof In, Stream);
  cuMemcpyDtoD(Ptr + 48, Ptr + 16, sizeof In);
  cuMemcpyDtoDAsync(Ptr + 64, Ptr + 32, sizeof In, Stream);
  cuMemcpyDtoH(Out, Ptr + 48, sizeof Out);
  cuMemcpyDtoHAsync(Out, Ptr + 64, sizeof Out, Stream);

  CUdeviceptr Global;
  size_t Bytes;
  cuModuleGetGlobal(&Global, &Bytes, Module, "Global");
}
