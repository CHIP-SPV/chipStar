// https://github.com/CHIP-SPV/chipStar/issues/2947: calls through function
// pointers, taken from a __device__ global as GAMER does.
#include <hip/hip_runtime.h>
#include <cstdio>

typedef float (*Fn)(float);
__device__ __noinline__ float twice(float X) { return 2 * X; }
__device__ __noinline__ float square(float X) { return X * X; }
__device__ Fn Twice = twice;
__device__ Fn Square = square;
// No function of this type has its address taken, as with AMReX's user
// registered functions.
typedef float (*Fn2)(float, float);
__device__ Fn2 Unregistered = nullptr;

struct Table {
  const float *In;
  Fn F;
};

__device__ __noinline__ float apply(Fn F, float X) { return F(X); }

__global__ void direct(float *Out, const float *In, Fn F) {
  int I = threadIdx.x;
  Out[I] = F(In[I]);
}
__global__ void member(float *Out, Table T) {
  int I = threadIdx.x;
  Out[I] = T.F(T.In[I]);
}
__global__ void helper(float *Out, const float *In, Fn F, Fn G) {
  int I = threadIdx.x;
  Out[I] = apply(F, In[I]) + apply(G, F(In[I]));
}
__global__ void guarded(float *Out, const float *In) {
  int I = threadIdx.x;
  Out[I] = Unregistered ? Unregistered(In[I], 1.f) : In[I];
}

constexpr int N = 4;
float *DIn, *DOut;

static bool check(const char *Name, float A, float B, float C, float D) {
  float Got[N] = {0};
  if (hipMemcpy(Got, DOut, sizeof(Got), hipMemcpyDeviceToHost))
    return false;
  float Want[N] = {A, B, C, D};
  for (int I = 0; I < N; ++I)
    if (Got[I] != Want[I]) {
      printf("FAIL %s[%d]: %g, expected %g\n", Name, I, Got[I], Want[I]);
      return false;
    }
  return true;
}

int main() {
  float In[N] = {1, 2, 3, 4};
  Fn HTwice, HSquare;
  if (hipMalloc(&DIn, sizeof(In)) || hipMalloc(&DOut, sizeof(In)) ||
      hipMemcpy(DIn, In, sizeof(In), hipMemcpyHostToDevice) ||
      hipMemcpyFromSymbol(&HTwice, HIP_SYMBOL(Twice), sizeof(Fn)) ||
      hipMemcpyFromSymbol(&HSquare, HIP_SYMBOL(Square), sizeof(Fn)))
    return 1;

  direct<<<1, N>>>(DOut, DIn, HTwice);
  if (!check("direct twice", 2, 4, 6, 8))
    return 1;
  direct<<<1, N>>>(DOut, DIn, HSquare);
  if (!check("direct square", 1, 4, 9, 16))
    return 1;
  member<<<1, N>>>(DOut, Table{DIn, HSquare});
  if (!check("member", 1, 4, 9, 16))
    return 1;
  helper<<<1, N>>>(DOut, DIn, HSquare, HTwice);
  if (!check("helper", 3, 12, 27, 48))
    return 1;
  guarded<<<1, N>>>(DOut, DIn);
  if (!check("guarded", 1, 2, 3, 4))
    return 1;
  puts("PASS");
  return 0;
}
