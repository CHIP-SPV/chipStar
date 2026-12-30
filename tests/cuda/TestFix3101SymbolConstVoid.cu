// cuda*Symbol with a const void * argument: the address itself is the symbol.
#include <cstdio>
#include <cuda_runtime.h>

__device__ int Var;
__global__ void inc() { Var += 1; }

static cudaError_t put(const void *S, const void *Src) {
  return cudaMemcpyToSymbol(S, Src, 4);
}
static cudaError_t putAsync(const void *S, const void *Src) {
  return cudaMemcpyToSymbolAsync(S, Src, 4, 0, cudaMemcpyHostToDevice, 0);
}
static cudaError_t get(void *Dst, const void *S) {
  return cudaMemcpyFromSymbol(Dst, S, 4);
}
static cudaError_t getAsync(void *Dst, const void *S) {
  return cudaMemcpyFromSymbolAsync(Dst, S, 4, 0, cudaMemcpyDeviceToHost, 0);
}
static cudaError_t addr(void **P, const void *S) {
  return cudaGetSymbolAddress(P, S);
}
static cudaError_t size(size_t *Sz, const void *S) {
  return cudaGetSymbolSize(Sz, S);
}

static int failures = 0;
static void check(const char *What, cudaError_t E) {
  if (E != cudaSuccess) {
    printf("FAIL %s: %s\n", What, cudaGetErrorString(E));
    ++failures;
  }
}
static void expect(const char *What, long Got, long Want) {
  if (Got != Want) {
    printf("FAIL %s: got %ld, expected %ld\n", What, Got, Want);
    ++failures;
  }
}

int main() {
  int V = 41, R = 0;
  void *P = nullptr;
  size_t Sz = 0;

  check("put", put(&Var, &V));
  inc<<<1, 1>>>();
  check("get", get(&R, &Var));
  expect("get value", R, 42);

  check("putAsync", putAsync(&Var, &V));
  check("sync", cudaDeviceSynchronize());
  inc<<<1, 1>>>();
  R = 0;
  check("getAsync", getAsync(&R, &Var));
  check("sync", cudaDeviceSynchronize());
  expect("getAsync value", R, 42);

  check("addr", addr(&P, &Var));
  expect("addr non-null", P != nullptr, 1);
  R = 0;
  check("memcpy via addr", cudaMemcpy(&R, P, 4, cudaMemcpyDeviceToHost));
  expect("value via addr", R, 42);

  check("size", size(&Sz, &Var));
  expect("size", (long)Sz, 4);

  // The variable itself still takes the template path.
  V = 7;
  check("direct put", cudaMemcpyToSymbol(Var, &V, 4));
  R = 0;
  check("direct get", cudaMemcpyFromSymbol(&R, Var, 4));
  expect("direct value", R, 7);

  puts(failures ? "FAIL" : "PASS");
  return failures != 0;
}
