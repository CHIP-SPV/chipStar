// hipGraphAddDependencies rejects a null graph with hipErrorInvalidValue.
#include <hip/hip_runtime_api.h>
#include <cstdio>

#define CHECK(x)                                                               \
  do {                                                                         \
    hipError_t Err = (x);                                                      \
    if (Err != hipSuccess) {                                                   \
      printf("FAIL: %s returned %d (%s)\n", #x, Err, hipGetErrorName(Err));    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  hipGraph_t Graph;
  CHECK(hipGraphCreate(&Graph, 0));
  hipGraphNode_t A, B;
  CHECK(hipGraphAddEmptyNode(&A, Graph, nullptr, 0));
  CHECK(hipGraphAddEmptyNode(&B, Graph, nullptr, 0));
  hipError_t Err = hipGraphAddDependencies(nullptr, &A, &B, 1);
  if (Err != hipErrorInvalidValue) {
    printf("FAIL: null graph returned %d, expected hipErrorInvalidValue\n", Err);
    return 1;
  }
  CHECK(hipGraphDestroy(Graph));
  printf("PASSED\n");
  return 0;
}
