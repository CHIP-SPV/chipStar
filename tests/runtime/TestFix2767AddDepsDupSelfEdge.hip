// Reproduces: https://github.com/CHIP-SPV/chipStar/issues/2767 (self and duplicate edges returned hipSuccess)
#include <hip/hip_runtime_api.h>
#include <iostream>

#define CHECK(c)                                                               \
  if (!(c)) {                                                                  \
    std::cout << "FAIL: " #c " (line " << __LINE__ << ")\n";                   \
    return 1;                                                                  \
  }

int main() {
  hipGraph_t g;
  CHECK(hipGraphCreate(&g, 0) == hipSuccess);
  hipGraphNode_t A, B;
  CHECK(hipGraphAddEmptyNode(&A, g, nullptr, 0) == hipSuccess);
  CHECK(hipGraphAddEmptyNode(&B, g, nullptr, 0) == hipSuccess);

  CHECK(hipGraphAddDependencies(g, &A, nullptr, 1) == hipErrorInvalidValue);
  CHECK(hipGraphAddDependencies(g, nullptr, &A, 1) == hipErrorInvalidValue);
  CHECK(hipGraphAddDependencies(g, nullptr, nullptr, 1) == hipErrorInvalidValue);
  CHECK(hipGraphAddDependencies(g, &A, &A, 1) == hipErrorInvalidValue);
  CHECK(hipGraphAddDependencies(g, &A, &B, 1) == hipSuccess);
  CHECK(hipGraphAddDependencies(g, &A, &B, 1) == hipErrorInvalidValue);

  size_t N = 0;
  CHECK(hipGraphNodeGetDependencies(B, nullptr, &N) == hipSuccess);
  CHECK(N == 1);

  hipGraphDestroy(g);
  std::cout << "PASS\n";
  return 0;
}
