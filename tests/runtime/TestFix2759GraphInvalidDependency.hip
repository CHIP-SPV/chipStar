// Regression test for #2759: hipGraphAdd*Node must return hipErrorInvalidValue
// for null, foreign and duplicate dependencies instead of crashing.
#include <hip/hip_runtime_api.h>
#include <iostream>

int main() {
  hipGraph_t g, other;
  if (hipGraphCreate(&g, 0) != hipSuccess ||
      hipGraphCreate(&other, 0) != hipSuccess)
    return 1;

  hipGraphNode_t a, f, n;
  if (hipGraphAddEmptyNode(&a, g, nullptr, 0) != hipSuccess ||
      hipGraphAddEmptyNode(&f, other, nullptr, 0) != hipSuccess)
    return 2;

  hipGraphNode_t foreign[] = {f};
  if (hipGraphAddEmptyNode(&n, g, foreign, 1) != hipErrorInvalidValue)
    return 3;

  hipGraphNode_t dup[] = {a, a};
  if (hipGraphAddEmptyNode(&n, g, dup, 2) != hipErrorInvalidValue)
    return 4;

  hipGraphNode_t null[] = {nullptr};
  if (hipGraphAddEmptyNode(&n, g, null, 1) != hipErrorInvalidValue)
    return 5;

  hipGraphNode_t bogus[] = {(hipGraphNode_t)0x10};
  if (hipGraphAddEmptyNode(&n, g, bogus, 1) != hipErrorInvalidValue)
    return 6;

  void *buf;
  if (hipMalloc(&buf, 64) != hipSuccess)
    return 7;
  if (hipGraphAddMemcpyNode1D(&n, g, foreign, 1, buf, buf, 64,
                              hipMemcpyDeviceToDevice) != hipErrorInvalidValue)
    return 8;

  hipGraphNode_t ok[] = {a};
  if (hipGraphAddEmptyNode(&n, g, ok, 1) != hipSuccess)
    return 9;

  (void)hipFree(buf);
  std::cout << "PASSED\n";
  return 0;
}
