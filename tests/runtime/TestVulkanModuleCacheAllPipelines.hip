// The module cache must keep the pipelines of every kernel, not only the first.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

__global__ void first(int *P) { *P += 1; }
__global__ void second(int *P) { *P *= 3; }

#define CHECK(C)                                                               \
  if (!(C))                                                                    \
  return std::puts("failed: " #C), 1

static uintmax_t cacheBytes(const std::filesystem::path &Dir) {
  uintmax_t Sum = 0;
  if (!std::filesystem::exists(Dir))
    return Sum;
  for (auto &E : std::filesystem::recursive_directory_iterator(Dir))
    if (E.is_regular_file())
      Sum += E.file_size();
  return Sum;
}

int main() {
  const char *Dir = std::getenv("CHIP_MODULE_CACHE_DIR");
  CHECK(Dir);
  std::filesystem::remove_all(Dir);
  int *P;
  CHECK(hipMallocManaged(&P, sizeof(int)) == hipSuccess);
  *P = 1;
  first<<<1, 1>>>(P);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  uintmax_t AfterFirst = cacheBytes(Dir);
  CHECK(AfterFirst > 0);
  second<<<1, 1>>>(P);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(*P == 6);
  CHECK(cacheBytes(Dir) > AfterFirst);
  std::puts("PASS");
  return 0;
}
