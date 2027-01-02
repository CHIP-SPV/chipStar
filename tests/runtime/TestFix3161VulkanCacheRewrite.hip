// https://github.com/CHIP-SPV/chipStar/issues/3161: a warm run must not rewrite
// the module cache when the driver under-reports its size right after loading.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <map>
#include <string>

struct CacheInfo {
  uint32_t SType;
  const void *Next;
  uint32_t Flags;
  size_t InitialDataSize;
  const void *InitialData;
};

static bool Loaded = false;
// What each cache was created from.
static std::map<uint64_t, std::string> Initial;

extern "C" int vkCreatePipelineCache(void *D, const CacheInfo *Ci,
                                     const void *A, void *Out) {
  static auto Real = (int (*)(void *, const CacheInfo *, const void *, void *))
      dlsym(RTLD_NEXT, "vkCreatePipelineCache");
  Loaded = Ci->InitialDataSize > 0;
  int R = Real(D, Ci, A, Out);
  if (R == 0 && Loaded)
    Initial[*static_cast<uint64_t *>(Out)].assign(
        static_cast<const char *>(Ci->InitialData), Ci->InitialDataSize);
  return R;
}

// As RADV may: a few bytes short on the first query after loading, then the
// loaded bytes. Other drivers may reorder them, which is not under test.
extern "C" int vkGetPipelineCacheData(void *D, uint64_t C, size_t *Size,
                                      void *Data) {
  static auto Real = (int (*)(void *, uint64_t, size_t *, void *))dlsym(
      RTLD_NEXT, "vkGetPipelineCacheData");
  int R = Real(D, C, Size, Data);
  if (!Data && Loaded) {
    Loaded = false;
    *Size -= 16;
  } else if (Data && Initial.count(C) && *Size == Initial[C].size()) {
    std::memcpy(Data, Initial[C].data(), *Size);
  }
  return R;
}

__global__ void k(int *P) { *P += 1; }

#define CHECK(Cond)                                                            \
  if (!(Cond))                                                                 \
  return std::puts("FAIL: " #Cond), 1

static std::filesystem::file_time_type newest(const char *Dir) {
  auto T = std::filesystem::file_time_type::min();
  for (auto &E : std::filesystem::recursive_directory_iterator(Dir))
    if (E.is_regular_file() && E.last_write_time() > T)
      T = E.last_write_time();
  return T;
}

int main(int argc, char **argv) {
  if (argc > 1) {
    int *P;
    CHECK(hipMallocManaged(&P, sizeof(int)) == hipSuccess);
    k<<<1, 1>>>(P);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    return 0;
  }
  const char *Dir = std::getenv("CHIP_MODULE_CACHE_DIR");
  CHECK(Dir);
  std::filesystem::remove_all(Dir);
  std::string Run = std::string(argv[0]) + " run";
  // The first warm run may store once more, in the order the driver loads.
  CHECK(std::system(Run.c_str()) == 0);
  CHECK(std::system(Run.c_str()) == 0);
  auto Before = newest(Dir);
  CHECK(std::system(Run.c_str()) == 0);
  CHECK(newest(Dir) == Before);
  std::puts("PASS");
  return 0;
}
