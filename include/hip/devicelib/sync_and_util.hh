/*
 * Copyright (c) 2021-22 chipStar developers
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#ifndef HIP_INCLUDE_DEVICELIB_SYNC_AND_UTIL_H
#define HIP_INCLUDE_DEVICELIB_SYNC_AND_UTIL_H

#include <hip/devicelib/macros.hh>

#include "chipStarConfig.hh"

#include <cstddef>
#include <cstdint>
// Include <cstring> unconditionally. Library headers (e.g. rocPRIM) reference
// strcmp/memset/memcpy/etc. in __host__ functions (e.g. device-property setup),
// and in single-source HIP those bodies are still parsed during the device
// pass -- so the host declarations must be visible in BOTH passes. Guarding
// <cstring> out of device compilation leaves those identifiers undeclared and
// breaks the device pass. This only brings in declarations, not definitions, so
// it does not enlarge the SPIR-V module; the __device__ memset/memcpy overloads
// declared below (surfaced into std:: via using-declarations) ensure device
// callers still resolve to the __chip_* implementations rather than the host
// ones.
#include <cstring>

extern "C++" __device__ unsigned __chip_warp_size(); // Custom
// Not constexpr, as in CUDA and HIP 7: the subgroup width the kernel runs at.
__device__ const struct {
  __device__ __attribute__((always_inline)) operator int() const noexcept {
    return __chip_warp_size();
  }
} warpSize{};

extern "C++" __device__  uint64_t __chip_ballot(int predicate); // Custom
extern "C++" inline __device__ uint64_t __ballot(int predicate) {
  return __chip_ballot(predicate);
}

extern "C++" __device__ uint64_t __chip_ballot_sync(unsigned mask, int predicate); // Custom
extern "C++" inline __device__ uint64_t __ballot_sync(unsigned mask, int predicate) {
  return __chip_ballot_sync(mask, predicate);
}

extern "C++" __device__  int __chip_all(int predicate); // Custom
extern "C++" inline __device__ int __all(int predicate) {
  return __chip_all(predicate);
}

extern "C++" __device__ int __chip_all_sync(unsigned mask, int predicate); // Custom
extern "C++" inline __device__ int __all_sync(unsigned mask, int predicate) {
  return __chip_all_sync(mask, predicate);
}


extern "C++" __device__  int __chip_any(int predicate); // Custom
extern "C++" inline __device__ int __any(int predicate) {
  return __chip_any(predicate);
}

extern "C++" __device__ int __chip_any_sync(unsigned mask, int predicate); // Custom
extern "C++" inline __device__ int __any_sync(unsigned mask, int predicate) {
  return __chip_any_sync(mask, predicate);
}

extern "C++" __device__  unsigned __chip_lane_id(); // Custom
extern "C++" inline __device__ unsigned __lane_id() {
  return __chip_lane_id();
}

// Note, CUDA has a thread mask parameter which is ignored for now due
// to implementing with cl_khr_subgroups which has only a whole warp
// sync. We omit the argument to produce a compile time error, if a
// non-default all-ones mask is passed.
extern "C++" __device__  void __chip_syncwarp();  // Custom
extern "C++" inline __device__ void __syncwarp() {
  __chip_syncwarp();
}


extern "C" __device__  void __chip_syncthreads(); // Custom
extern "C" __device__  void __chip_threadfence_block(); // Custom
extern "C" __device__  void __chip_threadfence(); // Custom
extern "C" __device__  void __chip_threadfence_system(); // Custom

// AMD GCN builtin function placeholders
inline __device__ void __builtin_amdgcn_fence(int order, const char* scope) {
  // Placeholder: no-op for now
}

inline __device__ int __builtin_amdgcn_readfirstlane(int value) {
  // Placeholder: return input value
  return value;
}

inline __device__ void __builtin_amdgcn_s_sleep(int cycles) {
  // Placeholder: no-op for now
}

inline __device__ void __builtin_amdgcn_s_waitcnt(int mask) {
  // Placeholder: no-op for now
}

extern "C" __device__  int __chip_group_all(int predicate); // Custom
extern "C" __device__  int __chip_group_any(int predicate); // Custom
extern "C" __device__  ulong __chip_group_ballot(int predicate); // Custom

extern "C++" inline __device__ void __syncthreads() { __chip_syncthreads(); }

extern "C++" inline __device__ int __syncthreads_and(int predicate) {
  __chip_syncthreads();
  return __chip_group_all(!!predicate);
}

extern "C++" inline __device__ int __syncthreads_or(int predicate) {
  __chip_syncthreads();
  return __chip_group_any(!!predicate);
}

extern "C++" inline __device__ int __syncthreads_count(int predicate) {
  __chip_syncthreads();
  return __chip_group_ballot(!!predicate);
}

extern "C++" inline __device__ void __threadfence_block() {
  __chip_threadfence_block();
}

extern "C++" inline __device__ void __threadfence_system() {
  __chip_threadfence_system();
}

extern "C++" inline __device__ void __threadfence() {
  __chip_threadfence();
}


extern "C" __device__  void *__chip_memset(void *ptr, int value, size_t size);
extern "C++" inline __device__ void *memset(void *ptr, int value, size_t size) {
  return __chip_memset(ptr, value, size);
}

extern "C" __device__  void *__chip_memcpy(void *dest, const void *src, size_t n);
extern "C++" inline __device__ void *memcpy(void *dest, const void *src, size_t n) {
#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
  // Vectorized, the library loop's overlap check compares pointers as integers,
  // which Vulkan cannot do.
  return __builtin_memcpy(dest, src, n);
#else
  return __chip_memcpy(dest, src, n);
#endif
}

// Expose the device-side memset/memcpy overloads (declared at global scope
// above) in std:: so that std::memset / std::memcpy in device kernels (e.g.
// rocPRIM) resolve to the __device__ overloads. We use using-declarations
// rather than redefining std::memset/std::memcpy: <cstring> (pulled in
// unconditionally by other host headers such as spdlog, in both host and
// device passes) already does `using ::memset/::memcpy`, and a *second*
// definition of std::memset/std::memcpy collides with it ("target of using
// declaration conflicts with declaration already in scope"). A duplicate
// using-declaration of the same ::memset/::memcpy is harmless, and because it
// appears after the __device__ overloads above it also pulls those into std.
namespace std {
using ::memcpy;
using ::memset;
}

extern "C++" inline __device__ unsigned __activemask()
    __attribute__((unavailable("unsupported in chipStar.")));


extern "C++" {


#define DECL_SHFL_OPS(TYPE_)                                                   \
  extern __device__ TYPE_ __shfl(TYPE_ var, int srcLane,                       \
                                 int warpsize = warpSize);                     \
  extern __device__ TYPE_ __shfl_xor(TYPE_ var, int laneMask,                  \
                                     int warpsize = warpSize);                 \
  extern __device__ TYPE_ __shfl_up(TYPE_ var, unsigned int delta,             \
                                    int warpsize = warpSize);                  \
  extern __device__ TYPE_ __shfl_down(TYPE_ var, unsigned int delta,           \
                                      int warpsize = warpSize)

DECL_SHFL_OPS(int);
DECL_SHFL_OPS(unsigned int);
DECL_SHFL_OPS(long);
DECL_SHFL_OPS(unsigned long);
DECL_SHFL_OPS(float);
DECL_SHFL_OPS(double);

// Shuffle declarations for cases where sizeof(long long) == sizeof(int64_t).
#define DECL_LONGLONG_SHFL(OP_, LANE_SEL_TYPE_)                                \
  inline __device__ long long OP_(long long var, LANE_SEL_TYPE_ selector,      \
                                  int warpsize = warpSize) {                   \
    return OP_(static_cast<long>(var), selector, warpsize);                    \
  }                                                                            \
  inline __device__ unsigned long long OP_(                                    \
      unsigned long long var, LANE_SEL_TYPE_ selector,                         \
      int warpsize = warpSize) {                                               \
    return OP_(static_cast<unsigned long>(var), selector, warpsize);           \
  }

DECL_LONGLONG_SHFL(__shfl, int);
DECL_LONGLONG_SHFL(__shfl_xor, int);
DECL_LONGLONG_SHFL(__shfl_up, unsigned int);
DECL_LONGLONG_SHFL(__shfl_down, unsigned int);


#define DECL_SHFL_SYNC_OPS(TYPE_)                                              \
  extern __device__ TYPE_ __shfl_sync(unsigned mask, TYPE_ var, int srcLane,   \
                                      int warpsize = warpSize);                \
  extern __device__ TYPE_ __shfl_xor_sync(unsigned mask, TYPE_ var, int laneMask, \
                                          int warpsize = warpSize);            \
  extern __device__ TYPE_ __shfl_up_sync(unsigned mask, TYPE_ var, unsigned int delta, \
                                         int warpsize = warpSize);             \
  extern __device__ TYPE_ __shfl_down_sync(unsigned mask, TYPE_ var, unsigned int delta, \
                                           int warpsize = warpSize)

DECL_SHFL_SYNC_OPS(int);
DECL_SHFL_SYNC_OPS(unsigned int);
DECL_SHFL_SYNC_OPS(long);
DECL_SHFL_SYNC_OPS(unsigned long);
DECL_SHFL_SYNC_OPS(float);
DECL_SHFL_SYNC_OPS(double);

#define DECL_LONGLONG_SHFL_SYNC(OP_, LANE_SEL_TYPE_)                           \
  inline __device__ long long OP_(unsigned mask, long long var, LANE_SEL_TYPE_ selector, \
                                  int warpsize = warpSize) {                   \
    return OP_(mask, static_cast<long>(var), selector, warpsize);              \
  }                                                                            \
  inline __device__ unsigned long long OP_(unsigned mask, unsigned long long var, \
                                           LANE_SEL_TYPE_ selector,            \
                                           int warpsize = warpSize) {          \
    return OP_(mask, static_cast<unsigned long>(var), selector, warpsize);     \
  }

DECL_LONGLONG_SHFL_SYNC(__shfl_sync, int);
DECL_LONGLONG_SHFL_SYNC(__shfl_xor_sync, int);
DECL_LONGLONG_SHFL_SYNC(__shfl_up_sync, unsigned int);
DECL_LONGLONG_SHFL_SYNC(__shfl_down_sync, unsigned int);

// Reduce over the lanes in mask of one warp, at most 32 lanes.
#define DEF_REDUCE_SYNC(NAME_, T_, INIT_, OP_)                                 \
  inline __device__ T_ NAME_(unsigned mask, T_ value) {                        \
    int w = warpSize < 32 ? warpSize : 32;                                     \
    T_ acc = INIT_;                                                            \
    for (int i = 0; i < w; ++i) {                                              \
      T_ x = __shfl_sync(mask, value, i, w);                                   \
      if (mask >> i & 1)                                                       \
        acc = OP_;                                                             \
    }                                                                          \
    return acc;                                                                \
  }

DEF_REDUCE_SYNC(__reduce_add_sync, unsigned, 0u, acc + x)
DEF_REDUCE_SYNC(__reduce_add_sync, int, 0, (int)((unsigned)acc + (unsigned)x))
DEF_REDUCE_SYNC(__reduce_min_sync, unsigned, ~0u, x < acc ? x : acc)
DEF_REDUCE_SYNC(__reduce_min_sync, int, 0x7fffffff, x < acc ? x : acc)
DEF_REDUCE_SYNC(__reduce_max_sync, unsigned, 0u, x > acc ? x : acc)
DEF_REDUCE_SYNC(__reduce_max_sync, int, -0x7fffffff - 1, x > acc ? x : acc)
DEF_REDUCE_SYNC(__reduce_and_sync, unsigned, ~0u, acc & x)
DEF_REDUCE_SYNC(__reduce_or_sync, unsigned, 0u, acc | x)
DEF_REDUCE_SYNC(__reduce_xor_sync, unsigned, 0u, acc ^ x)
#undef DEF_REDUCE_SYNC

}

#endif // include guard
