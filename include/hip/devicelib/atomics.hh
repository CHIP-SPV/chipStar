/*
 * Copyright (c) 2021-23 chipStar developers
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

#ifndef HIP_INCLUDE_DEVICELIB_ATOMICS
#define HIP_INCLUDE_DEVICELIB_ATOMICS

#include <hip/host_defines.h>
#include <hip/devicelib/macros.hh>

// See bitcode/README-devicelib.md for the purpose of "obfuscated pointers".
typedef unsigned long __chip_obfuscated_ptr_t;
inline __device__ __chip_obfuscated_ptr_t __chip_obfuscate_ptr(void *ptr) {
  static_assert(sizeof(__chip_obfuscated_ptr_t) == sizeof(void *), "");
  return reinterpret_cast<__chip_obfuscated_ptr_t>(ptr);
}

// Copied from HIP programming guide:
// https://docs.amd.com/bundle/HIP-Programming-Guide-v5.0/page/Programming_with_HIP.html
// Slightly modified to group operations
extern "C" __device__ int __chip_atomic_add_i(int *address, int val);
extern "C++" inline __device__ int atomicAdd(int *address, int val) {
  return __chip_atomic_add_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_add_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int atomicAdd(unsigned int *address,
                                                      unsigned int val) {
  return __chip_atomic_add_u(address, val);
}

extern "C" __device__ unsigned long __chip_atomic_add_l(unsigned long *address,
                                                        unsigned long val);

// At least rocPRIM tests call the unsigned long variant although it's not
// listed in the user manual. Annoyingly, size_t is typically defined as
// unsigned long.
// FIXME: We should check that unsigned long is 64bits for the host.
extern "C++" inline __device__ unsigned long atomicAdd(unsigned long *address,
                                                       unsigned long val) {
  return __chip_atomic_add_l(address, val);
}

// FIXME: We should check that unsigned long long is 64bits for the host.
extern "C" __device__ unsigned long long
__chip_atomic_add_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicAdd(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_add_l(address, val);
}

extern "C" __device__ float
__chip_atomic_add_f32(__chip_obfuscated_ptr_t address, float val);
extern "C++" inline __device__ float atomicAdd(float *address, float val) {
  return __chip_atomic_add_f32(__chip_obfuscate_ptr(address), val);
}

extern "C" __device__ double
__chip_atomic_add_f64(__chip_obfuscated_ptr_t address, double val);
extern "C++" inline __device__ double atomicAdd(double *address, double val) {
  return __chip_atomic_add_f64(__chip_obfuscate_ptr(address), val);
}

extern "C" __device__ int __chip_atomic_add_system_i(int *address, int val);
extern "C++" inline __device__ int atomicAdd_system(int *address, int val) {
  return __chip_atomic_add_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_add_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicAdd_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_add_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_add_system_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicAdd_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_add_system_l(address, val);
}

extern "C" __device__ float
__chip_atomic_add_system_f32(__chip_obfuscated_ptr_t address, float val);
extern "C++" inline __device__ float atomicAdd_system(float *address,
                                                      float val) {
  return __chip_atomic_add_system_f32(__chip_obfuscate_ptr(address), val);
}

extern "C" __device__ double
__chip_atomic_add_system_f64(__chip_obfuscated_ptr_t address, double val);
extern "C++" inline __device__ double atomicAdd_system(double *address,
                                                       double val) {
  return __chip_atomic_add_system_f64(__chip_obfuscate_ptr(address), val);
}

extern "C" __device__ int __chip_atomic_sub_i(int *address, int val);
extern "C++" inline __device__ int atomicSub(int *address, int val) {
  return __chip_atomic_sub_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_sub_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int atomicSub(unsigned int *address,
                                                      unsigned int val) {
  return __chip_atomic_sub_u(address, val);
}

extern "C" __device__ int __chip_atomic_sub_system_i(int *address, int val);
extern "C++" inline __device__ int atomicSub_system(int *address, int val) {
  return __chip_atomic_sub_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_sub_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicSub_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_sub_system_u(address, val);
}

extern "C" __device__ int __chip_atomic_exch_i(int *address, int val);
extern "C++" inline __device__ int atomicExch(int *address, int val) {
  return __chip_atomic_exch_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_exch_u(unsigned int *address,
                                                        unsigned int val);
extern "C++" inline __device__ unsigned int atomicExch(unsigned int *address,
                                                       unsigned int val) {
  return __chip_atomic_exch_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_exch_l(unsigned long long int *address,
                     unsigned long long int val);
extern "C++" inline __device__ unsigned long long
atomicExch(unsigned long long int *address, unsigned long long int val) {
  return __chip_atomic_exch_l(address, val);
}

extern "C" __device__ float __chip_atomic_exch_f32(float *address, float val);
extern "C++" inline __device__ float atomicExch(float *address, float val) {
  return __chip_atomic_exch_f32(address, val);
}

extern "C" __device__ int __chip_atomic_exch_system_i(int *address, int val);
extern "C++" inline __device__ int atomicExch_system(int *address, int val) {
  return __chip_atomic_exch_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_exch_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicExch_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_exch_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_exch_system_l(unsigned long long *address,
                            unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicExch_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_exch_system_l(address, val);
}

extern "C" __device__ float __chip_atomic_exch_system_f32(float *address,
                                                          float val);
extern "C++" inline __device__ float atomicExch_system(float *address,
                                                       float val) {
  return __chip_atomic_exch_system_f32(address, val);
} // Error on the website

extern "C" __device__ int __chip_atomic_min_i(int *address, int val);
extern "C++" inline __device__ int atomicMin(int *address, int val) {
  return __chip_atomic_min_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_min_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int atomicMin(unsigned int *address,
                                                      unsigned int val) {
  return __chip_atomic_min_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_min_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicMin(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_min_l(address, val);
}

extern "C" __device__ long long __chip_atomic_min_ll(long long *address, long long val);
extern "C++" inline __device__ long long atomicMin(long long *address, long long val) {
  return __chip_atomic_min_ll(address, val);
}

extern "C" __device__ unsigned long __chip_atomic_min_ul(unsigned long *address, unsigned long val);
extern "C++" inline __device__ unsigned long atomicMin(unsigned long *address, unsigned long val) {
  return __chip_atomic_min_ul(address, val);
}

extern "C" __device__ int __chip_atomic_min_system_i(int *address, int val);
extern "C++" inline __device__ int atomicMin_system(int *address, int val) {
  return __chip_atomic_min_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_min_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicMin_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_min_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_min_system_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicMin_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_min_system_l(address, val);
}

extern "C" __device__ long long __chip_atomic_min_system_ll(long long *address, long long val);
extern "C++" inline __device__ long long atomicMin_system(long long *address, long long val) {
  return __chip_atomic_min_system_ll(address, val);
}

extern "C" __device__ unsigned long __chip_atomic_min_system_ul(unsigned long *address, unsigned long val);
extern "C++" inline __device__ unsigned long atomicMin_system(unsigned long *address, unsigned long val) {
  return __chip_atomic_min_system_ul(address, val);
}

extern "C" __device__ int __chip_atomic_max_i(int *address, int val);
extern "C++" inline __device__ int atomicMax(int *address, int val) {
  return __chip_atomic_max_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_max_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int atomicMax(unsigned int *address,
                                                      unsigned int val) {
  return __chip_atomic_max_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_max_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicMax(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_max_l(address, val);
}

extern "C" __device__ long long __chip_atomic_max_ll(long long *address, long long val);
extern "C++" inline __device__ long long atomicMax(long long *address, long long val) {
  return __chip_atomic_max_ll(address, val);
}

extern "C" __device__ unsigned long __chip_atomic_max_ul(unsigned long *address, unsigned long val);
extern "C++" inline __device__ unsigned long atomicMax(unsigned long *address, unsigned long val) {
  return __chip_atomic_max_ul(address, val);
}

extern "C" __device__ double 
__chip_atomic_max_f64(__chip_obfuscated_ptr_t address, double val);
// CUDA has no float/double atomicMin/atomicMax; leave them for user code.
#ifndef __CHIP_CUDA_COMPATIBILITY__
extern "C++" inline __device__ double atomicMax(double *address, double val) {
  return __chip_atomic_max_f64(__chip_obfuscate_ptr(address), val);
}
#endif

extern "C" __device__ int __chip_atomic_max_system_i(int *address, int val);
extern "C++" inline __device__ int atomicMax_system(int *address, int val) {
  return __chip_atomic_max_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_max_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicMax_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_max_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_max_system_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicMax_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_max_system_l(address, val);
}

extern "C" __device__ long long __chip_atomic_max_system_ll(long long *address, long long val);
extern "C++" inline __device__ long long atomicMax_system(long long *address, long long val) {
  return __chip_atomic_max_system_ll(address, val);
}

extern "C" __device__ unsigned long __chip_atomic_max_system_ul(unsigned long *address, unsigned long val);
extern "C++" inline __device__ unsigned long atomicMax_system(unsigned long *address, unsigned long val) {
  return __chip_atomic_max_system_ul(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_inc_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned
atomicInc(unsigned *address, unsigned val) {
  return __chip_atomic_inc_u(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_inc_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned
atomicInc_system(unsigned *address, unsigned val) {
  return __chip_atomic_inc_system_u(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_inc_block_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned
atomicInc_block(unsigned *address, unsigned val) {
  return __chip_atomic_inc_block_u(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_dec_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int
atomicDec(unsigned *address, unsigned val) {
  return __chip_atomic_dec_u(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_dec_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicDec_system(unsigned *address, unsigned val) {
  return __chip_atomic_dec_system_u(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_dec_block_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicDec_block(unsigned *address, unsigned val) {
  return __chip_atomic_dec_block_u(address, val);
}

// AMD GCN builtins for the wrapping atomic increment/decrement. Clang only
// declares them for the amdgcn target, so code written against ROCm HIP (for
// example desul's atomic_fetch_inc_mod / atomic_fetch_dec_mod, which Kokkos
// bundles) does not compile for SPIR-V. Their semantics are exactly
// atomicInc/atomicDec, which chipStar already implements, so forward to those.
// The memory order and scope arguments are accepted and ignored.
extern "C++" inline __device__ unsigned int
__builtin_amdgcn_atomic_inc32(unsigned int *address, unsigned int val,
                              int /*order*/, const char * /*scope*/,
                              bool /*isVolatile*/ = false) {
  return __chip_atomic_inc_u(address, val);
}

extern "C++" inline __device__ unsigned int
__builtin_amdgcn_atomic_dec32(unsigned int *address, unsigned int val,
                              int /*order*/, const char * /*scope*/,
                              bool /*isVolatile*/ = false) {
  return __chip_atomic_dec_u(address, val);
}

extern "C" __device__ int __chip_atomic_cmpxchg_i(int *address, int compare,
                                                  int val);
extern "C++" inline __device__ int atomicCAS(int *address, int compare,
                                             int val) {
  return __chip_atomic_cmpxchg_i(address, compare, val);
}

extern "C" __device__ unsigned int
__chip_atomic_cmpxchg_u(unsigned int *address, unsigned int compare,
                        unsigned int val);
extern "C++" inline __device__ unsigned int
atomicCAS(unsigned int *address, unsigned int compare, unsigned int val) {
  return __chip_atomic_cmpxchg_u(address, compare, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_cmpxchg_l(unsigned long long *address, unsigned long long compare,
                        unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicCAS(unsigned long long *address, unsigned long long compare,
          unsigned long long val) {
  return __chip_atomic_cmpxchg_l(address, compare, val);
}

extern "C" __device__ int __chip_atomic_cmpxchg_system_i(int *address,
                                                         int compare, int val);
extern "C++" inline __device__ int atomicCAS_system(int *address, int compare,
                                                    int val) {
  return __chip_atomic_cmpxchg_system_i(address, compare, val);
}

extern "C" __device__ unsigned int
__chip_atomic_cmpxchg_system_u(unsigned int *address, unsigned int compare,
                               unsigned int val);
extern "C++" inline __device__ unsigned int
atomicCAS_system(unsigned int *address, unsigned int compare,
                 unsigned int val) {
  return __chip_atomic_cmpxchg_system_u(address, compare, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_cmpxchg_system_l(unsigned long long *address,
                               unsigned long long compare,
                               unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicCAS_system(unsigned long long *address, unsigned long long compare,
                 unsigned long long val) {
  return __chip_atomic_cmpxchg_system_l(address, compare, val);
}

extern "C" __device__ int __chip_atomic_and_i(int *address, int val);
extern "C++" inline __device__ int atomicAnd(int *address, int val) {
  return __chip_atomic_and_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_and_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int atomicAnd(unsigned int *address,
                                                      unsigned int val) {
  return __chip_atomic_and_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_and_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicAnd(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_and_l(address, val);
}

extern "C++" inline __device__ long long
atomicAnd(long long *address, long long val) {
  return atomicAnd(reinterpret_cast<unsigned long long *>(address), val);
}

extern "C" __device__ int __chip_atomic_and_system_i(int *address, int val);
extern "C++" inline __device__ int atomicAnd_system(int *address, int val) {
  return __chip_atomic_and_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_and_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicAnd_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_and_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_and_system_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicAnd_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_and_system_l(address, val);
}

extern "C++" inline __device__ long long
atomicAnd_system(long long *address, long long val) {
  return atomicAnd_system(reinterpret_cast<unsigned long long *>(address), val);
}

extern "C" __device__ int __chip_atomic_or_i(int *address, int val);
extern "C++" inline __device__ int atomicOr(int *address, int val) {
  return __chip_atomic_or_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_or_u(unsigned int *address,
                                                      unsigned int val);
extern "C++" inline __device__ unsigned int atomicOr(unsigned int *address,
                                                     unsigned int val) {
  return __chip_atomic_or_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_or_l(unsigned long long int *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicOr(unsigned long long int *address, unsigned long long val) {
  return __chip_atomic_or_l(address, val);
}

extern "C++" inline __device__ long long
atomicOr(long long *address, long long val) {
  return atomicOr(reinterpret_cast<unsigned long long *>(address), val);
}

extern "C" __device__ int __chip_atomic_or_system_i(int *address, int val);
extern "C++" inline __device__ int atomicOr_system(int *address, int val) {
  return __chip_atomic_or_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_or_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicOr_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_or_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_or_system_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicOr_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_or_system_l(address, val);
}

extern "C++" inline __device__ long long
atomicOr_system(long long *address, long long val) {
  return atomicOr_system(reinterpret_cast<unsigned long long *>(address), val);
}

extern "C" __device__ int __chip_atomic_xor_i(int *address, int val);
extern "C++" inline __device__ int atomicXor(int *address, int val) {
  return __chip_atomic_xor_i(address, val);
}

extern "C" __device__ unsigned int __chip_atomic_xor_u(unsigned int *address,
                                                       unsigned int val);
extern "C++" inline __device__ unsigned int atomicXor(unsigned int *address,
                                                      unsigned int val) {
  return __chip_atomic_xor_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_xor_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicXor(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_xor_l(address, val);
}

extern "C++" inline __device__ long long
atomicXor(long long *address, long long val) {
  return atomicXor(reinterpret_cast<unsigned long long *>(address), val);
}

extern "C" __device__ int __chip_atomic_xor_system_i(int *address, int val);
extern "C++" inline __device__ int atomicXor_system(int *address, int val) {
  return __chip_atomic_xor_system_i(address, val);
}

extern "C" __device__ unsigned int
__chip_atomic_xor_system_u(unsigned int *address, unsigned int val);
extern "C++" inline __device__ unsigned int
atomicXor_system(unsigned int *address, unsigned int val) {
  return __chip_atomic_xor_system_u(address, val);
}

extern "C" __device__ unsigned long long
__chip_atomic_xor_system_l(unsigned long long *address, unsigned long long val);
extern "C++" inline __device__ unsigned long long
atomicXor_system(unsigned long long *address, unsigned long long val) {
  return __chip_atomic_xor_system_l(address, val);
}

extern "C++" inline __device__ long long
atomicXor_system(long long *address, long long val) {
  return atomicXor_system(reinterpret_cast<unsigned long long *>(address), val);
}

// Undocumented
extern "C++" inline __device__ void atomicAddNoRet(float *address, float val) {
  (void)__chip_atomic_add_f32(__chip_obfuscate_ptr(address), val);
}

// CUDA has no float/double atomicMin/atomicMax; leave them for user code.
#ifndef __CHIP_CUDA_COMPATIBILITY__
extern "C" __device__ float __chip_atomic_min_f32(__chip_obfuscated_ptr_t address, float val);
extern "C" __device__ double __chip_atomic_min_f64(__chip_obfuscated_ptr_t address, double val);
extern "C" __device__ float __chip_atomic_max_f32(__chip_obfuscated_ptr_t address, float val);

extern "C++" inline __device__ float atomicMin(float *address, float val) {
  return __chip_atomic_min_f32(__chip_obfuscate_ptr(address), val);
}

extern "C++" inline __device__ double atomicMin(double *address, double val) {
  return __chip_atomic_min_f64(__chip_obfuscate_ptr(address), val);
}

extern "C++" inline __device__ float atomicMax(float *address, float val) {
  return __chip_atomic_max_f32(__chip_obfuscate_ptr(address), val);
}

extern "C" __device__ float __chip_atomic_min_system_f32(__chip_obfuscated_ptr_t address, float val);
extern "C" __device__ double __chip_atomic_min_system_f64(__chip_obfuscated_ptr_t address, double val);
extern "C" __device__ float __chip_atomic_max_system_f32(__chip_obfuscated_ptr_t address, float val);
extern "C" __device__ double __chip_atomic_max_system_f64(__chip_obfuscated_ptr_t address, double val);

extern "C++" inline __device__ float atomicMin_system(float *address, float val) {
  return __chip_atomic_min_system_f32(__chip_obfuscate_ptr(address), val);
}

extern "C++" inline __device__ double atomicMin_system(double *address, double val) {
  return __chip_atomic_min_system_f64(__chip_obfuscate_ptr(address), val);
}

extern "C++" inline __device__ float atomicMax_system(float *address, float val) {
  return __chip_atomic_max_system_f32(__chip_obfuscate_ptr(address), val);
}

extern "C++" inline __device__ double atomicMax_system(double *address, double val) {
  return __chip_atomic_max_system_f64(__chip_obfuscate_ptr(address), val);
}
#endif

extern "C" __device__ unsigned long __chip_atomic_cmpxchg_ul(unsigned long *address, unsigned long compare, unsigned long val);
extern "C++" inline __device__ unsigned long atomicCAS(unsigned long *address, unsigned long compare, unsigned long val) {
  return __chip_atomic_cmpxchg_ul(address, compare, val);
}

extern "C" __device__ unsigned long __chip_atomic_cmpxchg_system_ul(unsigned long *address, unsigned long compare, unsigned long val);
extern "C++" inline __device__ unsigned long atomicCAS_system(unsigned long *address, unsigned long compare, unsigned long val) {
  return __chip_atomic_cmpxchg_system_ul(address, compare, val);
}

// Block-scope atomics forward to the device-scope overload (a superset).
extern "C++" inline __device__ int atomicAdd_block(int *address, int val) {
  return atomicAdd(address, val);
}
extern "C++" inline __device__ unsigned int
atomicAdd_block(unsigned int *address, unsigned int val) {
  return atomicAdd(address, val);
}
extern "C++" inline __device__ unsigned long
atomicAdd_block(unsigned long *address, unsigned long val) {
  return atomicAdd(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicAdd_block(unsigned long long *address, unsigned long long val) {
  return atomicAdd(address, val);
}
extern "C++" inline __device__ float atomicAdd_block(float *address,
                                                     float val) {
  return atomicAdd(address, val);
}
extern "C++" inline __device__ double atomicAdd_block(double *address,
                                                      double val) {
  return atomicAdd(address, val);
}
extern "C++" inline __device__ int atomicSub_block(int *address, int val) {
  return atomicSub(address, val);
}
extern "C++" inline __device__ unsigned int
atomicSub_block(unsigned int *address, unsigned int val) {
  return atomicSub(address, val);
}
extern "C++" inline __device__ int atomicExch_block(int *address, int val) {
  return atomicExch(address, val);
}
extern "C++" inline __device__ unsigned int
atomicExch_block(unsigned int *address, unsigned int val) {
  return atomicExch(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicExch_block(unsigned long long *address, unsigned long long val) {
  return atomicExch(address, val);
}
extern "C++" inline __device__ float atomicExch_block(float *address,
                                                      float val) {
  return atomicExch(address, val);
}
extern "C++" inline __device__ int atomicMin_block(int *address, int val) {
  return atomicMin(address, val);
}
extern "C++" inline __device__ unsigned int
atomicMin_block(unsigned int *address, unsigned int val) {
  return atomicMin(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicMin_block(unsigned long long *address, unsigned long long val) {
  return atomicMin(address, val);
}
extern "C++" inline __device__ long long
atomicMin_block(long long *address, long long val) {
  return atomicMin(address, val);
}
extern "C++" inline __device__ unsigned long
atomicMin_block(unsigned long *address, unsigned long val) {
  return atomicMin(address, val);
}
// CUDA has no float/double atomicMin/atomicMax, so no _block forms either.
#ifndef __CHIP_CUDA_COMPATIBILITY__
extern "C++" inline __device__ float atomicMin_block(float *address,
                                                     float val) {
  return atomicMin(address, val);
}
extern "C++" inline __device__ double atomicMin_block(double *address,
                                                      double val) {
  return atomicMin(address, val);
}
#endif
extern "C++" inline __device__ int atomicMax_block(int *address, int val) {
  return atomicMax(address, val);
}
extern "C++" inline __device__ unsigned int
atomicMax_block(unsigned int *address, unsigned int val) {
  return atomicMax(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicMax_block(unsigned long long *address, unsigned long long val) {
  return atomicMax(address, val);
}
extern "C++" inline __device__ long long
atomicMax_block(long long *address, long long val) {
  return atomicMax(address, val);
}
extern "C++" inline __device__ unsigned long
atomicMax_block(unsigned long *address, unsigned long val) {
  return atomicMax(address, val);
}
#ifndef __CHIP_CUDA_COMPATIBILITY__
extern "C++" inline __device__ float atomicMax_block(float *address,
                                                     float val) {
  return atomicMax(address, val);
}
extern "C++" inline __device__ double atomicMax_block(double *address,
                                                      double val) {
  return atomicMax(address, val);
}
#endif
extern "C++" inline __device__ int atomicCAS_block(int *address, int compare,
                                                   int val) {
  return atomicCAS(address, compare, val);
}
extern "C++" inline __device__ unsigned int
atomicCAS_block(unsigned int *address, unsigned int compare, unsigned int val) {
  return atomicCAS(address, compare, val);
}
extern "C++" inline __device__ unsigned long long
atomicCAS_block(unsigned long long *address, unsigned long long compare,
                unsigned long long val) {
  return atomicCAS(address, compare, val);
}
extern "C++" inline __device__ unsigned long
atomicCAS_block(unsigned long *address, unsigned long compare,
                unsigned long val) {
  return atomicCAS(address, compare, val);
}
extern "C++" inline __device__ int atomicAnd_block(int *address, int val) {
  return atomicAnd(address, val);
}
extern "C++" inline __device__ unsigned int
atomicAnd_block(unsigned int *address, unsigned int val) {
  return atomicAnd(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicAnd_block(unsigned long long *address, unsigned long long val) {
  return atomicAnd(address, val);
}
extern "C++" inline __device__ long long
atomicAnd_block(long long *address, long long val) {
  return atomicAnd(address, val);
}
extern "C++" inline __device__ int atomicOr_block(int *address, int val) {
  return atomicOr(address, val);
}
extern "C++" inline __device__ unsigned int
atomicOr_block(unsigned int *address, unsigned int val) {
  return atomicOr(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicOr_block(unsigned long long *address, unsigned long long val) {
  return atomicOr(address, val);
}
extern "C++" inline __device__ long long
atomicOr_block(long long *address, long long val) {
  return atomicOr(address, val);
}
extern "C++" inline __device__ int atomicXor_block(int *address, int val) {
  return atomicXor(address, val);
}
extern "C++" inline __device__ unsigned int
atomicXor_block(unsigned int *address, unsigned int val) {
  return atomicXor(address, val);
}
extern "C++" inline __device__ unsigned long long
atomicXor_block(unsigned long long *address, unsigned long long val) {
  return atomicXor(address, val);
}
extern "C++" inline __device__ long long
atomicXor_block(long long *address, long long val) {
  return atomicXor(address, val);
}

#endif // HIP_INLUDE_DEVICELIB_ATOMICS
