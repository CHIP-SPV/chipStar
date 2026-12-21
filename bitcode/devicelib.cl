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

#include "ROCm-Device-Libs/ocml/inc/ocml.h"
#define NON_OVLD
#define OVLD __attribute__((overloadable))
// #define AI __attribute__((always_inline))
#define EXPORT NON_OVLD

#define DEFAULT_AS __generic

#define NOOPT __attribute__((optnone))
#define NOINLINE __attribute__((noinline))

#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_global_int32_extended_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_extended_atomics : enable
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable

#ifndef __opencl_c_generic_address_space
#error __opencl_c_generic_address_space needed!
#endif


// Given a 32/64-bit value exec mask and an integer value base (between 0 and WAVEFRONT_SIZE),
// find the n-th (given by offset) set bit in the exec mask from the base bit, and return the bit position.
// If not found, return -1.
// In HIP long long is 64-bit integer. In OpenCL it's 128-bit integer.
EXPORT int __chip__fns64(unsigned long int mask, unsigned int base, int offset) {
  unsigned long int temp_mask = mask;
  int temp_offset = offset;

  if (offset == 0) {
    temp_mask &= (1 << base);
    temp_offset = 1;
  }
  else if (offset < 0) {
    temp_mask = __builtin_bitreverse64(mask);
    base = 63 - base;
    temp_offset = -offset;
  }

  temp_mask = temp_mask & ((~0ULL) << base);
  if (__builtin_popcountll(temp_mask) < temp_offset)
    return -1;
  int total = 0;
  for (int i = 0x20; i > 0; i >>= 1) {
    unsigned long int temp_mask_lo = temp_mask & ((1ULL << i) - 1);
    int pcnt = __builtin_popcountll(temp_mask_lo);
    if (pcnt < temp_offset) {
      temp_mask = temp_mask >> i;
      temp_offset -= pcnt;
      total += i;
    }
    else {
      temp_mask = temp_mask_lo;
    }
  }
  if (offset < 0)
    return 63 - total;
  else
    return total;
}

EXPORT int __chip__fns32(unsigned long int mask, unsigned int base, int offset) {
  unsigned long int temp_mask = mask;
  int temp_offset = offset;
  if (offset == 0) {
    temp_mask &= (1 << base);
    temp_offset = 1;
  }
  else if (offset < 0) {
    temp_mask = __builtin_bitreverse64(mask);
    base = 63 - base;
    temp_offset = -offset;
  }
  temp_mask = temp_mask & ((~0ULL) << base);
  if (__builtin_popcountll(temp_mask) < temp_offset)
    return -1;
  int total = 0;
  for (int i = 0x20; i > 0; i >>= 1) {
    unsigned long int temp_mask_lo = temp_mask & ((1ULL << i) - 1);
    int pcnt = __builtin_popcountll(temp_mask_lo);
    if (pcnt < temp_offset) {
      temp_mask = temp_mask >> i;
      temp_offset -= pcnt;
      total += i;
    }
    else {
      temp_mask = temp_mask_lo;
    }
  }
  if (offset < 0)
    return 63 - total;
  else
    return total;
}


EXPORT unsigned /* long */ long int
__chip_umul64hi(unsigned /* long */ long int x,
                unsigned /* long */ long int y) {
  return (unsigned /* long */ long int)mul_hi((ulong)x, (ulong)y);
}

EXPORT /* long */ long int __chip_mul64hi(/* long */ long int x,
                                          /* long */ long int y) {
  return (/* long */ long int)mul_hi((long)x, (long)y);
}

EXPORT unsigned int __chip_sad(int x, int y, unsigned int z) {
  return (x > y ? (unsigned int)x - (unsigned int)y
                : (unsigned int)y - (unsigned int)x) + z;
}

EXPORT unsigned int __chip_usad(unsigned int x, unsigned int y,
                                unsigned int z) {
  return (x > y ? x - y : y - x) + z;
}

// optimization tries to use llvm intrinsics here, but we don't want that
EXPORT NOOPT unsigned int __chip_brev(unsigned int a) {
  unsigned int m;
  a = (a >> 16) | (a << 16); // swap halfwords
  m = 0x00FF00FFU;
  a = ((a >> 8) & m) | ((a << 8) & ~m); // swap bytes
  m = m ^ (m << 4);
  a = ((a >> 4) & m) | ((a << 4) & ~m); // swap nibbles
  m = m ^ (m << 2);
  a = ((a >> 2) & m) | ((a << 2) & ~m);
  m = m ^ (m << 1);
  a = ((a >> 1) & m) | ((a << 1) & ~m);
  return a;
}

EXPORT NOOPT unsigned /* long */ long int
__chip_brevll(unsigned /* long */ long int a) {
  unsigned /* long */ long int m;
  a = (a >> 32) | (a << 32); // swap words
  m = 0x0000FFFF0000FFFFUL;
  a = ((a >> 16) & m) | ((a << 16) & ~m); // swap halfwords
  m = m ^ (m << 8);
  a = ((a >> 8) & m) | ((a << 8) & ~m); // swap bytes
  m = m ^ (m << 4);
  a = ((a >> 4) & m) | ((a << 4) & ~m); // swap nibbles
  m = m ^ (m << 2);
  a = ((a >> 2) & m) | ((a << 2) & ~m);
  m = m ^ (m << 1);
  a = ((a >> 1) & m) | ((a << 1) & ~m);
  return a;
}

struct ucharHolder {
  union {
    unsigned char c[4];
    unsigned int ui;
  };
};

struct uchar2Holder {
  union {
    unsigned int ui[2];
    unsigned char c[8];
  };
};

EXPORT unsigned int __chip_byte_perm(unsigned int x, unsigned int y,
                                     unsigned int s) {
  // CUDA __byte_perm: forms an 8-byte array from {x, y} (x = bytes 0-3,
  // y = bytes 4-7).  Each nibble of the selector 's' picks a byte from
  // this array (only the low 3 bits of each nibble are significant).
  // The previous implementation incorrectly used whole bytes of 's' as
  // indices, causing out-of-bounds accesses for selectors > 0x07070707.
  struct uchar2Holder cHoldVal;
  struct ucharHolder cHoldOut;
  cHoldVal.ui[0] = x;
  cHoldVal.ui[1] = y;
  cHoldOut.c[0] = cHoldVal.c[(s >>  0) & 0x7];
  cHoldOut.c[1] = cHoldVal.c[(s >>  4) & 0x7];
  cHoldOut.c[2] = cHoldVal.c[(s >>  8) & 0x7];
  cHoldOut.c[3] = cHoldVal.c[(s >> 12) & 0x7];
  return cHoldOut.ui;
}

EXPORT unsigned int __chip_ffs(unsigned int input) {
  return (input == 0 ? -1 : ctz(input)) + 1;
}

EXPORT int __chip_ctzll(/* long */ long int x) {
  if (x == 0) {
    return sizeof(/* long */ long int) * 8;
  }
  int count = 0;
  while ((x & 1LL) == 0) {
    x >>= 1;
    count++;
  }
  return count;
}

EXPORT unsigned int __chip_ffsll(/* long */ long int input) {
  return (input == 0 ? -1 : __chip_ctzll(input)) + 1;
}

EXPORT unsigned int __lastbit_u32_u64(unsigned /* long */ long input) {
  return input == 0 ? -1 : __chip_ctzll(input);
}

EXPORT unsigned int __bitextract_u32(unsigned int src0, unsigned int src1,
                                     unsigned int src2) {
  unsigned long offset = src1 & 31;
  unsigned long width = src2 & 31;
  return width == 0 ? 0 : (src0 << (32 - offset - width)) >> (32 - width);
}

EXPORT unsigned /* long */ long __bitextract_u64(unsigned /* long */ long src0,
                                                 unsigned int src1,
                                                 unsigned int src2) {
  unsigned /* long */ long offset = src1 & 63;
  unsigned /* long */ long width = src2 & 63;
  return width == 0 ? 0 : (src0 << (64 - offset - width)) >> (64 - width);
}

EXPORT unsigned int __chip_bitinsert_u32(uint src0, uint src1, uint raw_offset,
                                         uint raw_width) {
  uint offset = raw_offset & 31u;
  uint width = raw_width & 31u;
  uint mask = (1u << width) - 1u;
  return ((src0 & ~(mask << offset)) | ((src1 & mask) << offset));
}

EXPORT ulong __chip_bitinsert_u64(ulong src0, ulong src1, ulong raw_offset,
                                  ulong raw_width) {
  ulong offset = raw_offset & 63ul;
  ulong width = raw_width & 63ul;
  ulong mask = (1ul << width) - 1ul;
  return ((src0 & ~(mask << offset)) | ((src1 & mask) << offset));
}

EXPORT unsigned int __chip_funnelshift_l(unsigned int lo, unsigned int hi,
                                         unsigned int shift) {
  unsigned /* long */ long concat = ((unsigned /* long */ long)hi << 32) | lo;
  unsigned long shifted = concat << (shift & 31);
  return shifted >> 32;
}

EXPORT unsigned int __chip_funnelshift_lc(unsigned int lo, unsigned int hi,
                                          unsigned int shift) {
  unsigned /* long */ long concat = ((unsigned /* long */ long)hi << 32) | lo;
  unsigned int clamped_shift = shift < 32 ? shift : 32;
  unsigned long shifted = concat << clamped_shift;
  return shifted >> 32;
}

EXPORT unsigned int __chip_funnelshift_r(unsigned int lo, unsigned int hi,
                                         unsigned int shift) {
  unsigned /* long */ long concat = ((unsigned /* long */ long)hi << 32) | lo;
  unsigned int shifted = concat >> (shift & 31);
  return shifted;
}

EXPORT unsigned int __chip_funnelshift_rc(unsigned int lo, unsigned int hi,
                                          unsigned int shift) {
  unsigned /* long */ long concat = ((unsigned /* long */ long)hi << 32) | lo;
  unsigned int clamped_shift = shift < 32 ? shift : 32;
  return concat >> clamped_shift;
}

EXPORT float __chip_saturate_f32(float x) {
  return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
}

EXPORT float __chip_jn_f32(int n, float x) {
  if (n == 0)
    return __ocml_j0_f32(x);
  if (n == 1)
    return __ocml_j1_f32(x);

  float x0 = __ocml_j0_f32(x);
  float x1 = __ocml_j1_f32(x);
  for (int i = 1; i < n; ++i) {
    float x2 = (2 * i) / x * x1 - x0;
    x0 = x1;
    x1 = x2;
  }

  return x1;
}

EXPORT double __chip_jn_f64(int n, double x) {
  if (n == 0)
    return __ocml_j0_f64(x);
  if (n == 1)
    return __ocml_j1_f64(x);

  double x0 = __ocml_j0_f64(x);
  double x1 = __ocml_j1_f64(x);
  for (int i = 1; i < n; ++i) {
    double x2 = (2 * i) / x * x1 - x0;
    x0 = x1;
    x1 = x2;
  }

  return x1;
}

EXPORT float __chip_yn_f32(int n, float x) {
  if (n == 0)
    return __ocml_y0_f32(x);
  if (n == 1)
    return __ocml_y1_f32(x);

  float x0 = __ocml_y0_f32(x);
  float x1 = __ocml_y1_f32(x);
  for (int i = 1; i < n; ++i) {
    float x2 = (2 * i) / x * x1 - x0;
    x0 = x1;
    x1 = x2;
  }

  return x1;
}

EXPORT double __chip_yn_f64(int n, double x) {
  if (n == 0)
    return __ocml_y0_f64(x);
  if (n == 1)
    return __ocml_y1_f64(x);

  double x0 = __ocml_y0_f64(x);
  double x1 = __ocml_y1_f64(x);
  for (int i = 1; i < n; ++i) {
    double x2 = (2 * i) / x * x1 - x0;
    x0 = x1;
    x1 = x2;
  }

  return x1;
}

EXPORT /* long */ long int __chip_llrint_f32(float x) {
  return (/* long */ long int)(rint(x));
}
EXPORT /* long */ long int __chip_llrint_f64(double x) {
  return (/* long */ long int)(rint(x));
}

EXPORT /* long */ long int __chip_llround_f32(float x) {
  return (/* long */ long int)(round(x));
}
EXPORT /* long */ long int __chip_llround_f64(double x) {
  return (/* long */ long int)(round(x));
}

EXPORT long int __chip_lrint_f32(float x) { return (long int)(rint(x)); }
EXPORT long int __chip_lrint_f64(double x) { return (long int)(rint(x)); }

EXPORT long int __chip_lround_f32(float x) { return (long int)(round(x)); }
EXPORT long int __chip_lround_f64(double x) { return (long int)(round(x)); }

OVLD float length(float4 f);
OVLD double length(double4 f);
EXPORT float __chip_norm4d_f32(float x, float y, float z, float w) {
  float4 temp = (float4)(x, y, z, w);
  return length(temp);
}
EXPORT double __chip_norm4d_f64(double x, double y, double z, double w) {
  double4 temp = (double4)(x, y, z, w);
  return length(temp);
}
EXPORT float __chip_norm3d_f32(float x, float y, float z) {
  float4 temp = (float4)(x, y, z, 0.0f);
  return length(temp);
}
EXPORT double __chip_norm3d_f64(double x, double y, double z) {
  double4 temp = (double4)(x, y, z, 0.0);
  return length(temp);
}

EXPORT float __chip_norm_f32(int dim, const float *a) {
  float r = 0;
  while (dim--) {
    r += a[0] * a[0];
    ++a;
  }

  return sqrt(r);
}

EXPORT double __chip_norm_f64(int dim, const double *a) {
  double r = 0;
  while (dim--) {
    r += a[0] * a[0];
    ++a;
  }

  return sqrt(r);
}

EXPORT float __chip_rnorm_f32(int dim, const float *a) {
  float r = 0;
  while (dim--) {
    r += a[0] * a[0];
    ++a;
  }

  return rsqrt(r);
}

EXPORT double __chip_rnorm_f64(int dim, const double *a) {
  double r = 0;
  while (dim--) {
    r += a[0] * a[0];
    ++a;
  }

  return rsqrt(r);
}

EXPORT void __chip_sincospi_f32(float x, float *sptr, float *cptr) {
  *sptr = sinpi(x);
  *cptr = cospi(x);
}

EXPORT void __chip_sincospi_f64(double x, double *sptr, double *cptr) {
  *sptr = sinpi(x);
  *cptr = cospi(x);
}

EXPORT float __chip_frexp_f32(float x, DEFAULT_AS int *i) {
  int tmp;
  float ret = frexp(x, &tmp);
  *i = tmp;
  return ret;
}
EXPORT double __chip_frexp_f64(double x, DEFAULT_AS int *i) {
  int tmp;
  double ret = frexp(x, &tmp);
  *i = tmp;
  return ret;
}

EXPORT float __chip_ldexp_f32(float x, int k) { return ldexp(x, k); }
EXPORT double __chip_ldexp_f64(double x, int k) { return ldexp(x, k); }

EXPORT float __chip_modf_f32(float x, DEFAULT_AS float *i) {
  float tmp;
  float ret = modf(x, &tmp);
  *i = tmp;
  return ret;
}
EXPORT double __chip_modf_f64(double x, DEFAULT_AS double *i) {
  double tmp;
  double ret = modf(x, &tmp);
  *i = tmp;
  return ret;
}

EXPORT float __chip_remquo_f32(float x, float y, DEFAULT_AS int *quo) {
  int tmp;
  float rem = remquo(x, y, &tmp);
  *quo = tmp;
  return rem;
}
EXPORT double __chip_remquo_f64(double x, double y, DEFAULT_AS int *quo) {
  int tmp;
  double rem = remquo(x, y, &tmp);
  *quo = tmp;
  return rem;
}

EXPORT float __chip_sincos_f32(float x, DEFAULT_AS float *cos) {
  float tmp;
  float sin = sincos(x, &tmp);
  *cos = tmp;
  return sin;
}

EXPORT double __chip_sincos_f64(double x, DEFAULT_AS double *cos) {
  double tmp;
  double sin = sincos(x, &tmp);
  *cos = tmp;
  return sin;
}

/* other */

// local_barrier
EXPORT void __chip_syncthreads() {
  // __syncthreads() must order GLOBAL memory as well as local/shared memory
  // (CUDA/HIP semantics): writes to global memory before the barrier must be
  // visible to all threads in the block afterwards. Omitting
  // CLK_GLOBAL_MEM_FENCE causes rare wrong results for kernels that hand data
  // between threads through global memory across __syncthreads() (issue #632).
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

// Work-group collectives backing __syncthreads_and/_or/_count. The barrier
// semantics are provided by __chip_syncthreads() in the callers
// (sync_and_util.hh); work_group_* are themselves convergent collectives.
EXPORT int __chip_group_all(int predicate) { return work_group_all(predicate); }

EXPORT int __chip_group_any(int predicate) { return work_group_any(predicate); }

// __syncthreads_count: returns the number of threads with a true predicate,
// not a ballot bitmask (blocks can exceed 64 threads).
EXPORT ulong __chip_group_ballot(int predicate) {
  return work_group_reduce_add(predicate ? 1 : 0);
}

// local_fence
EXPORT void __chip_threadfence_block() { mem_fence(CLK_LOCAL_MEM_FENCE); }

// global_fence — device-scoped to ensure cross-workgroup visibility
EXPORT void __chip_threadfence() {
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE,
                         memory_order_seq_cst,
                         memory_scope_device);
}

// system_fence — all-SVM-devices scope
EXPORT void __chip_threadfence_system() {
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE,
                         memory_order_seq_cst,
                         memory_scope_all_svm_devices);
}
/* memory routines */

// sets size bytes of the memory pointed to by ptr to value
// interpret ptr as a unsigned char so that it writes as bytes
EXPORT void *__chip_memset(DEFAULT_AS void *ptr, int value, size_t size) {
  unsigned char *temporary = ptr;

  for (int i = 0; i < size; i++)
    temporary[i] = value;

  return ptr;
}

EXPORT void *__chip_memcpy(DEFAULT_AS void *dest, DEFAULT_AS const void *src,
                           size_t n) {
  unsigned char *temporary_dest = dest;
  const unsigned char *temporary_src = src;

  for (int i = 0; i < n; i++)
    temporary_dest[i] = temporary_src[i];

  return dest;
}

/**********************************************************************/

EXPORT int __chip_clz_i(int var) { return clz(var); }

EXPORT long __chip_clz_li(long var) { return clz(var); }

EXPORT int __chip_ctz_i(int var) { return ctz(var); }

EXPORT long __chip_ctz_li(long var) { return ctz(var); }

/**********************************************************************/

/* We should be able to map the _system-variations to the same
   OpenCL atomics as long as we ensure the target has fine grain
   SVM atomics supported. This should be included in the device
   returning >= 6.0 compute capability.

   https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions
*/

#define DEF_CHIP_ATOMIC2_ORDER_SCOPE(NAME, OP, ORDER, SCOPE)                  \
  int OVLD atomic_##OP##_explicit (volatile __generic atomic_int *, int,      \
                                   memory_order order, memory_scope scope);   \
  uint OVLD atomic_##OP##_explicit (volatile __generic atomic_uint *, uint,   \
                                    memory_order order, memory_scope scope);  \
  ulong OVLD atomic_##OP##_explicit (volatile __generic atomic_ulong *, ulong,\
                                     memory_order order, memory_scope scope); \
  int __chip_atomic_##NAME##_i (DEFAULT_AS int *address, int i)               \
  {                                                                           \
    return atomic_##OP##_explicit (                                           \
        (volatile __generic atomic_int *)address, i,                          \
        memory_order_##ORDER, memory_scope_##SCOPE);                          \
  }                                                                           \
  uint __chip_atomic_##NAME##_u (DEFAULT_AS uint *address, uint ui)           \
  {                                                                           \
    return atomic_##OP##_explicit (                                           \
        (volatile __generic atomic_uint *)address, ui,                        \
        memory_order_##ORDER, memory_scope_##SCOPE);                          \
  }                                                                           \
  ulong __chip_atomic_##NAME##_l (DEFAULT_AS ulong *address, ulong ull)       \
  {                                                                           \
    return atomic_##OP##_explicit (                                           \
        (volatile __generic atomic_ulong *)address, ull,                      \
        memory_order_##ORDER, memory_scope_##SCOPE);                          \
  }

// CUDA's atomicAdd / atomicSub / atomicMin / ... provide atomicity only,
// not ordering — see CUDA C Programming Guide "Atomic Functions". ROCm/HIP
// matches that on AMD. Default chipStar atomics here used memory_order_seq_cst,
// which forces full device-scope acquire+release fences per atomic op on
// Intel GPU (level0/opencl), serializing every contended atomic. Switch to
// memory_order_relaxed to match CUDA/ROCm semantics (atomicity, no fences) —
// drastically faster on hot, contended atomics. The _system and _block
// variants keep seq_cst for now.
#define DEF_CHIP_ATOMIC2(NAME, OP)                                            \
  DEF_CHIP_ATOMIC2_ORDER_SCOPE (NAME, OP, relaxed, device)                    \
  DEF_CHIP_ATOMIC2_ORDER_SCOPE (NAME##_system, OP, seq_cst, all_svm_devices)  \
  DEF_CHIP_ATOMIC2_ORDER_SCOPE (NAME##_block, OP, seq_cst, work_group)

// __chip_atomic_add_i, __chip_atomic_add_u, __chip_atomic_add_l
DEF_CHIP_ATOMIC2 (add, fetch_add)

// __chip_atomic_sub_i, __chip_atomic_sub_u, __chip_atomic_sub_l
DEF_CHIP_ATOMIC2 (sub, fetch_sub)

// __chip_atomic_min_i, __chip_atomic_min_u, __chip_atomic_min_l
DEF_CHIP_ATOMIC2 (min, fetch_min)

// __chip_atomic_max_i, __chip_atomic_max_u, __chip_atomic_max_l
DEF_CHIP_ATOMIC2 (max, fetch_max)

// __chip_atomic_and_i, __chip_atomic_and_u, __chip_atomic_and_l
DEF_CHIP_ATOMIC2 (and, fetch_and)

// __chip_atomic_or_i, __chip_atomic_or_u, __chip_atomic_or_l
DEF_CHIP_ATOMIC2 (or, fetch_or)

// __chip_atomic_xor_i, __chip_atomic_xor_u, __chip_atomic_xor_l
DEF_CHIP_ATOMIC2 (xor, fetch_xor)

// __chip_atomic_xchg_i, __chip_atomic_xchg_u, __chip_atomic_xchg_l
DEF_CHIP_ATOMIC2 (exch, exchange)

#define DEF_CHIP_ATOMIC3_ORDER_SCOPE(NAME, OP, ORDER, SCOPE)                  \
  int __chip_atomic_##NAME##_i (DEFAULT_AS int *address, int cmp, int val)    \
  {                                                                           \
    atomic_##OP##_explicit ((volatile __generic atomic_int *)address,         \
                            (__generic int *)&cmp, val, memory_order_##ORDER, \
                            memory_order_##ORDER, memory_scope_##SCOPE);      \
    return cmp;                                                               \
  }                                                                           \
  uint __chip_atomic_##NAME##_u (DEFAULT_AS uint *address, uint cmp,          \
                                 uint val)                                    \
  {                                                                           \
    atomic_##OP##_explicit ((volatile __generic atomic_uint *)address,        \
                            (__generic uint *)&cmp, val,                      \
                            memory_order_##ORDER, memory_order_##ORDER,       \
                            memory_scope_##SCOPE);                            \
    return cmp;                                                               \
  }                                                                           \
  ulong __chip_atomic_##NAME##_l (DEFAULT_AS ulong *address, ulong cmp,       \
                                  ulong val)                                  \
  {                                                                           \
    atomic_##OP##_explicit ((volatile __generic atomic_ulong *)address,       \
                            (__generic ulong *)&cmp, val,                     \
                            memory_order_##ORDER, memory_order_##ORDER,       \
                            memory_scope_##SCOPE);                            \
    return cmp;                                                               \
  }

// __chip_atomic_cmpxchg_i, __chip_atomic_cmpxchg_u, __chip_atomic_cmpxchg_l
DEF_CHIP_ATOMIC3_ORDER_SCOPE (cmpxchg, compare_exchange_strong, relaxed,
                              device)

DEF_CHIP_ATOMIC3_ORDER_SCOPE (cmpxchg_system, compare_exchange_strong, relaxed,
                              all_svm_devices)

DEF_CHIP_ATOMIC3_ORDER_SCOPE (cmpxchg_block, compare_exchange_strong, relaxed,
                              work_group)

EXPORT unsigned long __chip_atomic_min_ul(DEFAULT_AS unsigned long *address, unsigned long val) {
  return (unsigned long)__chip_atomic_min_l((DEFAULT_AS ulong *)address, (ulong)val);
}

EXPORT unsigned long __chip_atomic_min_system_ul(DEFAULT_AS unsigned long *address, unsigned long val) {
  return (unsigned long)__chip_atomic_min_system_l((DEFAULT_AS ulong *)address, (ulong)val);
}

EXPORT unsigned long __chip_atomic_max_ul(DEFAULT_AS unsigned long *address, unsigned long val) {
  return (unsigned long)__chip_atomic_max_l((DEFAULT_AS ulong *)address, (ulong)val);
}

EXPORT unsigned long __chip_atomic_max_system_ul(DEFAULT_AS unsigned long *address, unsigned long val) {
  return (unsigned long)__chip_atomic_max_system_l((DEFAULT_AS ulong *)address, (ulong)val);
}

long OVLD atomic_fetch_min_explicit (volatile __generic atomic_long *, long,
                                     memory_order order, memory_scope scope);
long OVLD atomic_fetch_max_explicit (volatile __generic atomic_long *, long,
                                     memory_order order, memory_scope scope);

#define DEF_CHIP_ATOMIC_LL(NAME, OP, ORDER, SCOPE)                            \
  EXPORT long __chip_atomic_##NAME##_ll(DEFAULT_AS long *address, long val) { \
    return atomic_fetch_##OP##_explicit(                                      \
        (volatile __generic atomic_long *)address, val,                       \
        memory_order_##ORDER, memory_scope_##SCOPE);                          \
  }
DEF_CHIP_ATOMIC_LL(min, min, relaxed, device)
DEF_CHIP_ATOMIC_LL(min_system, min, seq_cst, all_svm_devices)
DEF_CHIP_ATOMIC_LL(max, max, relaxed, device)
DEF_CHIP_ATOMIC_LL(max_system, max, seq_cst, all_svm_devices)

EXPORT unsigned long __chip_atomic_cmpxchg_ul(DEFAULT_AS unsigned long *address, unsigned long compare, unsigned long val) {
  return (unsigned long)__chip_atomic_cmpxchg_l((DEFAULT_AS ulong *)address, (ulong)compare, (ulong)val);
}

EXPORT unsigned long __chip_atomic_cmpxchg_system_ul(DEFAULT_AS unsigned long *address, unsigned long compare, unsigned long val) {
  return (unsigned long)__chip_atomic_cmpxchg_system_l((DEFAULT_AS ulong *)address, (ulong)compare, (ulong)val);
}

/**************************************************************************************/
/**************************************************************************************/
/**************************************************************************************/
/**************************************************************************************/

#define DEF_CHIP_ATOMIC2F_ORDER_SCOPE(NAME, OP, ORDER, SCOPE)                  \
  float OVLD atomic_##OP##_explicit(volatile __generic float *, float,         \
                                    memory_order order, memory_scope scope);   \
  double OVLD atomic_##OP##_explicit(volatile __generic double *, double,      \
                                     memory_order order, memory_scope scope);  \
  EXPORT float __chip_atomic_##NAME##_f32(DEFAULT_AS float *address,           \
                                          float i) {                           \
    return atomic_##OP##_explicit((volatile __generic float *)address, i,      \
                                  memory_order_##ORDER, memory_scope_##SCOPE); \
  }                                                                            \
  EXPORT double __chip_atomic_##NAME##_f64(DEFAULT_AS double *address,         \
                                           double ui) {                        \
    return atomic_##OP##_explicit((volatile __generic double *)address, ui,    \
                                  memory_order_##ORDER, memory_scope_##SCOPE); \
  }

#define DEF_CHIP_ATOMIC2F(NAME, OP)                                            \
  DEF_CHIP_ATOMIC2F_ORDER_SCOPE(NAME, OP, relaxed, device)                     \
  DEF_CHIP_ATOMIC2F_ORDER_SCOPE(NAME##_system, OP, relaxed, all_svm_devices)   \
  DEF_CHIP_ATOMIC2F_ORDER_SCOPE(NAME##_block, OP, relaxed, work_group)

DEF_CHIP_ATOMIC2F(exch, exchange)

/**************************************************************************************/
/**************************************************************************************/
/**************************************************************************************/
/**************************************************************************************/

// atomicInc and atomicDec are not OpenCL atomics: each wraps around at val,
//
//   atomicInc: old >= val ? 0 : old + 1
//   atomicDec: (old == 0 || old > val) ? val : old - 1
//
// so both are compare-exchange loops. Like DEF_CHIP_ATOMIC3_ORDER_SCOPE above,
// the exchange is OpenCL 2.0's atomic_compare_exchange_strong_explicit, which
// takes a memory scope and acts on a generic pointer. The cl_khr atom_cmpxchg
// it replaces has one overload per address space, which is why atomicInc was
// split by to_global/to_local before; a generic pointer covers both spaces and
// the scope argument gives the device, system and block variants. A successful
// exchange leaves `expected` holding the value read before the update, which
// is the old value both functions return.
//
// The order is relaxed, as for the atomics CUDA's manual describes as "legacy":
// they promise atomicity, not ordering, and the scope below only names the
// set of threads the operation is atomic among. `expected` is seeded with a
// plain read through a non-atomic pointer, the same read the cl_khr version
// did and the one CUDA's own device implementations use.
#define DEF_CHIP_ATOMIC_INCDEC(NAME, EXPR, SCOPE)                             \
  uint __chip_atomic_##NAME##_u(DEFAULT_AS uint *address, uint val) {         \
    volatile __generic atomic_uint *addr =                                    \
        (volatile __generic atomic_uint *)address;                            \
    uint expected = *(volatile __generic uint *)address;                      \
    uint desired;                                                             \
    do {                                                                      \
      desired = (EXPR);                                                       \
    } while (!atomic_compare_exchange_strong_explicit(                        \
        addr, &expected, desired, memory_order_relaxed,                       \
        memory_order_relaxed, memory_scope_##SCOPE));                         \
    return expected;                                                          \
  }

#define DEF_CHIP_ATOMIC_INCDEC_SCOPES(NAME, EXPR)                             \
  DEF_CHIP_ATOMIC_INCDEC(NAME, EXPR, device)                                  \
  DEF_CHIP_ATOMIC_INCDEC(NAME##_system, EXPR, all_svm_devices)                \
  DEF_CHIP_ATOMIC_INCDEC(NAME##_block, EXPR, work_group)

// __chip_atomic_inc_u, __chip_atomic_inc_system_u, __chip_atomic_inc_block_u
DEF_CHIP_ATOMIC_INCDEC_SCOPES(inc, (expected >= val) ? 0 : (expected + 1))

// __chip_atomic_dec_u, __chip_atomic_dec_system_u, __chip_atomic_dec_block_u
DEF_CHIP_ATOMIC_INCDEC_SCOPES(
    dec, ((expected == 0) || (expected > val)) ? val : (expected - 1))

/**********************************************************************/

// Use the KHR subgroup shuffles (cl_khr_subgroup_shuffle). They lower to
// OpGroupNonUniformShuffle{,Xor}, which every OpenCL target chipStar supports
// consumes. The intel_sub_group_shuffle* builtins require SPV_INTEL_subgroups,
// which non-Intel drivers (e.g. Mali) reject at program-build time (#635).
// Kept inline (rather than a linked rtdevlib module like ballot) because some
// of those drivers also cannot clLinkProgram, so shuffle-only kernels must
// stay single-module and take the direct clBuildProgram path.
int OVLD sub_group_shuffle(int var, uint srcLane);
uint OVLD sub_group_shuffle(uint var, uint srcLane);
long OVLD sub_group_shuffle(long var, uint srcLane);
ulong OVLD sub_group_shuffle(ulong var, uint srcLane);
float OVLD sub_group_shuffle(float var, uint srcLane);
double OVLD sub_group_shuffle(double var, uint srcLane);
int OVLD sub_group_shuffle_xor(int var, uint value);
uint OVLD sub_group_shuffle_xor(uint var, uint value);
long OVLD sub_group_shuffle_xor(long var, uint value);
ulong OVLD sub_group_shuffle_xor(ulong var, uint value);
float OVLD sub_group_shuffle_xor(float var, uint value);
double OVLD sub_group_shuffle_xor(double var, uint value);

// Compute the absolute subgroup lane id for an __shfl (indexed) shuffle.
//
// CUDA semantics: when wSize < warpSize, the warp is partitioned into
// contiguous segments of `wSize` lanes, each behaving as a separate
// entity with logical lane IDs 0..wSize-1. The requested srcLane is
// taken modulo wSize (i.e. it wraps within the caller's own segment;
// srcLane values outside [0, wSize-1] never escape the segment), and it
// is then rebased onto the caller's segment. wSize is a power of two.
__attribute__((always_inline)) static int warpLaneId(int subWarpLaneId,
                                                     int wSize) {
  unsigned laneId = get_sub_group_local_id();
  unsigned segmentBase = (laneId / (unsigned)wSize) * (unsigned)wSize;
  unsigned laneInSeg = (unsigned)subWarpLaneId % (unsigned)wSize;
  return segmentBase + laneInSeg;
}

#define __SHFL(T)                                                              \
  EXPORT OVLD T __shfl(T var, int srcLane, int wSize) {                        \
    return sub_group_shuffle(var, warpLaneId(srcLane, wSize));                 \
  }

__SHFL(int);
__SHFL(uint);
__SHFL(long);
__SHFL(ulong);
__SHFL(float);

// CUDA rule: lanes may read earlier width-segments, but a source lane in a
// later segment returns the caller's own value. laneMask is not masked to the
// segment, so its high bits can select another segment.
#define __SHFL_XOR(T)                                                          \
  EXPORT OVLD T __shfl_xor(T var, int laneMask, int wSize) {                   \
    int laneId = get_sub_group_local_id();                                     \
    int segmentBase = (laneId / wSize) * wSize;                                \
    int srcLane = laneId ^ laneMask;                                           \
    if (srcLane < 0 || srcLane >= segmentBase + wSize)                         \
      srcLane = laneId;                                                        \
    return sub_group_shuffle(var, srcLane);                                    \
  }

__SHFL_XOR(int);
__SHFL_XOR(uint);
__SHFL_XOR(long);
__SHFL_XOR(ulong);
__SHFL_XOR(float);

#define __SHFL_UP(T)                                                           \
  EXPORT OVLD T __shfl_up(T var, uint delta, int wSize) {                      \
    int laneId = get_sub_group_local_id();                                     \
    int logicalSubWarp = laneId / wSize;                                       \
    int logicalSubWarpLaneId = laneId % wSize;                                 \
    int subWarpSrcId = logicalSubWarpLaneId - delta;                           \
    if (subWarpSrcId < 0)                                                      \
      subWarpSrcId = logicalSubWarpLaneId;                                     \
    return sub_group_shuffle(var, logicalSubWarp * wSize + subWarpSrcId);      \
  }

__SHFL_UP(int);
__SHFL_UP(uint);
__SHFL_UP(long);
__SHFL_UP(ulong);
__SHFL_UP(float);

#define __SHFL_DOWN(T)                                                         \
  EXPORT OVLD T __shfl_down(T var, uint delta, int wSize) {                    \
    int laneId = get_sub_group_local_id();                                     \
    int logicalSubWarp = laneId / wSize;                                       \
    int logicalSubWarpLaneId = laneId % wSize;                                 \
    int subWarpSrcId = logicalSubWarpLaneId + delta;                           \
    if (subWarpSrcId >= wSize)                                                 \
      subWarpSrcId = logicalSubWarpLaneId;                                     \
    return sub_group_shuffle(var, logicalSubWarp * wSize + subWarpSrcId);      \
  }

__SHFL_DOWN(int);
__SHFL_DOWN(uint);
__SHFL_DOWN(long);
__SHFL_DOWN(ulong);
__SHFL_DOWN(float);
#ifdef CHIP_FP64_EMU_SHUFFLE_WORKAROUND
// WORKAROUND(CHIP-SPV/chipStar#2106, intel/compute-runtime#1036): IGC
// fp64 emulation hangs on a double add of a sub-group shuffle, so shuffle the
// bits as long. Remove when IGC fixes it.
EXPORT OVLD double __shfl(double var, int srcLane, int wSize) {
  return as_double(__shfl(as_long(var), srcLane, wSize));
}
EXPORT OVLD double __shfl_xor(double var, int laneMask, int wSize) {
  return as_double(__shfl_xor(as_long(var), laneMask, wSize));
}
EXPORT OVLD double __shfl_up(double var, uint delta, int wSize) {
  return as_double(__shfl_up(as_long(var), delta, wSize));
}
EXPORT OVLD double __shfl_down(double var, uint delta, int wSize) {
  return as_double(__shfl_down(as_long(var), delta, wSize));
}
#else
__SHFL(double);
__SHFL_XOR(double);
__SHFL_UP(double);
__SHFL_DOWN(double);
#endif

// _sync shuffle variants.
//
// The `mask` argument names the set of lanes that participate in the
// exchange (they are assumed already converged). The width-parameterized
// index math is delegated to the non-sync implementations above, which are
// correct for every width in {1,2,...,warpSize} and for arbitrary srcLane/
// delta/laneMask values.
//
// Mask handling:
//  * mask == 0            : this lane does not participate; return 0.
//  * mask == 0xFFFFFFFF   : the whole warp participates -> exact semantics.
//  * any other mask       : the OpenCL/SPIR-V subgroup shuffle builtins can
//    only express whole-subgroup exchanges, so an arbitrary participation
//    mask cannot be honored in general. We fall back to the full
//    width-segment shuffle, which is correct whenever the participating
//    lanes cover complete width-segments (the common reduction pattern,
//    e.g. mask selecting every lane of each 0..width-1 segment). A truly
//    sparse/partial mask that omits lanes inside an active segment is the
//    only remaining unsupported case; results for the omitted lanes are
//    then whatever the underlying segment lane holds rather than undefined.
#define __SHFL_SYNC(T)                                                         \
  EXPORT OVLD T __shfl_sync(unsigned mask, T var, int srcLane, int width) {    \
    if (mask == 0)                                                            \
      return 0;                                                                \
    return __shfl(var, srcLane, width);                                        \
  }

#define __SHFL_UP_SYNC(T)                                                      \
  EXPORT OVLD T __shfl_up_sync(unsigned mask, T var, unsigned int delta, int width) { \
    if (mask == 0)                                                            \
      return 0;                                                                \
    return __shfl_up(var, delta, width);                                       \
  }

#define __SHFL_DOWN_SYNC(T)                                                    \
  EXPORT OVLD T __shfl_down_sync(unsigned mask, T var, unsigned int delta, int width) { \
    if (mask == 0)                                                            \
      return 0;                                                                \
    return __shfl_down(var, delta, width);                                     \
  }

#define __SHFL_XOR_SYNC(T)                                                     \
  EXPORT OVLD T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width) { \
    if (mask == 0)                                                            \
      return 0;                                                                \
    return __shfl_xor(var, laneMask, width);                                   \
  }

__SHFL_SYNC(int);
__SHFL_SYNC(uint);
__SHFL_SYNC(long);
__SHFL_SYNC(ulong);
__SHFL_SYNC(float);
__SHFL_SYNC(double);

__SHFL_UP_SYNC(int);
__SHFL_UP_SYNC(uint);
__SHFL_UP_SYNC(long);
__SHFL_UP_SYNC(ulong);
__SHFL_UP_SYNC(float);
__SHFL_UP_SYNC(double);

__SHFL_DOWN_SYNC(int);
__SHFL_DOWN_SYNC(uint);
__SHFL_DOWN_SYNC(long);
__SHFL_DOWN_SYNC(ulong);
__SHFL_DOWN_SYNC(float);
__SHFL_DOWN_SYNC(double);

__SHFL_XOR_SYNC(int);
__SHFL_XOR_SYNC(uint);
__SHFL_XOR_SYNC(long);
__SHFL_XOR_SYNC(ulong);
__SHFL_XOR_SYNC(float);
__SHFL_XOR_SYNC(double);


// The definition is linked at runtime from one of the ballot*.cl files.
EXPORT OVLD ulong __chip_ballot(int predicate);

#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
// Sub-group votes the Vulkan compiler lowers; sub-groups need not be 32 wide.
EXPORT OVLD int __chip_all(int predicate);
EXPORT OVLD int __chip_any(int predicate);
#else
EXPORT OVLD int __chip_all(int predicate) {
  return __chip_ballot(!predicate) == 0;
}

EXPORT OVLD int __chip_any(int predicate) {
  return __chip_ballot(predicate) != 0;
}
#endif

EXPORT OVLD ulong __chip_ballot_sync(unsigned mask, int predicate) {
  if (mask == 0) {
    return 0;
  } else if (mask == 0xFFFFFFFF) {
    return __chip_ballot(predicate);
  } else {
    if (get_sub_group_local_id() == 0) {
      printf("warning: Partial mask in __ballot_sync is not fully supported\n");
    }
    return __chip_ballot(predicate) & mask;
  }
}

EXPORT OVLD int __chip_any_sync(unsigned mask, int predicate) {
  if (mask == 0) {
    return 0;
  } else if (mask == 0xFFFFFFFF) {
    return __chip_any(predicate);
  } else {
    unsigned ballot = __chip_ballot(predicate) & mask;
    return ballot != 0;
  }
}

EXPORT OVLD int __chip_all_sync(unsigned mask, int predicate) {
  if (mask == 0) {
    return 1;
  } else if (mask == 0xFFFFFFFF) {
    return __chip_all(predicate);
  } else {
    unsigned ballot = __chip_ballot(predicate);
    return (ballot & mask) == mask;
  }
}


EXPORT OVLD unsigned __chip_lane_id() { return get_sub_group_local_id(); }

EXPORT OVLD unsigned __chip_warp_size() { return get_max_sub_group_size(); }

#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
EXPORT OVLD void __chip_syncwarp();
#else
EXPORT OVLD void __chip_syncwarp() {
  // CUDA's __syncwarp orders both shared and global memory.
  return sub_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}
#endif

// Targets of the c_to_opencl.def entries whose OpenCL counterpart is not a
// plain builtin.
//
// scalbln takes a long exponent and ldexp an int. ldexp already returns 0 or
// infinity for any finite nonzero x once |k| passes a few thousand, so
// clamping the exponent to int changes nothing.
static OVLD float __chip_scalbln(float x, long n) {
  return ldexp(x, (int)clamp(n, (long)INT_MIN, (long)INT_MAX));
}
static OVLD double __chip_scalbln(double x, long n) {
  return ldexp(x, (int)clamp(n, (long)INT_MIN, (long)INT_MAX));
}
// nexttowardf(x, y): y is a long double, a 64-bit double on spirv64. C
// returns y converted to float when x == y (which is how -0.0f steps to
// +0.0f), and otherwise the next float after x in the direction of y.
static float __chip_nexttoward(float x, double y) {
  if (isnan(y) || x == y)
    return (float)y;
  return nextafter(x, y > x ? INFINITY : -INFINITY);
}

// See c_to_opencl.def for details.
#define DEF_UNARY_FN_MAP(FROM_FN_, TO_FN_, TYPE_)                              \
  TYPE_ __chip_c2ocl_##FROM_FN_(TYPE_ x) { return TO_FN_(x); }
#define DEF_BINARY_FN_MAP(FROM_FN_, TO_FN_, TYPE_)                             \
  TYPE_ __chip_c2ocl_##FROM_FN_(TYPE_ x, TYPE_ y) { return TO_FN_(x, y); }
#define DEF_UNARY_FN_MAP_RET(FROM_FN_, TO_FN_, RET_TYPE_, TYPE_)               \
  RET_TYPE_ __chip_c2ocl_##FROM_FN_(TYPE_ x) { return TO_FN_(x); }
#define DEF_BINARY_FN_MAP_MIXED(FROM_FN_, TO_FN_, TYPE_, TYPE2_)               \
  TYPE_ __chip_c2ocl_##FROM_FN_(TYPE_ x, TYPE2_ y) { return TO_FN_(x, y); }
#include "c_to_opencl.def"
#undef UNARY_FN
#undef BINARY_FN


EXPORT float __chip_int_as_float(int x) { return as_float(x); }
EXPORT int __chip_float_as_int(float x) { return as_int(x); }
EXPORT float __chip_uint_as_float(uint x) { return as_float(x); }
EXPORT uint __chip_float_as_uint(float x) { return as_uint(x); }
// In HIP long long is 64-bit integer. In OpenCL it's 128-bit integer.
EXPORT long __chip_double_as_longlong(double x) { return as_long(x); }
EXPORT double __chip_longlong_as_double(long int x) { return as_double(x); }


// Returns the high 32 bits of a double as an integer
EXPORT NOINLINE int __chip_double2hiint(double x) {
  union {
    double d;
    ulong i;
  } bits;
  bits.d = x;
  return (int)(bits.i >> 32); // Always gets the high 32 bits regardless of endianness
}

// Type casting functions with proper rounding modes
// double -> float conversions (manual rounding implementation)
EXPORT NOINLINE float __chip_double2float_rd(double a) {
    ulong u = as_ulong(a);
    ulong um = u & 0xfffffffffffffUL;
    int e = (int)((u >> 52) & 0x7ff) - 1023 + 127;
    int ds = max(0, min(31, 1 - e));
    ulong t = (um | (e > -896 ? 0x0010000000000000UL : 0UL)) << (35 - ds);
    uint s = (uint)(u >> 32) & 0x80000000;
    uint m = (uint)(u >> 29) & 0x7fffff;
    uint i = 0x7f800000 | m | (um ? 0x00400000 : 0U);
    uint n = ((uint)(e << 23)) | m;
    uint d = (0x800000 | m) >> ds;
    uint v = e < 1 ? d : n;
    v += (s >> 31) & (t > 0UL);
    uint j = 0x7f7fffff + (s >> 31);
    v = e > 254 ? j : v;
    v = e == 1151 ? i : v;
    return as_float(s | v);
}

EXPORT NOINLINE float __chip_double2float_rn(double x) {
    return convert_float(x);
}

EXPORT NOINLINE float __chip_double2float_ru(double a) {
    ulong u = as_ulong(a);
    ulong um = u & 0xfffffffffffffUL;
    int e = (int)((u >> 52) & 0x7ff) - 1023 + 127;
    int ds = max(0, min(31, 1 - e));
    ulong t = (um | (e > -896 ? 0x0010000000000000UL : 0UL)) << (35 - ds);
    uint s = (uint)(u >> 32) & 0x80000000;
    uint m = (uint)(u >> 29) & 0x7fffff;
    uint i = 0x7f800000 | m | (um ? 0x00400000 : 0U);
    uint n = ((uint)(e << 23)) | m;
    uint d = (0x800000 | m) >> ds;
    uint v = e < 1 ? d : n;
    v += ~(s >> 31) & (t > 0UL);
    uint j = 0x7f800000 - (s >> 31);
    v = e > 254 ? j : v;
    v = e == 1151 ? i : v;
    return as_float(s | v);
}

EXPORT NOINLINE float __chip_double2float_rz(double a) {
    ulong u = as_ulong(a);
    ulong um = u & 0xfffffffffffffUL;
    int e = (int)((u >> 52) & 0x7ff) - 1023 + 127;
    uint s = (uint)(u >> 32) & 0x80000000;
    uint m = (uint)(u >> 29) & 0x7fffff;
    uint i = 0x7f800000 | m | (um ? 0x00400000 : 0U);
    uint n = ((uint)(e << 23)) | m;
    uint d = (0x800000 | m) >> (1 - e);
    uint v = e > 254 ? 0x7f7fffff : n;
    v = e == 1151 ? i : v;
    v = e < 1 ? d : v;
    v = e < -23 ? 0 : v;
    return as_float(s | v);
}

EXPORT NOINLINE int __chip_double2int_rd(double x) {
    return (int)floor(x);  // Round down
}

EXPORT NOINLINE int __chip_double2int_rn(double x) {
    return (int)rint(x);  // Round to nearest even
}

EXPORT NOINLINE int __chip_double2int_ru(double x) {
    return (int)ceil(x);  // Round up
}

EXPORT NOINLINE int __chip_double2int_rz(double x) {
    return (int)trunc(x);  // Round toward zero
}

EXPORT NOINLINE long __chip_double2ll_rd(double x) {
    return (long)floor(x);
}

EXPORT NOINLINE long __chip_double2ll_rn(double x) {
    return (long)rint(x);
}

EXPORT NOINLINE long __chip_double2ll_ru(double x) {
    return (long)ceil(x);
}

EXPORT NOINLINE long __chip_double2ll_rz(double x) {
    return (long)trunc(x);
}

EXPORT NOINLINE unsigned int __chip_double2uint_rd(double x) {
    return (unsigned int)max(0.0, floor(x));  // Round down, clamp to 0
}

EXPORT NOINLINE unsigned int __chip_double2uint_rn(double x) {
    return (unsigned int)max(0.0, rint(x));  // Round to nearest even, clamp to 0
}

EXPORT NOINLINE unsigned int __chip_double2uint_ru(double x) {
    return (unsigned int)max(0.0, ceil(x));  // Round up, clamp to 0
}

EXPORT NOINLINE unsigned int __chip_double2uint_rz(double x) {
    return (unsigned int)max(0.0, trunc(x));  // Round toward zero, clamp to 0
}

EXPORT NOINLINE ulong __chip_double2ull_rd(double x) {
    return (ulong)max(0.0, floor(x));
}

EXPORT NOINLINE ulong __chip_double2ull_rn(double x) {
    return (ulong)max(0.0, rint(x));
}

EXPORT NOINLINE ulong __chip_double2ull_ru(double x) {
    return (ulong)max(0.0, ceil(x));
}

EXPORT NOINLINE ulong __chip_double2ull_rz(double x) {
    return (ulong)max(0.0, trunc(x));
}

// int -> float conversions (manual rounding implementation)
EXPORT NOINLINE float __chip_int2float_rd(int i) {
    int s = i >> 31;
    uint u = as_uint((i + s) ^ s);
    uint lz = clz(u);
    uint e = 127U + 31U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffU;
    uint t = u & 0xffU;
    u = (e << 23) | (u >> 8);
    return as_float((u + ((s & t) > 0)) | (s & 0x80000000));
}

EXPORT NOINLINE float __chip_int2float_rn(int x) {
    return convert_float(x);
}

EXPORT NOINLINE float __chip_int2float_ru(int i) {
    int s = i >> 31;
    uint u = as_uint((i + s) ^ s);
    uint lz = clz(u);
    uint e = 127U + 31U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffU;
    uint t = u & 0xffU;
    u = (e << 23) | (u >> 8);
    return as_float((u + ((~s & t) > 0)) | (s & 0x80000000));
}

EXPORT NOINLINE float __chip_int2float_rz(int i) {
    int s = i >> 31;
    uint u = as_uint((i + s) ^ s);
    uint lz = clz(u);
    uint e = 127U + 31U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffU;
    u = (e << 23) | (u >> 8);
    return as_float(u | (s & 0x80000000));
}

// uint -> float conversions (manual rounding implementation)
// For uint, rtn and rtz are the same (truncate)
EXPORT NOINLINE float __chip_uint2float_rd(uint u) {
    uint lz = clz(u);
    uint e = 127U + 31U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffU;
    return as_float((e << 23) | (u >> 8));
}

EXPORT NOINLINE float __chip_uint2float_rn(unsigned int x) {
    return convert_float(x);
}

EXPORT NOINLINE float __chip_uint2float_ru(uint u) {
    uint lz = clz(u);
    uint e = 127U + 31U - lz;
    e = u ? e : 0;
    uint orig = u;
    u = (u << lz) & 0x7fffffffU;
    uint t = u & 0xffU;
    u = (e << 23) | (u >> 8);
    return as_float(u + (t > 0));
}

EXPORT NOINLINE float __chip_uint2float_rz(uint u) {
    uint lz = clz(u);
    uint e = 127U + 31U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffU;
    return as_float((e << 23) | (u >> 8));
}

// long -> float conversions (manual rounding implementation)
EXPORT NOINLINE float __chip_ll2float_rd(long l) {
    long s = l >> 63;
    ulong u = as_ulong((l + s) ^ s);
    uint lz = clz(u);
    uint e = 127U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    ulong t = u & 0xffffffffffUL;
    uint v = (e << 23) | (uint)(u >> 40);
    return as_float((v + ((s & t) > 0)) | ((uint)s & 0x80000000));
}

EXPORT NOINLINE float __chip_ll2float_rn(long x) {
    return convert_float(x);
}

EXPORT NOINLINE float __chip_ll2float_ru(long l) {
    long s = l >> 63;
    ulong u = as_ulong((l + s) ^ s);
    uint lz = clz(u);
    uint e = 127U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    ulong t = u & 0xffffffffffUL;
    uint v = (e << 23) | (uint)(u >> 40);
    return as_float((v + ((~s & t) > 0)) | ((uint)s & 0x80000000));
}

EXPORT NOINLINE float __chip_ll2float_rz(long l) {
    long s = l >> 63;
    ulong u = as_ulong((l + s) ^ s);
    uint lz = clz(u);
    uint e = 127U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    uint v = (e << 23) | (uint)(u >> 40);
    return as_float(v | ((uint)s & 0x80000000));
}

// ulong -> float conversions (manual rounding implementation)
// For ulong, rtn and rtz are the same (truncate)
EXPORT NOINLINE float __chip_ull2float_rd(ulong u) {
    uint lz = clz(u);
    uint e = 127U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    return as_float((e << 23) | (uint)(u >> 40));
}

EXPORT NOINLINE float __chip_ull2float_rn(ulong x) {
    return convert_float(x);
}

EXPORT NOINLINE float __chip_ull2float_ru(ulong u) {
    uint lz = clz(u);
    uint e = 127U + 63U - lz;
    e = u ? e : 0;
    ulong orig = u;
    u = (u << lz) & 0x7fffffffffffffffUL;
    ulong t = u & 0xffffffffffUL;
    uint v = (e << 23) | (uint)(u >> 40);
    return as_float(v + (t > 0));
}

EXPORT NOINLINE float __chip_ull2float_rz(ulong u) {
    uint lz = clz(u);
    uint e = 127U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    return as_float((e << 23) | (uint)(u >> 40));
}

EXPORT NOINLINE int __chip_double2loint(double x) {
    union {
        double d;
        struct {
            unsigned int lo;
            int hi;
        } i;
    } u;
    u.d = x;
    return u.i.lo;
}

EXPORT NOINLINE double __chip_hiloint2double(int hi, int lo) {
    union {
        double d;
        struct {
            unsigned int lo;
            int hi;
        } i;
    } u;
    u.i.hi = hi;
    u.i.lo = lo;
    return u.d;
}

EXPORT NOINLINE double __chip_int2double_rn(int x) {
    return (double)x;
}

// long -> double conversions (manual rounding implementation)
EXPORT NOINLINE double __chip_ll2double_rd(long l) {
    long s = l >> 63;
    ulong u = as_ulong((l + s) ^ s);
    uint lz = clz(u);
    uint e = 1023U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    ulong t = u & 0x7ffUL;
    u = ((ulong)e << 52) | (u >> 11);
    return as_double((u + ((s & t) > 0)) | ((ulong)s & 0x8000000000000000UL));
}

EXPORT NOINLINE double __chip_ll2double_rn(long x) {
    return convert_double(x);
}

EXPORT NOINLINE double __chip_ll2double_ru(long l) {
    long s = l >> 63;
    ulong u = as_ulong((l + s) ^ s);
    uint lz = clz(u);
    uint e = 1023U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    ulong t = u & 0x7ffUL;
    u = ((ulong)e << 52) | (u >> 11);
    return as_double((u + ((~s & t) > 0)) | ((ulong)s & 0x8000000000000000UL));
}

EXPORT NOINLINE double __chip_ll2double_rz(long l) {
    long s = l >> 63;
    ulong u = as_ulong((l + s) ^ s);
    uint lz = clz(u);
    uint e = 1023U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    u = ((ulong)e << 52) | (u >> 11);
    return as_double(u | ((ulong)s & 0x8000000000000000UL));
}

EXPORT NOINLINE double __chip_uint2double_rn(unsigned int x) {
    return (double)x;
}

// ulong -> double conversions (manual rounding implementation)
// For ulong, rtn and rtz are the same (truncate)
EXPORT NOINLINE double __chip_ull2double_rd(ulong u) {
    uint lz = clz(u);
    uint e = 1023U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    return as_double(((ulong)e << 52) | (u >> 11));
}

EXPORT NOINLINE double __chip_ull2double_rn(ulong x) {
    return convert_double(x);
}

EXPORT NOINLINE double __chip_ull2double_ru(ulong u) {
    uint lz = clz(u);
    uint e = 1023U + 63U - lz;
    e = u ? e : 0;
    ulong orig = u;
    u = (u << lz) & 0x7fffffffffffffffUL;
    ulong t = u & 0x7ffUL;
    u = ((ulong)e << 52) | (u >> 11);
    return as_double(u + (t > 0UL));
}

EXPORT NOINLINE double __chip_ull2double_rz(ulong u) {
    uint lz = clz(u);
    uint e = 1023U + 63U - lz;
    e = u ? e : 0;
    u = (u << lz) & 0x7fffffffffffffffUL;
    return as_double(((ulong)e << 52) | (u >> 11));
}

EXPORT NOINLINE int __chip_float2int_rd(float x) {
    return (int)floor(x);  // Round down
}

EXPORT NOINLINE int __chip_float2int_rn(float x) {
    return (int)rint(x);  // Round to nearest even
}

EXPORT NOINLINE int __chip_float2int_ru(float x) {
    return (int)ceil(x);  // Round up
}

EXPORT NOINLINE int __chip_float2int_rz(float x) {
    return (int)trunc(x);  // Round toward zero
}

EXPORT NOINLINE long __chip_float2ll_rd(float x) {
    return (long)floor(x);
}

EXPORT NOINLINE long __chip_float2ll_rn(float x) {
    return (long)rint(x);
}

EXPORT NOINLINE long __chip_float2ll_ru(float x) {
    return (long)ceil(x);
}

EXPORT NOINLINE long __chip_float2ll_rz(float x) {
    return (long)trunc(x);
}

EXPORT NOINLINE unsigned int __chip_float2uint_rd(float x) {
    return (unsigned int)max(0.0f, floor(x));  // Round down, clamp to 0
}

EXPORT NOINLINE unsigned int __chip_float2uint_rn(float x) {
    return (unsigned int)max(0.0f, rint(x));  // Round to nearest even, clamp to 0
}

EXPORT NOINLINE unsigned int __chip_float2uint_ru(float x) {
    return (unsigned int)max(0.0f, ceil(x));  // Round up, clamp to 0
}

EXPORT NOINLINE unsigned int __chip_float2uint_rz(float x) {
    return (unsigned int)max(0.0f, trunc(x));  // Round toward zero, clamp to 0
}

EXPORT NOINLINE ulong __chip_float2ull_rd(float x) {
    return (ulong)max(0.0f, floor(x));
}

EXPORT NOINLINE ulong __chip_float2ull_rn(float x) {
    return (ulong)max(0.0f, rint(x));
}

EXPORT NOINLINE ulong __chip_float2ull_ru(float x) {
    return (ulong)max(0.0f, ceil(x));
}

EXPORT NOINLINE ulong __chip_float2ull_rz(float x) {
    return (ulong)max(0.0f, trunc(x));
}

#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
// From the bits: NVIDIA folds the float-half-float round trip that libclc's
// convert_half_rt* compares against. Away rounds an inexact |x| up.
static _Float16 vk_cvt_f16(float x, bool Away) {
  uint a = as_uint(x) & 0x7fffffff;
  if (a > 0x7f800000)
    return (_Float16)x;
  int e = (int)(a >> 23) - 112; // the half biased exponent
  uint m = (a & 0x7fffff) | (a >= 0x800000 ? 0x800000 : 0), t, lost;
  if (a == 0x7f800000) {
    t = 0x7c00;
    lost = 0;
  } else if (e >= 31) {
    t = 0x7bff;
    lost = 1;
  } else if (e >= 1) {
    t = ((uint)e << 10) | ((a >> 13) & 0x3ff);
    lost = a & 0x1fff;
  } else {
    int sh = min(a >= 0x800000 ? 14 - e : 31, 31);
    t = m >> sh;
    lost = m & ((1u << sh) - 1);
  }
  return as_half((ushort)(((as_uint(x) >> 16) & 0x8000) |
                          (t + (Away && lost ? 1 : 0))));
}
EXPORT _Float16 __ocml_cvtrtn_f16_f32(float x) {
  return vk_cvt_f16(x, as_uint(x) >> 31);
}
EXPORT _Float16 __ocml_cvtrtp_f16_f32(float x) {
  return vk_cvt_f16(x, !(as_uint(x) >> 31));
}
EXPORT _Float16 __ocml_cvtrtz_f16_f32(float x) { return vk_cvt_f16(x, false); }
#else
// Convert float to half with round-toward-negative-infinity mode
EXPORT _Float16 __ocml_cvtrtn_f16_f32(float x) {
    _Float16 result;
    vstore_half_rtn(x, 0, (void*)&result);
    return result;
}

// Convert float to half with round-toward-positive-infinity mode
EXPORT _Float16 __ocml_cvtrtp_f16_f32(float x) {
    _Float16 result;
    vstore_half_rtp(x, 0, (void*)&result);
    return result;
}

// Convert float to half with round-toward-zero mode
EXPORT _Float16 __ocml_cvtrtz_f16_f32(float x) {
    _Float16 result;
    vstore_half_rtz(x, 0, (void*)&result);
    return result;
}

#endif

// Device memory allocation functions
extern void* __chip_malloc(unsigned int size);
extern void __chip_free(void* ptr);

// Wrapper functions for device_malloc and device_free
EXPORT void* device_malloc(unsigned int size) {
    return __chip_malloc(size);
}

EXPORT void device_free(void* ptr) {
    __chip_free(ptr);
}

// C++ operator new and delete - using mangled names for compatibility
// _Znwm is mangled name for operator new(size_t)
EXPORT void* _Znwm(size_t size) {
    return __chip_malloc((unsigned int)size);
}

// _ZdlPv is mangled name for operator delete(void*)
EXPORT void _ZdlPv(void* ptr) {
    __chip_free(ptr);
}

// _Znam is mangled name for operator new[](size_t)
EXPORT void* _Znam(size_t size) {
    return __chip_malloc((unsigned int)size);
}

// _ZdaPv is mangled name for operator delete[](void*)
EXPORT void _ZdaPv(void* ptr) {
    __chip_free(ptr);
}

// _ZdlPvm is mangled name for operator delete(void*, size_t) - sized delete
EXPORT void _ZdlPvm(void* ptr, size_t size) {
    // Size is ignored for our simple implementation
    __chip_free(ptr);
}

// _ZdaPvm is mangled name for operator delete[](void*, size_t) - sized array delete
EXPORT void _ZdaPvm(void* ptr, size_t size) {
    // Size is ignored for our simple implementation
    __chip_free(ptr);
}
