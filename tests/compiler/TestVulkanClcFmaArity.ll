; IPO specialised libclc's __clc_fma to one argument, keeping the mangled name.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %o, double %v) {
  %r = call spir_func double @_Z9__clc_fmaddd(double %v)
  store double %r, ptr addrspace(1) %o, align 8
  ret void
}

define internal spir_func double @_Z9__clc_fmaddd(double %0) {
  %2 = call double @llvm.fma.f64(double 0x3FEDD9AD336A0500, double 0x3FFAF154EEB562D6, double %0)
  ret double %2
}

declare double @llvm.fma.f64(double, double, double)
