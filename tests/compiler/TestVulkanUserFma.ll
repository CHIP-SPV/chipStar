; A program's own fma, of integers or mixed types, keeps its body.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_func i64 @_Z3fmalll(i64 %a, i64 %b, i64 %c) noinline {
  %m = mul i64 %a, %b
  %r = add i64 %m, %c
  ret i64 %r
}

define spir_func double @_Z3fmafdd(float %a, double %b, double %c) noinline {
  %e = fpext float %a to double
  %m = fmul double %e, %b
  %r = fadd double %m, %c
  ret double %r
}

define spir_kernel void @k(ptr addrspace(1) %o, i64 %x, float %y) {
  %i = call spir_func i64 @_Z3fmalll(i64 %x, i64 3, i64 5)
  store i64 %i, ptr addrspace(1) %o, align 8
  %d = call spir_func double @_Z3fmafdd(float %y, double 3.0, double 5.0)
  %p = getelementptr i8, ptr addrspace(1) %o, i64 8
  store double %d, ptr addrspace(1) %p, align 8
  ret void
}
