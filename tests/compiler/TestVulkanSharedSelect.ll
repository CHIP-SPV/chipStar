; A load and a store through an index into one of two shared arrays chosen by a
; select.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
@a = internal addrspace(3) global [100 x double] poison, align 8
@b = internal addrspace(3) global [50 x double] poison, align 8
declare spir_func i64 @_Z12get_local_idj(i32)
define spir_kernel void @_Z1kPdi(ptr addrspace(1) %o, i32 %n) {
entry:
  %i = call spir_func i64 @_Z12get_local_idj(i32 0)
  %c = icmp eq i32 %n, 0
  %p = select i1 %c, ptr addrspace(3) @a, ptr addrspace(3) @b
  %g = getelementptr inbounds [8 x i8], ptr addrspace(3) %p, i64 %i
  store double 1.0, ptr addrspace(3) %g, align 8
  %v = load double, ptr addrspace(3) %g, align 8
  %q = getelementptr inbounds double, ptr addrspace(1) %o, i64 %i
  store double %v, ptr addrspace(1) %q, align 8
  ret void
}
