target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
; A local holding a pointer next to a byte, indexed at run time from its start.
%s = type { [3 x double], i8, ptr addrspace(4) }

define spir_kernel void @k(ptr addrspace(1) %o, i64 %i, ptr addrspace(1) %q) {
entry:
  %a = alloca %s, align 8
  %c = addrspacecast ptr addrspace(1) %q to ptr addrspace(4)
  %flag = getelementptr inbounds i8, ptr %a, i64 24
  store i8 1, ptr %flag, align 8
  %p = getelementptr inbounds i8, ptr %a, i64 32
  store ptr addrspace(4) %c, ptr %p, align 8
  store double 1.0, ptr %a, align 8
  %g = getelementptr [8 x i8], ptr %a, i64 %i
  %v = load double, ptr %g, align 8
  %f = load i8, ptr %flag, align 8
  %w = uitofp i8 %f to double
  %r = fadd double %v, %w
  store double %r, ptr addrspace(1) %o, align 8
  ret void
}
