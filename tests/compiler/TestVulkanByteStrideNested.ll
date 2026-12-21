; Two variable byte strides stacked on a by-value argument must both stay bytes:
; retyping only the inner one made the backend abort with "Cannot translate GEP
; to OpAccessChain" (#2805).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
%P = type { [2 x [2 x float]] }
define spir_kernel void @k(ptr byval(%P) %p, i64 %i, i64 %j, ptr addrspace(1) %o) {
  %x = getelementptr [4 x i8], ptr %p, i64 %i
  %y = getelementptr [8 x i8], ptr %x, i64 %j
  %a = load float, ptr %y, align 4
  store float %a, ptr addrspace(1) %o, align 4
  ret void
}
