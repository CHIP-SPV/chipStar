target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %o, float %a, float %b, float %c) {
  %m0 = fmul contract float %a, %b
  %add = fadd contract float %m0, %c
  store float %add, ptr addrspace(1) %o, align 4
  %m1 = fmul contract float %a, %c
  %sub = fsub contract float %b, %m1
  %p = getelementptr float, ptr addrspace(1) %o, i64 1
  store float %sub, ptr addrspace(1) %p, align 4
  ; contraction not allowed: stays as written
  %m2 = fmul float %b, %c
  %kept = fadd float %m2, %a
  %q = getelementptr float, ptr addrspace(1) %o, i64 2
  store float %kept, ptr addrspace(1) %q, align 4
  ret void
}
