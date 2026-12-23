; -fno-hip-fp32-correctly-rounded-divide-sqrt marks a float division as allowed
; 2.5 ulp; it must stay a plain fdiv, not the correctly rounded expansion (#2778).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %o, float %a, float %b) {
  %d = fdiv float %a, %b, !fpmath !0
  store float %d, ptr addrspace(1) %o, align 4
  ret void
}

!0 = !{float 2.500000e+00}
