; native_* builtins must lower to fast code, not the correctly rounded fma expansion (#2779).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

declare spir_func float @_Z12native_rsqrtf(float)
declare spir_func float @_Z13native_divideff(float, float)
declare spir_func float @_Z11native_sqrtf(float)

define spir_kernel void @k(ptr addrspace(1) %o, float %a, float %b) {
  %r = call spir_func float @_Z12native_rsqrtf(float %a)
  %d = call spir_func float @_Z13native_divideff(float %a, float %b)
  %s = call spir_func float @_Z11native_sqrtf(float %b)
  %t = fadd float %r, %d
  %u = fadd float %t, %s
  store float %u, ptr addrspace(1) %o, align 4
  ret void
}
