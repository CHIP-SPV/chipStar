; A signed remainder must not reach SPIR-V as OpSRem.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %o, i32 %a, i32 %b, <2 x i64> %c, <2 x i64> %d) {
entry:
  %r = srem i32 %a, %b
  store i32 %r, ptr addrspace(1) %o, align 4
  %v = srem <2 x i64> %c, %d
  %p = getelementptr inbounds i8, ptr addrspace(1) %o, i64 16
  store <2 x i64> %v, ptr addrspace(1) %p, align 16
  ret void
}

; Non-negative operands need only the unsigned remainder.
define spir_kernel void @nonneg(ptr addrspace(1) %o, i32 %a, i32 %b) {
entry:
  %x = lshr i32 %a, 1
  %y = lshr i32 %b, 1
  %r = srem i32 %x, %y
  store i32 %r, ptr addrspace(1) %o, align 4
  ret void
}
