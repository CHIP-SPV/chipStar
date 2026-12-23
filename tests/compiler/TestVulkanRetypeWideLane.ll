; A double2 stored into a private array the pass retypes to i32 has lanes wider
; than the element; the backend must not see an i128.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %o, i64 %i, <2 x double> %v) {
  %a = alloca [128 x i32], align 16
  %p = getelementptr inbounds <2 x double>, ptr %a, i64 %i
  store <2 x double> %v, ptr %p, align 16
  %q = getelementptr inbounds i32, ptr %a, i64 %i
  %x = load i32, ptr %q, align 4
  store i32 %x, ptr addrspace(1) %o, align 4
  ret void
}

; The same through a byte array, which is what a memcpy into it retypes to.
define spir_kernel void @kb(ptr addrspace(1) %o, i64 %i, <2 x double> %v) {
  %a = alloca [512 x i8], align 16
  %p = getelementptr inbounds <2 x double>, ptr %a, i64 %i
  store <2 x double> %v, ptr %p, align 16
  %q = getelementptr inbounds i8, ptr %a, i64 %i
  %x = load i8, ptr %q, align 1
  store i8 %x, ptr addrspace(1) %o, align 1
  ret void
}
