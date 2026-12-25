; A struct in shared memory accessed as words, one store with alignment 1, and
; loaded whole as a volatile i64 (#2863).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
%struct.H = type <{ i32, i32 }>
@s = internal addrspace(3) global %struct.H poison, align 8
define spir_kernel void @_Z1kPm(ptr addrspace(1) %out) {
entry:
  store i32 0, ptr addrspace(3) @s, align 4
  store i32 7, ptr addrspace(3) getelementptr inbounds (i8, ptr addrspace(3) @s, i64 4), align 1
  %v = load volatile i64, ptr addrspace(3) @s, align 8
  store i64 %v, ptr addrspace(1) %out, align 8
  ret void
}
