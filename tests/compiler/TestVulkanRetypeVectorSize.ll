; A <6 x i32> is 24 bytes, although its alloc size is 32: a shared i64 array
; holding one next to doubles, as rocPRIM's raw_storage does, must be retyped.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@storage = internal addrspace(3) global { [24 x i64] } undef, align 8

define spir_kernel void @k(ptr addrspace(1) %o, <6 x i32> %v, i64 %i) {
  %p = getelementptr inbounds [24 x i8], ptr addrspace(3) @storage, i64 %i
  store <6 x i32> %v, ptr addrspace(3) %p, align 8
  %d = load double, ptr addrspace(3) %p, align 8
  store double %d, ptr addrspace(1) %o, align 8
  ret void
}
