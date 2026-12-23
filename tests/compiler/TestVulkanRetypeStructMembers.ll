; rocPRIM's scan storage: an i32 read at a byte offset inside an i64 of a
; shared struct with two members (#2791).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

%shared_t = type { i32, %raw_storage }
%raw_storage = type { [128 x i64] }
@storage = internal addrspace(3) global %shared_t undef, align 8

define spir_kernel void @k(ptr addrspace(1) %out) {
entry:
  %v = load i32, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @storage, i64 12), align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
