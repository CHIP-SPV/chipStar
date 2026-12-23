; cuSZ lorenzo: one load through a phi of two shared arrays of different
; element types, indexed by a cast of another phi of the block (#1740).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@s_data = internal addrspace(3) global [1024 x float] undef, align 4
@s_eq = internal addrspace(3) global [1024 x i32] undef, align 4

define spir_kernel void @k(i32 %i, i32 %j, i1 %c, ptr addrspace(1) %out) {
entry:
  %x = sext i32 %i to i64
  br i1 %c, label %a, label %b

a:
  br label %b

b:
  %n = phi i32 [ %i, %entry ], [ %j, %a ]
  %base = phi ptr addrspace(3) [ @s_data, %entry ], [ @s_eq, %a ]
  %idx = zext i32 %n to i64
  %p = getelementptr inbounds [4 x i8], ptr addrspace(3) %base, i64 %idx
  %v = load i32, ptr addrspace(3) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
