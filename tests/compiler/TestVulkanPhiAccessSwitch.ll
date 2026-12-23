; A switch reaches b by two edges and also leaves elsewhere: the store moved
; out of b must not run on the paths to y or a (#2848).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
@s_data = internal addrspace(3) global [1024 x float] undef, align 4
@s_eq = internal addrspace(3) global [1024 x i32] undef, align 4

define spir_kernel void @k(i32 %i, i32 %j, i32 %s, ptr addrspace(1) %out) {
entry:
  %idx = zext i32 %i to i64
  switch i32 %s, label %b [ i32 1, label %b
                            i32 2, label %a
                            i32 3, label %y ]
a:
  br label %b
b:
  %base = phi ptr addrspace(3) [ @s_data, %entry ], [ @s_data, %entry ], [ @s_eq, %a ]
  %p = getelementptr inbounds [4 x i8], ptr addrspace(3) %base, i64 %idx
  store i32 7, ptr addrspace(3) %p, align 4
  ret void
y:
  ret void
}
