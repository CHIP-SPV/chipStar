; The address of shared memory as an integer, at run-time offsets (#2981).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@smem = internal addrspace(3) global [1024 x i8] poison, align 4

define spir_kernel void @k(ptr addrspace(1) %out, i64 %off, i1 %c) {
entry:
  %a = getelementptr i8, ptr addrspace(3) @smem, i64 %off
  %g = addrspacecast ptr addrspace(3) %a to ptr addrspace(4)
  %next = getelementptr i8, ptr addrspace(4) %g, i64 8
  %sel = select i1 %c, ptr addrspace(4) %g, ptr addrspace(4) %next
  %i = ptrtoint ptr addrspace(4) %sel to i64
  %j = ptrtoint ptr addrspace(4) %g to i32
  %low = and i32 %j, 7
  %wide = zext i32 %low to i64
  %sum = add i64 %i, %wide
  store i64 %sum, ptr addrspace(1) %out
  ret void
}
