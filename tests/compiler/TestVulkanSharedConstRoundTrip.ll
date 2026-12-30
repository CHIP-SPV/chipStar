target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
@Lm = internal addrspace(3) global [32 x i32] undef, align 4
define spir_kernel void @k(i64 %i) {
  %p = getelementptr i32, ptr addrspace(4) inttoptr (i64 ptrtoint (ptr addrspace(4) addrspacecast (ptr addrspace(3) @Lm to ptr addrspace(4)) to i64) to ptr addrspace(4)), i64 %i
  store i32 1, ptr addrspace(4) %p, align 4
  ret void
}
