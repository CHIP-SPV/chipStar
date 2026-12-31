; A word aligned memset must not turn an int array into a byte array.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %out, i32 %i, i64 %n) {
  %a = alloca [64 x i32], align 4
  call void @llvm.memset.p0.i64(ptr align 4 %a, i8 -1, i64 256, i1 false)
  %tail = getelementptr inbounds [64 x i32], ptr %a, i64 0, i64 32
  %len = shl i64 %n, 2
  call void @llvm.memset.p0.i64(ptr align 4 %tail, i8 0, i64 %len, i1 false)
  %idx = sext i32 %i to i64
  %p = getelementptr inbounds [64 x i32], ptr %a, i64 0, i64 %idx
  %v = load i32, ptr %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
