target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %out, i64 %x) {
entry:
  %small = alloca [16 x i64], align 8
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %next, %fill ]
  %p = getelementptr inbounds [16 x i64], ptr %small, i64 0, i64 %i
  %v = add i64 %x, %i
  store i64 %v, ptr %p, align 8
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 16
  br i1 %done, label %exit, label %fill

exit:
  %q = getelementptr inbounds [16 x i64], ptr %small, i64 0, i64 7
  %r = load i64, ptr %q, align 8
  store i64 %r, ptr addrspace(1) %out, align 8
  ret void
}
