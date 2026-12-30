; A shared pointer left in a local nothing reads must not block the array retype.
; The local is promotable only once the phi of its field addresses is indexed.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

%T = type { ptr addrspace(4), i64, i64, i64 }

@__smem = external addrspace(3) global [0 x i32]

define spir_kernel void @k(ptr byval(%T) align 8 %task, ptr addrspace(1) %out, i1 %c) {
entry:
  %t = addrspacecast ptr %task to ptr addrspace(4)
  store ptr addrspace(4) addrspacecast (ptr addrspace(3) @__smem to ptr addrspace(4)), ptr addrspace(4) %t, align 8
  %a = getelementptr i8, ptr addrspace(4) %t, i64 8
  %b = getelementptr i8, ptr addrspace(4) %t, i64 16
  br i1 %c, label %then, label %join
then:
  br label %join
join:
  %p = phi ptr addrspace(4) [ %a, %then ], [ %b, %entry ]
  store i64 0, ptr addrspace(1) %out, align 8
  %f = getelementptr i8, ptr addrspace(4) %p, i64 8
  %v = load i64, ptr addrspace(4) %f, align 8
  %o = getelementptr i8, ptr addrspace(1) %out, i64 8
  store i64 %v, ptr addrspace(1) %o, align 8
  %s = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @__smem, i64 4), align 4
  %o2 = getelementptr i8, ptr addrspace(1) %out, i64 16
  store float %s, ptr addrspace(1) %o2, align 4
  %g = load float, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @__smem, i64 72), i64 4), align 4
  %o3 = getelementptr i8, ptr addrspace(1) %out, i64 20
  store float %g, ptr addrspace(1) %o3, align 4
  ret void
}
