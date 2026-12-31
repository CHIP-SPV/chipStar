target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %cells, ptr addrspace(1) %out, i32 %n, i64 %i) {
entry:
  %lo = alloca [3 x double], align 8
  %c = addrspacecast ptr %lo to ptr addrspace(4)
  %g = getelementptr inbounds i8, ptr %lo, i64 %i
  store double 1.0, ptr %g, align 8
  %p = load ptr addrspace(4), ptr addrspace(1) %cells, align 8
  %t = icmp sgt i32 %n, 0
  br i1 %t, label %a, label %b
a:
  br label %b
b:
  %s = phi ptr addrspace(4) [ %c, %a ], [ %p, %entry ]
  store double 2.0, ptr addrspace(1) %out, align 8
  %s8 = getelementptr inbounds i8, ptr addrspace(4) %s, i64 8
  %v = load double, ptr addrspace(4) %s8, align 8
  %o1 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 8
  store double %v, ptr addrspace(1) %o1, align 8
  ret void
}
