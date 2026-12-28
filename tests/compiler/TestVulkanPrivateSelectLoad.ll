; `c ? lo[idim] : hi[idim]` on two private arrays.
; https://github.com/CHIP-SPV/chipStar/issues/2989
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
%struct.IV = type { [3 x i32] }
define spir_kernel void @k(ptr addrspace(1) %out, i32 %idim, i32 %c) {
  %lo = alloca %struct.IV, align 4
  %hi = alloca %struct.IV, align 4
  %l = addrspacecast ptr %lo to ptr addrspace(4)
  %h = addrspacecast ptr %hi to ptr addrspace(4)
  store i32 %idim, ptr addrspace(4) %l, align 4
  %l1 = getelementptr inbounds i8, ptr addrspace(4) %l, i64 4
  store i32 0, ptr addrspace(4) %l1, align 4
  %l2 = getelementptr inbounds i8, ptr addrspace(4) %l, i64 8
  store i32 0, ptr addrspace(4) %l2, align 4
  call void @llvm.memcpy.p4.p4.i64(ptr addrspace(4) align 4 %h, ptr addrspace(4) align 4 %l, i64 12, i1 false)
  %i = sext i32 %idim to i64
  %p = getelementptr inbounds [4 x i8], ptr addrspace(4) %h, i64 %i
  %v = load i32, ptr addrspace(4) %p, align 4
  %add = add nsw i32 %v, 1
  store i32 %add, ptr addrspace(4) %p, align 4
  %t = icmp eq i32 %c, 0
  %q = getelementptr inbounds [4 x i8], ptr addrspace(4) %l, i64 %i
  %s = select i1 %t, ptr addrspace(4) %p, ptr addrspace(4) %q
  %r = load i32, ptr addrspace(4) %s, align 4
  store i32 %r, ptr addrspace(1) %out, align 4
  ; A select of a select.
  %third = alloca %struct.IV, align 4
  %third.g = addrspacecast ptr %third to ptr addrspace(4)
  store i32 %r, ptr %third, align 4
  %t2 = icmp eq i32 %c, 1
  %s2 = select i1 %t2, ptr addrspace(4) %s, ptr addrspace(4) %third.g
  %r2 = load i32, ptr addrspace(4) %s2, align 4
  %o1 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 4
  store i32 %r2, ptr addrspace(1) %o1, align 4
  ret void
}
declare void @llvm.memcpy.p4.p4.i64(ptr addrspace(4), ptr addrspace(4), i64, i1)
; A phi of a select of variables, with a store to one of them before the load.
; https://github.com/CHIP-SPV/chipStar/issues/2991
define spir_kernel void @phi(ptr addrspace(1) %out, i32 %x, i32 %y, i1 %a, i1 %b) {
entry:
  %i = alloca i32, align 4
  %lo = alloca i32, align 4
  %hi = alloca i32, align 4
  store i32 %x, ptr %i, align 4
  store i32 %y, ptr %lo, align 4
  br i1 %a, label %choose, label %join
choose:
  %s = select i1 %b, ptr %lo, ptr %i
  %s2 = select i1 %a, ptr %hi, ptr %s
  br label %join
join:
  %p = phi ptr [ %s2, %choose ], [ %i, %entry ]
  store i32 %y, ptr %hi, align 4
  %v = load i32, ptr %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
; A by-value argument or a loaded buffer pointer.
; https://github.com/CHIP-SPV/chipStar/issues/2994
%struct.S = type { [6 x double] }
define spir_kernel void @mixed(ptr addrspace(1) %out, ptr addrspace(1) %table, ptr byval(%struct.S) align 8 %s, i64 %i, i1 %c) {
  %a = addrspacecast ptr %s to ptr addrspace(4)
  %g = addrspacecast ptr addrspace(1) %table to ptr addrspace(4)
  %b = load ptr addrspace(4), ptr addrspace(4) %g, align 8
  %q = getelementptr inbounds [8 x i8], ptr addrspace(4) %b, i64 %i
  %p = select i1 %c, ptr addrspace(4) %a, ptr addrspace(4) %q
  %v = load double, ptr addrspace(4) %p, align 8
  store double %v, ptr addrspace(1) %out, align 8
  ret void
}
