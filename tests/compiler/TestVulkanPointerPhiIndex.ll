; A pointer into a local, chosen by a branch and read after a later store, as in
; QUDA's Wilson dslash (ghost[0] or ghost[1] of its copy of the argument).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @k(i32 %c, ptr byval([2 x i32]) align 4 %a, ptr addrspace(1) %out) {
entry:
  %s = alloca [2 x i32], align 4
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %s, ptr align 4 %a, i64 8, i1 false)
  %s1 = getelementptr inbounds i8, ptr %s, i64 4
  %cond = icmp eq i32 %c, 0
  br i1 %cond, label %then, label %join
then:
  store i32 1, ptr addrspace(1) %out, align 4
  br label %join
join:
  %p = phi ptr [ %s, %then ], [ %s1, %entry ]
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 7, ptr addrspace(1) %o1, align 4
  %cond2 = icmp sgt i32 %c, 5
  br i1 %cond2, label %more, label %done
more:
  store i32 2, ptr %s, align 4
  br label %done
done:
  %v = load i32, ptr %p, align 4
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 2
  store i32 %v, ptr addrspace(1) %o2, align 4
  ret void
}

; A store through the phi with another store before it, as in MFEM CalcEigenvalues<3>.
define spir_kernel void @s(i1 %c, ptr addrspace(1) %out) {
entry:
  %x = alloca double, align 8
  %y = alloca double, align 8
  %z = alloca double, align 8
  store double 1.0, ptr %x
  store double 2.0, ptr %y
  br i1 %c, label %then, label %join
then:
  br label %join
join:
  %p = phi ptr [ %x, %then ], [ %y, %entry ]
  store double 3.0, ptr %z
  store double 4.0, ptr %p
  %a = load volatile double, ptr %x
  %b = load volatile double, ptr %y
  %d = load volatile double, ptr %z
  %s = fadd double %a, %b
  %t = fadd double %s, %d
  store double %t, ptr addrspace(1) %out
  ret void
}
; By-value arguments as the locals, with a computed address nobody uses.
define spir_kernel void @b(i32 %c, ptr byval([2 x i32]) align 4 %a, ptr byval([2 x i32]) align 4 %a2, ptr addrspace(1) %out) {
entry:
  %cond = icmp eq i32 %c, 0
  br i1 %cond, label %then, label %join
then:
  store i32 1, ptr addrspace(1) %out, align 4
  br label %join
join:
  %p = phi ptr [ %a, %then ], [ %a2, %entry ]
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 7, ptr addrspace(1) %o1, align 4
  %cond2 = icmp sgt i32 %c, 5
  br i1 %cond2, label %more, label %done
more:
  store i32 2, ptr %a, align 4
  br label %done
done:
  %dead = getelementptr inbounds i8, ptr %p, i64 4
  %v = load i32, ptr %p, align 4
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 2
  store i32 %v, ptr addrspace(1) %o2, align 4
  ret void
}


; A store sunk below other accesses, through a phi of two shared variables (#3055).
@sa = internal addrspace(3) global i32 poison, align 4
@sb = internal addrspace(3) global i32 poison, align 4
define spir_kernel void @w(i1 %c, ptr addrspace(1) %out) {
entry:
  br i1 %c, label %then, label %join
then:
  br label %join
join:
  %p = phi ptr addrspace(3) [ @sa, %then ], [ @sb, %entry ]
  store i32 7, ptr addrspace(1) %out, align 4
  store i32 0, ptr addrspace(3) %p, align 4
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
