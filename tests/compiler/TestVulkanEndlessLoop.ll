; A loop with no exit that contains a branch must compile.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %a, i1 %c) {
entry:
  br label %l
l:
  %v = load volatile i32, ptr addrspace(1) %a
  br i1 %c, label %l, label %t
t:
  br label %l
}

; The same inside a loop that does exit.
define spir_kernel void @nested(ptr addrspace(1) %a, i1 %c, i32 %n) {
entry:
  br label %outer
outer:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %d = icmp eq i32 %i, 3
  br i1 %d, label %l, label %latch
l:
  %v = load volatile i32, ptr addrspace(1) %a
  br i1 %c, label %l, label %t
t:
  br label %l
latch:
  %next = add i32 %i, 1
  %e = icmp slt i32 %next, %n
  br i1 %e, label %outer, label %done
done:
  ret void
}
