; Branches sharing two return blocks (MCX, chipStar#1738).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %p) {
entry:
  %a = load volatile i32, ptr addrspace(1) %p
  %c0 = icmp eq i32 %a, 0
  br i1 %c0, label %abort, label %l1
l1:
  %b = load volatile i32, ptr addrspace(1) %p
  %c1 = icmp eq i32 %b, 1
  br i1 %c1, label %ret, label %l2
l2:
  %c = load volatile i32, ptr addrspace(1) %p
  %c2 = icmp eq i32 %c, 2
  br i1 %c2, label %ret, label %l3
l3:
  %d = load volatile i32, ptr addrspace(1) %p
  %c3 = icmp eq i32 %d, 3
  br i1 %c3, label %abort, label %ret
ret:
  store volatile i32 1, ptr addrspace(1) %p
  ret void
abort:
  store volatile i32 2, ptr addrspace(1) %p
  ret void
}

; A trap's unreachable is one of the two exit blocks too.
define spir_kernel void @trap(ptr addrspace(1) %p, i32 %x) {
b0:
  %c0 = icmp eq i32 %x, 0
  br i1 %c0, label %b1, label %b9
b1:
  %c1 = icmp eq i32 %x, 1
  br i1 %c1, label %b8, label %b5
b3:
  store volatile i32 3, ptr addrspace(1) %p
  ret void
b5:
  %c5 = icmp eq i32 %x, 5
  br i1 %c5, label %b7, label %b9
b7:
  store volatile i32 7, ptr addrspace(1) %p
  ret void
b8:
  call void @llvm.trap()
  unreachable
b9:
  %c9 = icmp eq i32 %x, 9
  br i1 %c9, label %b3, label %b8
}
declare void @llvm.trap()
