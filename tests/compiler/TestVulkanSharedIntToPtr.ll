; A shared pointer aligned through an integer, as Kokkos' scratch allocator does.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@smem = internal addrspace(3) global [65536 x i8] poison, align 1

define spir_kernel void @k(ptr addrspace(1) %o, i64 %off) {
  %a = add i64 %off, add (i64 ptrtoint (ptr addrspace(4) addrspacecast (ptr addrspace(3) @smem to ptr addrspace(4)) to i64), i64 15)
  %b = and i64 %a, -16
  %p = inttoptr i64 %b to ptr addrspace(4)
  %r = atomicrmw add ptr addrspace(4) %p, i32 1 syncscope("device") monotonic, align 4
  store i32 %r, ptr addrspace(1) %o, align 4
  ret void
}
