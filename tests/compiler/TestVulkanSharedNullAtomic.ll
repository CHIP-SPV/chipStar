; A shared pointer that may be null, as desul builds one, is used by an atomic.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@smem = internal addrspace(3) global [65536 x i8] poison, align 4

define spir_kernel void @k(ptr addrspace(1) %o, i64 %i, i1 %c) {
  %p = getelementptr inbounds i8, ptr addrspace(3) @smem, i64 %i
  %s = select i1 %c, ptr addrspace(3) null, ptr addrspace(3) %p
  store i32 0, ptr addrspace(3) null, align 4
  %r = atomicrmw add ptr addrspace(3) %s, i32 1 syncscope("device") monotonic, align 4
  %l = load i32, ptr addrspace(3) %s, align 4
  store i32 %l, ptr addrspace(1) %o, align 4
  ret void
}
