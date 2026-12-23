; cuSZ: a shared array of 64-bit elements takes a 32-bit atomic next to byte,
; 16-bit and 64-bit accesses; it must compile to valid SPIR-V.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@chunk = internal addrspace(3) global [512 x i64] undef, align 8

define spir_kernel void @k(i64 %i, i8 %b, i16 %s, ptr addrspace(1) %o) {
  %p = getelementptr inbounds i8, ptr addrspace(3) @chunk, i64 %i
  store i8 %b, ptr addrspace(3) %p, align 1
  %ps = getelementptr inbounds i16, ptr addrspace(3) @chunk, i64 %i
  store i16 %s, ptr addrspace(3) %ps, align 2
  %pw = getelementptr inbounds i32, ptr addrspace(3) @chunk, i64 %i
  %a = atomicrmw or ptr addrspace(3) %pw, i32 1 syncscope("device") monotonic, align 4
  %x = load i8, ptr addrspace(3) %p, align 1
  %y = load i16, ptr addrspace(3) %ps, align 2
  %pl = getelementptr inbounds i64, ptr addrspace(3) @chunk, i64 %i
  %z = load i64, ptr addrspace(3) %pl, align 8
  %xz = zext i8 %x to i64
  %yz = zext i16 %y to i64
  %r = add i64 %z, %xz
  %r2 = add i64 %r, %yz
  store i64 %r2, ptr addrspace(1) %o, align 8
  ret void
}
