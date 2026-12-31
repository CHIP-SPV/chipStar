; A load or store through a choice of null and a pointer uses the pointer.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k0(ptr addrspace(1) %a, i1 %c) {
entry:
  %p = load ptr addrspace(4), ptr addrspace(1) %a, align 8
  %s = select i1 %c, ptr addrspace(4) null, ptr addrspace(4) %p
  %v = load double, ptr addrspace(4) %s, align 8
  %w = fadd double %v, 1.0
  store double %w, ptr addrspace(4) %s, align 8
  ret void
}

define spir_kernel void @k1(ptr addrspace(1) %a, i1 %c) {
entry:
  %p = load ptr addrspace(4), ptr addrspace(1) %a, align 8
  %s = select i1 %c, ptr addrspace(4) %p, ptr addrspace(4) null
  %v = load double, ptr addrspace(4) %s, align 8
  %w = fadd double %v, 1.0
  store double %w, ptr addrspace(4) %s, align 8
  ret void
}
