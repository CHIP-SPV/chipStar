; SROA packs a struct of pointers, as in a zip iterator, into <3 x ptr>, which
; Vulkan cannot express.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %o) {
  %s = alloca <3 x ptr addrspace(4)>, align 32
  %d = alloca <3 x ptr addrspace(4)>, align 32
  %a4 = addrspacecast ptr addrspace(1) %a to ptr addrspace(4)
  %b4 = addrspacecast ptr addrspace(1) %b to ptr addrspace(4)
  %v0 = insertelement <3 x ptr addrspace(4)> undef, ptr addrspace(4) %a4, i64 0
  %v1 = insertelement <3 x ptr addrspace(4)> %v0, ptr addrspace(4) %b4, i64 1
  %v2 = insertelement <3 x ptr addrspace(4)> %v1, ptr addrspace(4) %a4, i64 2
  store <3 x ptr addrspace(4)> %v2, ptr %s, align 32
  %l = load <3 x ptr addrspace(4)>, ptr %s, align 32
  store <3 x ptr addrspace(4)> %l, ptr %d, align 32
  %p = load ptr addrspace(4), ptr %d, align 8
  %x = load i32, ptr addrspace(4) %p, align 4
  %o4 = addrspacecast ptr addrspace(1) %o to ptr addrspace(4)
  store i32 %x, ptr addrspace(4) %o4, align 4
  ret void
}
