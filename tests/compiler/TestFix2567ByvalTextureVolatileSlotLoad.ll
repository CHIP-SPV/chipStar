; A direct texture argument stored to a local slot that a volatile i32 load partly reads.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

declare spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4), i32)

define spir_kernel void @k(ptr addrspace(1) %Out, ptr addrspace(1) %Obj) {
  %t = addrspacecast ptr addrspace(1) %Obj to ptr addrspace(4)
  %slot = alloca ptr addrspace(4)
  store ptr addrspace(4) %t, ptr %slot
  %i = load volatile i32, ptr %slot
  %v = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %t, i32 %i)
  store <4 x float> %v, ptr addrspace(1) %Out
  ret void
}
