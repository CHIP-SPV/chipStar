; A texture handle stored to a local slot whose bytes are copied out by memcpy.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

declare spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4), i32)
declare void @llvm.memcpy.p4.p4.i64(ptr addrspace(4), ptr addrspace(4), i64, i1)

define spir_kernel void @k(ptr addrspace(1) %Obj, ptr addrspace(1) %Out, ptr addrspace(1) %Save, i64 %n) {
  %local = alloca ptr addrspace(4)
  %l = addrspacecast ptr %local to ptr addrspace(4)
  %t = addrspacecast ptr addrspace(1) %Obj to ptr addrspace(4)
  store ptr addrspace(4) %t, ptr addrspace(4) %l
  %v = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %t, i32 0)
  store <4 x float> %v, ptr addrspace(1) %Out
  %s = addrspacecast ptr addrspace(1) %Save to ptr addrspace(4)
  call void @llvm.memcpy.p4.p4.i64(ptr addrspace(4) %s, ptr addrspace(4) %l, i64 %n, i1 false)
  ret void
}
