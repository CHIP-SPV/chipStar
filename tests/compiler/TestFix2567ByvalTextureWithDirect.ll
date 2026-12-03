; A direct texture argument followed by a byval struct with a texture field.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

%struct.P = type { i32, ptr addrspace(4), ptr addrspace(4) }

declare spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4), i32)
declare void @llvm.memcpy.p0.p4.i64(ptr, ptr addrspace(4), i64, i1)
declare spir_func void @clobber(ptr)

define spir_kernel void @k(ptr addrspace(1) %Out, ptr addrspace(1) %Obj, ptr byval(%struct.P) %p) {
  %t = addrspacecast ptr addrspace(1) %Obj to ptr addrspace(4)
  %pa = addrspacecast ptr %p to ptr addrspace(4)
  %src = getelementptr inbounds i8, ptr addrspace(4) %pa, i64 8
  %h = load ptr addrspace(4), ptr addrspace(4) %src
  %a = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %t, i32 3)
  %b = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %h, i32 4)
  %s = fadd <4 x float> %a, %b
  store <4 x float> %s, ptr addrspace(1) %Out
  ret void
}
