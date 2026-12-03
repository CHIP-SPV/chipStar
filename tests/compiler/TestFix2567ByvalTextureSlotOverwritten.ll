; A texture handle stored to a local slot which a memcpy then overwrites.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

%struct.P = type { i32, ptr addrspace(4), ptr addrspace(4) }

declare spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4), i32)
declare void @llvm.memcpy.p0.p4.i64(ptr, ptr addrspace(4), i64, i1)
declare spir_func void @clobber(ptr)

define spir_kernel void @k(ptr addrspace(1) %Out, ptr byval(%struct.P) %p, ptr addrspace(4) %Other) {
  %copy = alloca %struct.P
  %pa = addrspacecast ptr %p to ptr addrspace(4)
  %src = getelementptr inbounds i8, ptr addrspace(4) %pa, i64 8
  %h = load ptr addrspace(4), ptr addrspace(4) %src
  %dst = getelementptr inbounds i8, ptr %copy, i64 8
  store ptr addrspace(4) %h, ptr %dst
  call void @llvm.memcpy.p0.p4.i64(ptr %copy, ptr addrspace(4) %Other, i64 24, i1 false)
  %h2 = load ptr addrspace(4), ptr %dst
  %v = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %h2, i32 3)
  store <4 x float> %v, ptr addrspace(1) %Out
  ret void
}
