; Two textures stored to one local slot, one of them already used directly.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

%struct.P = type { i32, ptr addrspace(4), ptr addrspace(4) }

declare spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4), i32)
declare void @llvm.memcpy.p0.p4.i64(ptr, ptr addrspace(4), i64, i1)
declare spir_func void @clobber(ptr)

define spir_kernel void @k(ptr addrspace(1) %Out, ptr byval(%struct.P) %p, i1 %c) {
entry:
  %copy = alloca %struct.P
  %pa = addrspacecast ptr %p to ptr addrspace(4)
  %s1 = getelementptr inbounds i8, ptr addrspace(4) %pa, i64 8
  %s2 = getelementptr inbounds i8, ptr addrspace(4) %pa, i64 16
  %h1 = load ptr addrspace(4), ptr addrspace(4) %s1
  %h2 = load ptr addrspace(4), ptr addrspace(4) %s2
  %e = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %h1, i32 1)
  %dst = getelementptr inbounds i8, ptr %copy, i64 8
  br i1 %c, label %a, label %b
a:
  store volatile ptr addrspace(4) %h1, ptr %dst
  br label %m
b:
  store volatile ptr addrspace(4) %h2, ptr %dst
  br label %m
m:
  %h = load volatile ptr addrspace(4), ptr %dst
  %v = call spir_func <4 x float> @_chip_tex1dfetchf(ptr addrspace(4) %h, i32 3)
  %s = fadd <4 x float> %v, %e
  store <4 x float> %s, ptr addrspace(1) %Out
  ret void
}
