target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
; A local of pointers goes away although an unused ptrtoint took its address.
%s = type { ptr addrspace(4), i32 }

define spir_kernel void @k() {
entry:
  %a = alloca %s, align 8
  call void @llvm.lifetime.start.p0(ptr %a)
  %ac = addrspacecast ptr %a to ptr addrspace(4)
  %dead = ptrtoint ptr addrspace(4) %ac to i64
  ret void
}
declare void @llvm.lifetime.start.p0(ptr)
