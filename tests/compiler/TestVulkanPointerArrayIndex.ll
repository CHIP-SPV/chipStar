; A local struct of buffer pointers, one read at a byte offset known only at run
; time.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
%struct.S = type { ptr addrspace(4), ptr addrspace(4), ptr addrspace(4) }
declare spir_func i64 @_Z12get_local_idj(i32)
define spir_kernel void @_Z1kPiS_S_l(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out, i64 %off) {
entry:
  %local = alloca %struct.S, align 8
  %cast = addrspacecast ptr %local to ptr addrspace(4)
  %a4 = addrspacecast ptr addrspace(1) %a to ptr addrspace(4)
  %b4 = addrspacecast ptr addrspace(1) %b to ptr addrspace(4)
  store ptr addrspace(4) %a4, ptr addrspace(4) %cast, align 8
  %s1 = getelementptr inbounds i8, ptr addrspace(4) %cast, i64 8
  store ptr addrspace(4) %b4, ptr addrspace(4) %s1, align 8
  %s2 = getelementptr inbounds i8, ptr addrspace(4) %cast, i64 16
  store ptr addrspace(4) %a4, ptr addrspace(4) %s2, align 8
  %s = getelementptr i8, ptr addrspace(4) %cast, i64 %off
  %p = load ptr addrspace(4), ptr addrspace(4) %s, align 8
  %i = call spir_func i64 @_Z12get_local_idj(i32 0)
  %g = getelementptr inbounds i32, ptr addrspace(4) %p, i64 %i
  %v = load i32, ptr addrspace(4) %g, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store i32 %v, ptr addrspace(1) %o, align 4
  ret void
}
