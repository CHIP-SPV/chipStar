; A by-value struct carries a buffer's address in a uintptr_t field, and the
; kernel writes through it (#2850).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
declare spir_func i64 @_Z12get_local_idj(i32)
declare spir_func i64 @_Z12get_group_idj(i32)
%struct.F = type { i64, i32 }
define spir_kernel void @_Z1k1F(ptr byval(%struct.F) align 8 %f) {
entry:
  %v = getelementptr inbounds i8, ptr %f, i64 8
  %0 = load i32, ptr %v, align 8
  %1 = load i64, ptr %f, align 8
  %2 = inttoptr i64 %1 to ptr addrspace(4)
  %call = tail call spir_func i64 @_Z12get_local_idj(i32 0)
  %idx = and i64 %call, 4294967295
  %a = getelementptr inbounds nuw [4 x i8], ptr addrspace(4) %2, i64 %idx
  store i32 %0, ptr addrspace(4) %a, align 4
  ret void
}
