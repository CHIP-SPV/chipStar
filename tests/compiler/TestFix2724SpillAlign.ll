; Reproducer for https://github.com/CHIP-SPV/chipStar/issues/2724: spilled
; arguments are read from a buffer the host only aligns to 32.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

%struct.Big = type { [1024 x i64] }
%struct.Vec = type { <16 x float>, [1024 x i64] }

define spir_kernel void @k(ptr addrspace(1) %o, ptr byval(%struct.Vec) %v, ptr byval(%struct.Big) align 64 %b) {
entry:
  %x = load i64, ptr %b, align 8
  %e = load float, ptr %v, align 4
  %i = fptosi float %e to i64
  %s = add i64 %x, %i
  store i64 %s, ptr addrspace(1) %o, align 8
  ret void
}
