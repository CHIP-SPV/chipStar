; byte-offset accesses as i32 into a Workgroup global typed as a struct wrapping an i64 array
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
%struct.raw = type { [32 x i64] }
@st = hidden addrspace(3) global %struct.raw poison, align 8
define spir_kernel void @k(i64 %i, ptr addrspace(1) %o) {
  %p = getelementptr inbounds [4 x i8], ptr addrspace(3) @st, i64 %i
  store i32 7, ptr addrspace(3) %p, align 4
  %v = load i32, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @st, i64 28), align 4
  store i32 %v, ptr addrspace(1) %o, align 4
  ret void
}
