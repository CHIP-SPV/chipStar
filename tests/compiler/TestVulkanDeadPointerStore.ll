; A buffer pointer stored to a local that is never read back.
; https://github.com/CHIP-SPV/chipStar/issues/2986
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @k(ptr addrspace(1) %a, i64 %n) {
  %s = alloca [8 x i64], align 8
  %g = addrspacecast ptr addrspace(1) %a to ptr addrspace(4)
  store ptr addrspace(4) %g, ptr %s, align 8
  %p = getelementptr i8, ptr %s, i64 16
  store i64 %n, ptr %p, align 8
  %i = zext i1 false to i64
  %j = select i1 false, i64 0, i64 %i
  %q = getelementptr [8 x i8], ptr %p, i64 %j
  %l = load i64, ptr %q, align 8
  ret void
}
