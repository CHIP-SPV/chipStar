; Empty inline assembly, with and without a value passing through (#2873).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @_Z1kPi(ptr addrspace(1) %o) {
entry:
  call void asm sideeffect "", ""()
  call void asm sideeffect "", "~{memory}"()
  %v = load i32, ptr addrspace(1) %o, align 4
  %w = call i32 asm sideeffect "", "=r,0"(i32 %v)
  %s = add i32 %w, 1
  store i32 %s, ptr addrspace(1) %o, align 4
  ret void
}
