; Two paths share an exit block and a third ends in unreachable.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(i1 %c) {
entry:
  br i1 %c, label %body, label %cleanup

cleanup:
  %x = icmp ne i64 0, 0
  br label %exit

body:
  br i1 %c, label %dead, label %guard

dead:
  unreachable

exit:
  ret void

guard:
  br i1 %c, label %exit, label %cleanup
}
