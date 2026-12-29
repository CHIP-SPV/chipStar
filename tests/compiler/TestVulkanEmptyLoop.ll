; An endless empty loop must not break the structured SPIR-V.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@__chipspv_abort_called = addrspace(1) global i32 0

declare spir_func void @__chipspv_abort()
declare spir_func i64 @_Z14get_local_sizej(i32)

define spir_kernel void @k(ptr addrspace(1) %a) {
entry:
  call spir_func void @f(ptr addrspace(1) %a)
  ret void
}

define internal spir_func void @f(ptr addrspace(1) %a) {
entry:
  %v = load i32, ptr addrspace(1) %a, align 4
  %z = icmp eq i32 %v, 0
  br i1 %z, label %then, label %else

then:
  %s = call spir_func i64 @_Z14get_local_sizej(i32 0)
  %c = icmp eq i64 %s, 0
  br i1 %c, label %loop, label %abort

abort:
  call spir_func void @__chipspv_abort()
  unreachable

loop:
  br label %loop

else:
  ret void
}
