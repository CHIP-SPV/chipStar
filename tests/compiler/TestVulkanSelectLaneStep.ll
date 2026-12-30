target triple = "spirv64-unknown-chipstar-shadervulkan"

declare i32 @llvm.spv.subgroup.local.invocation.id() #0

define spir_kernel void @k(ptr addrspace(1) %out) {
  %lane = call i32 @llvm.spv.subgroup.local.invocation.id()
  %masked = and i32 %lane, -2147483617
  %cmp = icmp sgt i32 %masked, 0
  %step = sext i1 %cmp to i32
  %prev = add i32 %lane, %step
  store i32 %prev, ptr addrspace(1) %out, align 4
  %frozen = freeze i32 %lane
  %twice = freeze i32 %frozen
  %low = srem i32 %twice, 32
  %inner = icmp slt i32 %low, 31
  %one = zext i1 %inner to i32
  %next = add i32 %lane, %one
  store volatile i32 %next, ptr addrspace(1) %out, align 4
  ret void
}

attributes #0 = { nounwind }
