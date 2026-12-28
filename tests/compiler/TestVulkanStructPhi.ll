target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

; A cmpxchg result merged with poison across a branch.
define spir_kernel void @k(ptr addrspace(1) %p, i32 %n) {
entry:
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %swap, label %done

swap:
  %x = cmpxchg ptr addrspace(1) %p, i32 0, i32 %n monotonic monotonic, align 4
  br label %done

done:
  %r = phi { i32, i1 } [ %x, %swap ], [ poison, %entry ]
  %v = extractvalue { i32, i1 } %r, 0
  store i32 %v, ptr addrspace(1) %p, align 4
  ret void
}
