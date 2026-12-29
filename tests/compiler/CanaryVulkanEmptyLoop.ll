target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

declare spir_func i64 @_Z14get_local_sizej(i32)

define spir_kernel void @k(ptr addrspace(1) %a, ptr addrspace(1) %__chip_dg___chipspv_abort_called) {
entry:
  %v.i = load i32, ptr addrspace(1) %a, align 4
  %z.i = icmp eq i32 %v.i, 0
  br i1 %z.i, label %then.i, label %else.i

then.i:                                           ; preds = %entry
  %s.i = call spir_func i64 @_Z14get_local_sizej(i32 0)
  %c.i = icmp eq i64 %s.i, 0
  br i1 %c.i, label %loop.i, label %abort.i

abort.i:                                          ; preds = %then.i
  %0 = atomicrmw xchg ptr addrspace(1) %__chip_dg___chipspv_abort_called, i32 1 syncscope("device") monotonic, align 4
  %1 = atomicrmw or ptr addrspace(1) %__chip_dg___chipspv_abort_called, i32 0 syncscope("device") monotonic, align 4
  %2 = icmp ne i32 %1, 0
  br i1 %2, label %abort_return_bb.i, label %3

3:                                                ; preds = %abort.i
  br label %exit

loop.i:                                           ; preds = %loop.i, %then.i
  br label %loop.i

else.i:                                           ; preds = %entry
  br label %f.exit

abort_return_bb.i:                                ; preds = %abort.i
  br label %f.exit

f.exit:                                           ; preds = %abort_return_bb.i, %else.i
  %4 = atomicrmw or ptr addrspace(1) %__chip_dg___chipspv_abort_called, i32 0 syncscope("device") monotonic, align 4
  %5 = icmp eq i32 %4, 0
  br i1 %5, label %6, label %Flow

6:                                                ; preds = %f.exit
  br label %Flow

Flow:                                             ; preds = %6, %f.exit
  %7 = phi i1 [ false, %6 ], [ true, %f.exit ]
  br i1 %7, label %abort_return_bb, label %Flow1

abort_return_bb:                                  ; preds = %Flow
  br label %Flow1

Flow1:                                            ; preds = %abort_return_bb, %Flow
  br label %exit

exit:                                             ; preds = %Flow1, %3
  ret void
}
