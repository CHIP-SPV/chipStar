; A pointer that starts as null, is set to one of two private arrays, and is
; loaded from at a constant offset, then compared with null.
; https://github.com/CHIP-SPV/chipStar/issues/2999
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

; A pointer that starts as null and is set to one of two local arrays.
define spir_kernel void @k(ptr addrspace(1) %out, i32 %n) {
entry:
  %a = alloca [10 x double], align 8
  %b = alloca [10 x double], align 8
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 80, i1 false)
  call void @llvm.memset.p0.i64(ptr %b, i8 0, i64 80, i1 false)
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %set, label %use

set:
  %d = icmp sgt i32 %n, 1
  %s = select i1 %d, ptr %a, ptr %b
  br label %use

use:
  %p = phi ptr [ null, %entry ], [ %s, %set ]
  %g = getelementptr i8, ptr %p, i64 8
  br i1 %c, label %read, label %done

read:
  %v = load double, ptr %g, align 8
  store double %v, ptr addrspace(1) %out, align 8
  br label %done

done:
  %null = icmp eq ptr %p, null
  %z = zext i1 %null to i32
  store i32 %z, ptr addrspace(1) %out, align 4
  ret void
}
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
