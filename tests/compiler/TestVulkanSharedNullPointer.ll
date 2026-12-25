; Shared and private pointers that may be null (#1740, #2870).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
@m = internal addrspace(3) global [10 x [10 x i32]] poison, align 4
%struct.F2 = type { <2 x float> }
@f = internal addrspace(3) global [64 x %struct.F2] poison, align 8
@s = internal addrspace(3) global [100 x i32] poison, align 4
declare spir_func i64 @_Z12get_local_idj(i32)
define spir_kernel void @_Z1kPii(ptr addrspace(1) %o, i32 %n) {
entry:
  %local = alloca [4 x i32], align 4
  %call = call spir_func i64 @_Z12get_local_idj(i32 0)
  %t = trunc i64 %call to i32
  %c = icmp ult i32 %t, %n
  br i1 %c, label %some, label %join

some:
  %i = and i64 %call, 63
  %g = getelementptr inbounds [100 x i32], ptr addrspace(3) @s, i64 0, i64 %i
  br label %join

join:
  %p = phi ptr addrspace(3) [ null, %entry ], [ %g, %some ]
  %nn = icmp ne ptr addrspace(3) %p, null
  br i1 %nn, label %read, label %end

read:
  %v = load i32, ptr addrspace(3) %p, align 4
  %a = getelementptr inbounds i32, ptr addrspace(1) %o, i64 %call
  store i32 %v, ptr addrspace(1) %a, align 4
  br label %end

end:
  %row = getelementptr inbounds [25 x i32], ptr addrspace(3) @s, i64 %call
  %elem = getelementptr inbounds i32, ptr addrspace(3) %row, i64 %call
  %some2d = icmp ne ptr addrspace(3) %elem, null
  %w2 = zext i1 %some2d to i32
  store i32 %w2, ptr addrspace(1) %o, align 4
  %sel = select i1 %c, ptr addrspace(3) @s, ptr addrspace(3) null
  %g2 = getelementptr inbounds i32, ptr addrspace(3) %sel, i64 %call
  %v2 = load i32, ptr addrspace(3) %g2, align 4
  store i32 %v2, ptr addrspace(1) %o, align 4
  store i32 %t, ptr %local, align 4
  %priv = select i1 %c, ptr null, ptr %local
  %pg = getelementptr inbounds [4 x i8], ptr %priv, i64 %call
  %v3 = load i32, ptr %pg, align 4
  store i32 %v3, ptr addrspace(1) %o, align 4
  %row0 = getelementptr [10 x [10 x i32]], ptr addrspace(3) @m, i64 0, i64 0
  %elem0 = getelementptr [10 x i32], ptr addrspace(3) %row0, i64 0, i64 %call
  %tile = select i1 %c, ptr addrspace(3) %elem0, ptr addrspace(3) null
  %have = icmp ne ptr addrspace(3) %tile, null
  %w3 = zext i1 %have to i32
  store i32 %w3, ptr addrspace(1) %o, align 4
  %pair = getelementptr inbounds [64 x %struct.F2], ptr addrspace(3) @f, i64 0, i64 %call
  %maybe = select i1 %c, ptr addrspace(3) %pair, ptr addrspace(3) null
  %got = icmp ne ptr addrspace(3) %maybe, null
  %w4 = zext i1 %got to i32
  store i32 %w4, ptr addrspace(1) %o, align 4
  %whole = icmp ne ptr addrspace(3) @s, null
  %w = zext i1 %whole to i32
  store i32 %w, ptr addrspace(1) %o, align 4
  ret void
}
