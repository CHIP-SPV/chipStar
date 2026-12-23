; SIMULATeQCD's halo functor with a 4-entry table: a by-value struct
; { const double *src; double *ptr[4]; size_t sz[4]; } whose pointer array is
; indexed at run time.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

%struct.Extract = type { ptr addrspace(4), [4 x ptr addrspace(4)], [4 x i64] }

define protected spir_kernel void @k(ptr byval(%struct.Extract) align 8 %f, i32 %n) {
entry:
  %lid = tail call spir_func i64 @_Z12get_local_idj(i32 0)
  %i = trunc i64 %lid to i32
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %if.then, label %if.end

if.then:
  %f.ascast = addrspacecast ptr %f to ptr addrspace(4)
  %hal = srem i32 %i, 4
  %src = load ptr addrspace(4), ptr addrspace(4) %f.ascast, align 8
  %site = sext i32 %i to i64
  %srcel = getelementptr inbounds [8 x i8], ptr addrspace(4) %src, i64 %site
  %v = load double, ptr addrspace(4) %srcel, align 8
  %tab = getelementptr inbounds nuw i8, ptr addrspace(4) %f.ascast, i64 8
  %halx = sext i32 %hal to i64
  %slot = getelementptr inbounds [8 x i8], ptr addrspace(4) %tab, i64 %halx
  %p = load ptr addrspace(4), ptr addrspace(4) %slot, align 8
  %szs = getelementptr inbounds nuw i8, ptr addrspace(4) %f.ascast, i64 40
  %szslot = getelementptr inbounds [8 x i8], ptr addrspace(4) %szs, i64 %halx
  %sz = load i64, ptr addrspace(4) %szslot, align 8
  %rem = urem i64 %site, %sz
  %dst = getelementptr inbounds nuw [8 x i8], ptr addrspace(4) %p, i64 %rem
  store double %v, ptr addrspace(4) %dst, align 8
  br label %if.end

if.end:
  ret void
}

declare spir_func i64 @_Z12get_local_idj(i32)
