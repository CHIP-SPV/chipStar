; An argument whose pointer field is only read whole gets a pointer-free copy; an integer store over it keeps the pointer in the copy.
target datalayout = "e-p:64:64-p1:64:64-p4:64:64-i64:64-n8:16:32:64"
target triple = "spirv64-unknown-chipstar-shadervulkan"
%S = type { ptr addrspace(4), [8 x double] }

define spir_kernel void @fwd(ptr byval(%S) align 8 %f, i64 %i) {
  %p = load ptr addrspace(4), ptr %f, align 8
  %b = getelementptr inbounds nuw i8, ptr %f, i64 8
  %c = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %i
  %v = load double, ptr %c, align 8
  store double %v, ptr addrspace(4) %p, align 8
  ret void
}

define spir_kernel void @fb(ptr byval(%S) align 8 %f, i64 %i) {
  store i64 0, ptr %f, align 8
  %p = load ptr addrspace(4), ptr %f, align 8
  %b = getelementptr inbounds nuw i8, ptr %f, i64 8
  %c = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %i
  %v = load double, ptr %c, align 8
  store double %v, ptr addrspace(4) %p, align 8
  ret void
}
