; A constant expression over a vector splat, from QUDA's gauge update (#2877).
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @k(ptr addrspace(1) %p) {
  %v = shufflevector <4 x i32> <i32 undef, i32 undef, i32 extractelement (<2 x i32> bitcast (<1 x i64> splat (i64 1065353216) to <2 x i32>), i32 0), i32 extractelement (<2 x i32> bitcast (<1 x i64> splat (i64 1065353216) to <2 x i32>), i32 1)>, <4 x i32> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  store <4 x i32> %v, ptr addrspace(1) %p
  store <2 x float> <float extractelement (<2 x float> bitcast (<1 x i64> splat (i64 1065353216) to <2 x float>), i32 0), float 1.0>, ptr addrspace(1) %p
  ret void
}
