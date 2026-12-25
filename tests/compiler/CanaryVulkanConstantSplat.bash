#!/bin/bash
# Canary for https://github.com/CHIP-SPV/chipStar/issues/2877. MEANT TO FAIL EVENTUALLY.
# Asserts SPIRVPreLegalizer still aborts on a constant expression over a vector
# splat. An LLVM without assertions may not abort; any successful compile counts
# as fixed. When it fires, delete HipVulkanFoldConstantsPass, TestVulkanConstantSplat
# and this test, then close #2877 naming the LLVM change.
set -u
LLC="@LLVM_TOOLS_BINARY_DIR@/llc"
cd "$(mktemp -d)"
cat > r.ll <<'IR'
target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @k(ptr addrspace(1) %p) {
  %v = shufflevector <4 x i32> <i32 undef, i32 undef, i32 extractelement (<2 x i32> bitcast (<1 x i64> splat (i64 1065353216) to <2 x i32>), i32 0), i32 extractelement (<2 x i32> bitcast (<1 x i64> splat (i64 1065353216) to <2 x i32>), i32 1)>, <4 x i32> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  store <4 x i32> %v, ptr addrspace(1) %p
  ret void
}
IR
if "$LLC" -O0 -filetype=obj r.ll -o r.spv > llc.log 2>&1; then
  echo "CANARY FIRED: llc now compiles the constant, see the header"; exit 1
fi
grep -q "SpvType" llc.log ||
  { echo "FAIL: llc failed for another reason"; cat llc.log; exit 1; }
echo PASSED
