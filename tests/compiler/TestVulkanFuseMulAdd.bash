#!/bin/bash
# a*b+c is fused where the instructions allow contraction, and only there.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanFuseMulAdd.ll" -o "${OUT}"
[ "$(grep -c 'call contract float @llvm.fma' "${OUT}")" = 2 ] || { echo "FAIL: expected two fused operations"; exit 1; }
grep -q 'fmul float %b, %c' "${OUT}" || { echo "FAIL: fused without the contract flag"; exit 1; }
echo PASSED
