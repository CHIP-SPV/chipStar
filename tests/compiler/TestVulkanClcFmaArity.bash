#!/bin/bash
# A specialised __clc_fma must not crash the lowering, and must keep its fma.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanClcFmaArity.ll" -o "${OUT}"
grep -q "call double @llvm.fma.f64(double f0x3FEDD9AD336A0500, double f0x3FFAF154EEB562D6" "${OUT}" || { echo "FAIL: fma is gone"; exit 1; }
echo PASSED
