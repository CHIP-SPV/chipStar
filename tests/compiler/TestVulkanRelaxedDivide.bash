#!/bin/bash
# A float division allowed 2.5 ulp must not get the correctly rounded llvm.fma expansion.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanRelaxedDivide.ll" -o "${OUT}"
! grep -q "llvm.fma" "${OUT}" || { echo "FAIL: relaxed division got the precise expansion"; exit 1; }
grep -q "fdiv" "${OUT}" || { echo "FAIL: division is gone"; exit 1; }
echo PASSED
