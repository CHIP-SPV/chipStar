#!/bin/bash
# native_rsqrt/divide/sqrt must not get the correctly rounded llvm.fma expansion.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanNativeMathFast.ll" -o "${OUT}"
! grep -q "llvm.fma" "${OUT}" || { echo "FAIL: native_* math got the precise expansion"; exit 1; }
! grep -q "native_" "${OUT}" || { echo "FAIL: native_* call not lowered"; exit 1; }
echo PASSED
