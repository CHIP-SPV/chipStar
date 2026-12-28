#!/bin/bash
# A shared array accessed as a 24-byte vector and as doubles is retyped.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanRetypeVectorSize.ll" -o "${OUT}"
grep -q '^@storage\.k = .*\[24 x ' "${OUT}" || { echo "FAIL: the shared array was not retyped"; exit 1; }
echo PASSED
