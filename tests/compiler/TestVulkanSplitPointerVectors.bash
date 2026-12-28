#!/bin/bash
# No vector of pointers survives the Vulkan passes.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanSplitPointerVectors.ll" -o "${OUT}"
! grep -q 'x ptr' "${OUT}" || { echo "FAIL: a vector of pointers is left"; exit 1; }
echo PASSED
