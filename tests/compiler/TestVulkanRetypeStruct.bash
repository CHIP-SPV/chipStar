#!/bin/bash
# A Workgroup global typed as a struct wrapping an array must be retyped to i32 words.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanRetypeStruct.ll" -o "${OUT}"
grep -q "%struct.raw" "${OUT}" && { echo "FAIL: struct global not retyped"; exit 1; }
grep -q "\[64 x i32\]" "${OUT}" || { echo "FAIL: no i32 array global"; exit 1; }
echo PASSED
