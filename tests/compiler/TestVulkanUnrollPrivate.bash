#!/bin/bash
# A short loop indexing a small local array is unrolled and the array goes away.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanUnrollPrivate.ll" -o "${OUT}"
if grep -qE 'alloca| phi ' "${OUT}"; then echo "FAIL: the loop over the local array remains"; exit 1; fi
echo PASSED
