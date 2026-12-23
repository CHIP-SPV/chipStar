#!/bin/bash
# A Workgroup struct with several members read as i32 words is retyped and compiles.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanRetypeStructMembers.ll" -o "${OUT}"
grep -q "global %shared_t" "${OUT}" && { echo "FAIL: struct global not retyped"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O0 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
