#!/bin/bash
# A 32-bit atomic into a shared array also accessed by bytes compiles (cuSZ).
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanRetypeAtomicWord.ll" -o "${OUT}"
grep -q '@chunk.k = .*\[1024 x i32\]' "${OUT}" || { echo "FAIL: array not retyped to the atomic's type"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O3 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
