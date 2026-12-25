#!/bin/bash
# A packed shared struct compiles to words (#2863).
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanPackedSharedStruct.ll" -o "${OUT}"
grep -q "addrspace(3) global \[2 x i32\]" "${OUT}" || { echo "FAIL: the struct is not an array of words"; exit 1; }
[ "$(grep -c "load volatile i32" "${OUT}")" = 2 ] || { echo "FAIL: the volatile load is not two volatile words"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O0 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
