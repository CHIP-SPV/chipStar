#!/bin/bash
# A by-value argument's pointer array indexed at run time compiles (#2781).
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanByvalPtrTable.ll" -o "${OUT}"
! grep -q "alloca %struct.Extract" "${OUT}" || { echo "FAIL: the copy holds pointers"; exit 1; }
! grep -q "__chip_argfield" "${OUT}" || { echo "FAIL: a table entry is still an argument"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O0 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
