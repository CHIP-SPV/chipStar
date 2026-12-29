#!/bin/bash
# A phi of pointers into locals or shared variables that no predecessor can take the access from (#2880, #3055).
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanPointerPhiIndex.ll" -o "${OUT}"
! grep -qE "phi ptr( addrspace\(3\))? \[" "${OUT}" || { echo "FAIL: a phi of pointers is left"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O0 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
