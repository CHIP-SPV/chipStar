#!/bin/bash
# A shared array element or null compiles (#1740).
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanSharedNullPointer.ll" -o "${OUT}"
! grep -q "addrspace(3) null" "${OUT}" || { echo "FAIL: a null shared pointer is left"; exit 1; }
! grep -q "select .*ptr null" "${OUT}" || { echo "FAIL: a select of a local or null is left"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O0 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
