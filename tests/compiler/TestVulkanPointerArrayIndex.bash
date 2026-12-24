#!/bin/bash
# A local array of buffer pointers read at a run-time index compiles.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanPointerArrayIndex.ll" -o "${OUT}"
! grep -q "alloca .*ptr addrspace" "${OUT}" || { echo "FAIL: a local holding pointers is left"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O0 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
