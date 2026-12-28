#!/bin/bash
# No null shared pointer is left, and the array is retyped for the atomic.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanSharedNullAtomic.ll" -o "${OUT}"
! grep -q 'addrspace(3) null' "${OUT}" || { echo "FAIL: a null shared pointer is left"; exit 1; }
grep -q '^@smem\.k = .*\[16384 x i32\]' "${OUT}" || { echo "FAIL: the shared array was not retyped"; exit 1; }
echo PASSED
