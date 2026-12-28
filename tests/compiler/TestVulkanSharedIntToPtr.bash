#!/bin/bash
# The aligned address is an offset into the retyped shared array.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanSharedIntToPtr.ll" -o "${OUT}"
! grep -qE 'ptrtoint ptr addrspace\(4\)|inttoptr' "${OUT}" || { echo "FAIL: an address of shared memory is left"; exit 1; }
grep -q '^@smem\.k = .*\[16384 x i32\]' "${OUT}" || { echo "FAIL: the shared array was not retyped"; exit 1; }
echo PASSED
