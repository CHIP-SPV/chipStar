#!/bin/bash
# Reproducer for https://github.com/CHIP-SPV/chipStar/issues/2724.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/@TEST_NAME@.ll" -o "${OUT}"
# The host aligns spill slots to 32, so neither the spill-buffer parameters nor
# the copies out of them may claim more.
grep -E "^define spir_kernel void @k\(" "${OUT}" || { echo FAIL; exit 1; }
grep -E "^define spir_kernel void @k\(.*align (64|128)" "${OUT}" && { echo FAIL; exit 1; }
grep -E "memcpy.*addrspace\(1\) align (64|128) " "${OUT}" && { echo FAIL; exit 1; }
# The backend emits one memory operand from the destination, so cap that too.
grep -E "memcpy.*\(ptr align (64|128) " "${OUT}" && { echo FAIL; exit 1; }
grep -E "memcpy.*addrspace\(1\) align 32 " "${OUT}" || { echo FAIL; exit 1; }
# The local copies keep the type's alignment.
grep -E "alloca %struct.Vec, align 64" "${OUT}" || { echo FAIL; exit 1; }
echo PASSED
