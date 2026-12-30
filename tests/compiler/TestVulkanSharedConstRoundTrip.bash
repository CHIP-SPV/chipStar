#!/bin/bash
# A shared address through a constant integer round trip is still shared.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/@TEST_NAME@.ll" -o "${OUT}"
if grep -q "inttoptr" "${OUT}"; then echo "FAIL: the round trip remains"; exit 1; fi
grep -q "store i32 1, ptr addrspace(3)" "${OUT}" || { echo "FAIL: not a shared store"; exit 1; }
echo PASSED
