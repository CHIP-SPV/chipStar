#!/bin/bash
# A variable only another TU names keeps its host access kernels.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/@TEST_NAME@.ll" -o "${OUT}"
grep -q "@__chip_var_info_Unused(" "${OUT}" || { echo "FAIL: Unused was dropped"; exit 1; }
if grep -q "@__chip_var_info___hipspv_printf_buf(" "${OUT}"; then
  echo "FAIL: the unused printf buffer was lowered"; exit 1
fi
echo PASSED
