#!/bin/bash
# Mesa's ACO miscompiles lane + sext(lane test); see chipStar#2853.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/@TEST_NAME@.ll" -o "${OUT}"
grep -q "select i1" "${OUT}" || { echo "FAIL: no select"; exit 1; }
if grep -q "add i32 %lane, %step" "${OUT}"; then echo "FAIL: the sum remains"; exit 1; fi
if grep -q "add i32 %lane, %one" "${OUT}"; then echo "FAIL: the +1 sum remains"; exit 1; fi
echo PASSED
