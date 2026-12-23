#!/bin/bash
# A store moved out of a block a switch reaches twice runs only on the paths into it.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanPhiAccessSwitch.ll" -o "${OUT}"
# The entry block ends at the first branch; no store may precede it.
! sed -n '/^entry:/,/^  br /p' "${OUT}" | grep -q "store" || { echo "FAIL: store before the switch"; exit 1; }
[ "$(grep -c 'store i32 7' "${OUT}")" = 2 ] || { echo "FAIL: expected one store per array"; exit 1; }
"@LLVM_TOOLS_BINARY_DIR@/llc" -O3 -filetype=obj "${OUT}" -o /dev/null
echo PASSED
