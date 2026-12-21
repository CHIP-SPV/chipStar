#!/bin/bash
# The pointer-free copy must not hold pointers; an integer store over the field keeps them.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out.ll"
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanByvalPtrForward.ll" -o "${OUT}"
FWD=$(sed -n '/@fwd(/,/^}/p' "${OUT}")
echo "${FWD}" | grep -q "alloca %S," && { echo "FAIL: fwd copy holds a pointer"; exit 1; }
echo "${FWD}" | grep -q "alloca \[18 x i32\]" || { echo "FAIL: fwd has no pointer-free copy"; exit 1; }
echo "${FWD}" | grep -q "%__chip_argfield_0_0\b" || { echo "FAIL: fwd ignores the pointer argument"; exit 1; }
sed -n '/@fb(/,/^}/p' "${OUT}" | grep -q "alloca %S," || { echo "FAIL: fb lost its fallback"; exit 1; }
echo PASSED
