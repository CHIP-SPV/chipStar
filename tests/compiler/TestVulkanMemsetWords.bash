#!/bin/bash
# A word aligned memset keeps an int array an int array.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val)
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanMemsetWords.ll" -o "${OUT}.bc"
"@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  "${OUT}.bc" -o "${OUT}.spv"
"${SPIRV_VAL}" --target-env vulkan1.3 --scalar-block-layout "${OUT}.spv"
# No byte accesses are left.
! "@LLVM_TOOLS_BINARY_DIR@/llvm-dis" "${OUT}.bc" -o - | grep -E "(load|store) i8" || exit 1
echo PASSED
