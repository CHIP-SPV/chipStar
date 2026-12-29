#!/bin/bash
# https://github.com/CHIP-SPV/chipStar/issues/3045: no OpSRem in Vulkan SPIR-V.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
SPIRV_DIS="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-dis"
[ -x "${SPIRV_DIS}" ] || SPIRV_DIS=$(command -v spirv-dis)
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanSignedRem.ll" -o "${OUT}.bc"
"@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  "${OUT}.bc" -o "${OUT}.spv"
"${SPIRV_DIS}" "${OUT}.spv" -o "${OUT}.spvasm"
grep -q "OpSDiv" "${OUT}.spvasm"
grep -q "OpUMod" "${OUT}.spvasm"
if grep -q "OpSRem\|OpSMod" "${OUT}.spvasm"; then echo "FAIL: signed remainder emitted"; exit 1; fi
echo PASSED
