#!/bin/bash
# Paths sharing an exit block beside an unreachable give valid SPIR-V (#1738).
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val)
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanExitGuard.ll" -o "${OUT}.ll"
"@LLVM_TOOLS_BINARY_DIR@/llc" -filetype=obj "${OUT}.ll" -o "${OUT}.spv"
"${SPIRV_VAL}" --target-env vulkan1.3 --scalar-block-layout "${OUT}.spv"
echo PASSED
