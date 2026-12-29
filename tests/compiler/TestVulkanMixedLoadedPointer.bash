#!/bin/bash
# A choice between a local array and a loaded pointer compiles to valid SPIR-V.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val)
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanMixedLoadedPointer.ll" -o "${OUT}.bc"
# clang, not llc: it is what compiles kernels, and an install may hold an older llc.
"@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  "${OUT}.bc" -o "${OUT}.spv"
"${SPIRV_VAL}" --target-env vulkan1.3 --scalar-block-layout "${OUT}.spv"
echo PASSED
