#!/bin/bash
# Canary for https://github.com/CHIP-SPV/chipStar/issues/3049: the backend still
# emits an OpSwitch without a merge for an endless loop. When this FAILS, delete
# HipVulkanRemoveEmptyLoopsPass, TestVulkanEmptyLoop and this test.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val)
"@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  -x ir "@CMAKE_CURRENT_SOURCE_DIR@/CanaryVulkanEmptyLoop.ll" -o "${OUT}.spv"
"${SPIRV_VAL}" --target-env vulkan1.3 "${OUT}.spv" >"${OUT}.log" 2>&1 || true
grep -q "OpSwitch must be preceded" "${OUT}.log"
echo PASSED
