#!/bin/bash
# Canary for https://github.com/CHIP-SPV/chipStar/issues/2985: the backend still
# asserts on null generic pointer accesses in a second
# kernel. An LLVM without assertions may not
# abort. When this FAILS, delete skipNull in
# HipVulkanSpeculateSelectLoadsPass,
# TestVulkanNullAccess and this test.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
"@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  -x ir "@CMAKE_CURRENT_SOURCE_DIR@/CanaryVulkanNullAccess.ll" -o "${OUT}.spv" >"${OUT}.log" 2>&1 || true
grep -q "storageClassRequiresExplictLayout" "${OUT}.log"
echo PASSED
