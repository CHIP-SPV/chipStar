#!/bin/bash
# Canary for CHIP-SPV/chipStar#2984: the backend still breaks a struct phi with
# a poison input. When this FAILS, delete HipVulkanSplitStructPhisPass and this.
set -eu
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
"@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  -x ir "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanStructPhi.ll" -o "${OUT}.spv" >"${OUT}.log" 2>&1 || true
grep -q "does not dominate all uses" "${OUT}.log"
echo PASSED
