#!/bin/bash
# Canary for https://github.com/CHIP-SPV/chipStar/issues/3048: the SPIR-V
# structurizer still asserts on an endless loop with a branch. When this FAILS,
# delete HipVulkanEndlessLoopExitPass, TestVulkanEndlessLoop and this test.
set -u
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
if "@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  -x ir "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanEndlessLoop.ll" -o "${OUT}.spv" >"${OUT}.log" 2>&1; then
  echo "CANARY FIRED: the backend accepts the loop, see the header"; exit 1
fi
grep -q "cast<Ty>() argument of incompatible type" "${OUT}.log" ||
  { echo "FAIL: clang failed for another reason"; cat "${OUT}.log"; exit 1; }
echo PASSED
