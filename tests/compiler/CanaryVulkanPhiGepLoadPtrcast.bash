#!/bin/bash
# Canary: the SPIR-V backend still aborts on a load through a GEP on a phi of
# two private arrays. https://github.com/CHIP-SPV/chipStar/issues/2999
# This FAILS once the backend accepts it: the null handling in
# collectAll and byteOffset may no longer be needed; recheck and delete this.
set -u
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.out"
if "@LLVM_TOOLS_BINARY_DIR@/clang" -cc1 -triple spirv64-unknown-chipstar-shadervulkan -emit-obj \
  "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanPrivatePhiGepLoad.ll" -o "${OUT}.spv" 2>"${OUT}.err"; then
  echo "backend accepted the input"
  exit 1
fi
grep -q "Unsupported ptrcast user" "${OUT}.err" || { cat "${OUT}.err"; exit 1; }
echo PASSED
