#!/bin/bash
# Canary for https://github.com/CHIP-SPV/chipStar/issues/1738. MEANT TO FAIL EVENTUALLY.
# Asserts the SPIR-V backend still leaves a selection through an unstructured
# exit when two paths share an exit block beside an unreachable.
# When it fires, delete HipVulkanSingleExitPass
# (llvm_passes/HipPasses.cpp, WORKAROUND #1738), TestVulkanExitGuard and this
# test together.
set -u
LLC="@LLVM_TOOLS_BINARY_DIR@/llc"
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val || true)
[ -x "${SPIRV_VAL}" ] || { echo "FAIL: spirv-val not found"; exit 1; }
cd "$(mktemp -d)"
"$LLC" "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanExitGuard.ll" -filetype=obj -o r.spv > llc.log 2>&1 ||
  { echo "FAIL: llc rejected the module"; cat llc.log; exit 1; }
if "$SPIRV_VAL" --target-env vulkan1.3 r.spv > val.log 2>&1; then
  echo "CANARY FIRED: the structurizer output now validates, see the header"; exit 1
fi
grep -q "not via a structured exit" val.log ||
  { echo "FAIL: spirv-val rejected the module for another reason"; cat val.log; exit 1; }
echo PASSED
