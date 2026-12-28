#!/bin/bash
# Canary for https://github.com/CHIP-SPV/chipStar/issues/1738. MEANT TO FAIL EVENTUALLY.
# Asserts the SPIR-V backend still emits a misplaced OpSelectionMerge for a loop
# that was not put through StructurizeCFG.
# When it fires, try deleting the LowerSwitchPass to StructurizeCFGPass block at
# the end of addVulkanLinkTimePasses (llvm_passes/HipPasses.cpp, WORKAROUND #1738)
# and, if the suite passes, delete it and this test together.
set -u
LLC="@LLVM_TOOLS_BINARY_DIR@/llc"
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val || true)
[ -x "${SPIRV_VAL}" ] || { echo "FAIL: spirv-val not found"; exit 1; }
cd "$(mktemp -d)"
cat > r.ll <<'IR'
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(i1 %0) {
entry:
  br label %for.cond6.preheader

for.cond6.preheader:                              ; preds = %for.cond.cleanup9, %entry
  br i1 %0, label %for.cond11.preheader.epil.preheader, label %for.cond6.preheader.new

for.cond6.preheader.new:                          ; preds = %for.cond6.preheader
  br i1 %0, label %for.cond.cleanup9, label %for.cond11.preheader.epil.preheader

for.cond11.preheader.epil.preheader:              ; preds = %for.cond6.preheader.new, %for.cond6.preheader
  %1 = icmp ult i64 0, 0
  br label %for.cond.cleanup9

for.cond.cleanup9:                                ; preds = %for.cond11.preheader.epil.preheader, %for.cond6.preheader.new
  br i1 %0, label %cleanup, label %for.cond6.preheader

cleanup:                                          ; preds = %for.cond.cleanup9
  ret void
}
IR
"$LLC" -O2 r.ll -filetype=obj -o r.spv > llc.log 2>&1 ||
  { echo "FAIL: llc rejected the module"; cat llc.log; exit 1; }
if "$SPIRV_VAL" --target-env vulkan1.3 r.spv > val.log 2>&1; then
  echo "CANARY FIRED: the structurizer output now validates, see the header"; exit 1
fi
grep -q "OpSelectionMerge must immediately precede" val.log ||
  { echo "FAIL: spirv-val rejected the module for another reason"; cat val.log; exit 1; }
echo PASSED
