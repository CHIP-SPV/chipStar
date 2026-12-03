#!/bin/bash
# https://github.com/CHIP-SPV/chipStar/issues/2567: a texture handle read from a
# byval struct argument, directly or through a local copy, must be lowered;
# every other way for it to reach a texture call must be diagnosed.
set -u
OPT="@LLVM_TOOLS_BINARY_DIR@/opt"
PLUGIN="@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so"
SRC="@CMAKE_CURRENT_SOURCE_DIR@"
OUT="@CMAKE_CURRENT_BINARY_DIR@/TestFix2567ByvalTextureLowering"
mkdir -p "$OUT"

run() { "$OPT" -load-pass-plugin "$PLUGIN" -passes=hip-tex-lowering -S "$SRC/TestFix2567ByvalTexture$1.ll" -o "$OUT/$1.out.ll" 2> "$OUT/$1.err"; }

for t in LocalCopy SlotSwapped WithDirect; do
  run $t || { echo "FAILED: $t did not lower"; cat "$OUT/$t.err"; exit 1; }
  if grep -q "call .*@_chip_tex" "$OUT/$t.out.ll"; then echo "FAILED: $t left a _chip_tex call"; exit 1; fi
  grep -q "call spir_func <4 x float> @_Z11read_imagef14ocl_image1d_ro11ocl_sampleri(" "$OUT/$t.out.ll" || { echo "FAILED: $t has no read_image call"; exit 1; }
  grep -q "@__chip_texbyval_k = " "$OUT/$t.out.ll" || { echo "FAILED: $t has no annotation"; exit 1; }
done
grep -q '@__chip_texbyval_k = .*\[i32 4, i32 3, i32 8\]' "$OUT/WithDirect.out.ll" || { echo "FAILED: WithDirect has wrong annotation"; exit 1; }
# One image and sampler pair for the one field, however often it is read.
test "$(grep '^define' "$OUT/LocalCopy.out.ll" | grep -o 'spirv.Image' | wc -l)" -eq 1 || { echo "FAILED: not one image arg"; exit 1; }

for t in TwoSlotStores TwoSlotStoresClaimed SlotOverwritten EscapedSlot SelectDirect VolatileSlotLoad; do
  if run $t; then echo "FAILED: $t was lowered"; exit 1; fi
  grep -q "unsupported HIP texture object use" "$OUT/$t.err" || { echo "FAILED: $t has no diagnostic"; cat "$OUT/$t.err"; exit 1; }
  if grep -Eq "Assertion|PLEASE submit a bug report" "$OUT/$t.err"; then echo "FAILED: $t crashed"; exit 1; fi
done
echo "PASSED"
