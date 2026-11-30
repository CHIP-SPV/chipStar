#!/bin/bash
# https://github.com/CHIP-SPV/chipStar/issues/2605: hip-post-link-passes must
# lower a texture call to the OpenCL read_image builtin without a linked _impl.
set -eu
"@LLVM_TOOLS_BINARY_DIR@/opt" -load-pass-plugin "@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so" \
  -passes=hip-post-link-passes -S "@CMAKE_CURRENT_SOURCE_DIR@/TestFix2605TextureBuiltin.ll" \
  -o "@CMAKE_CURRENT_BINARY_DIR@/TestFix2605TextureBuiltin.out.ll"
grep -q "call spir_func <4 x float> @_Z11read_imagef14ocl_image1d_ro11ocl_sampleri(" \
  "@CMAKE_CURRENT_BINARY_DIR@/TestFix2605TextureBuiltin.out.ll"
echo "PASSED"
