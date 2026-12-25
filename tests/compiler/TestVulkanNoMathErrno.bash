#!/bin/bash
# -fno-math-errno must not turn double math into 32-bit-only GLSL.std.450 ops (#2860).
set -eu
SPIRV_VAL="@CMAKE_BINARY_DIR@/external/spirv-tools/bin/spirv-val"
[ -x "${SPIRV_VAL}" ] || SPIRV_VAL=$(command -v spirv-val || true)
[ -x "${SPIRV_VAL}" ] || { echo "FAIL: spirv-val not found"; exit 1; }
cd "$(mktemp -d)"
"@CMAKE_BINARY_DIR@/bin/hipcc" -O2 -fno-math-errno --save-temps \
  "@CMAKE_CURRENT_SOURCE_DIR@/TestVulkanNoMathErrno.hip" -o m
set -- *.img
"${SPIRV_VAL}" --target-env vulkan1.3 "$1"
echo PASSED
