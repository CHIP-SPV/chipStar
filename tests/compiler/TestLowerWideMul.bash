#!/bin/bash
# Guards the hip-lower-wide-mul pass. From LLVM 22 on, -O2 turns a portable
# 64x64 multiply into a 128-bit multiply, which neither SPIR-V path can emit
# (and which IGC miscomputes under SPV_INTEL_arbitrary_precision_integers).
#
# Like TestFix1577PointerVectors.bash, this runs the real chipStar pipeline and
# then real SPIR-V emission, so without the pass it fails the way users see it:
# llvm-spirv stops at "InvalidBitWidth: Invalid bit width in input: 128" and the
# in-tree backend asks for SPV_ALTERA_arbitrary_precision_integers. At least one
# emitter must be exercised: a run that checks neither proves nothing, and fails.
set -eu

SRC_DIR="@CMAKE_CURRENT_SOURCE_DIR@"
OPT="@LLVM_TOOLS_BINARY_DIR@/opt"
CLANG="@LLVM_TOOLS_BINARY_DIR@/clang"
LLVM_DIS="@LLVM_TOOLS_BINARY_DIR@/llvm-dis"
LLVM_SPIRV="@LLVM_SPIRV@"
PLUGIN="@CMAKE_BINARY_DIR@/lib/libLLVMHipSpvPasses.so"
OUT="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.d"

[ -x "${OPT}" ] || { echo "opt not found at ${OPT}; skipping"; exit 0; }
[ -f "${PLUGIN}" ] || { echo "pass plugin not built; skipping"; exit 0; }

mkdir -p "${OUT}"
cd "${OUT}"

printf 'define void @probe() {\nentry:\n  ret void\n}\n' > probe.ll
if "${CLANG}" -cc1 -triple spirv64v1.3-unknown-chipstar -emit-obj \
        probe.ll -o probe.img > probe.log 2>&1; then
  HAVE_BACKEND=1
else
  HAVE_BACKEND=0
  echo "note: no in-tree SPIR-V backend in this toolchain, skipping that half"
fi

HAVE_TRANSLATOR=0
if [ "${LLVM_SPIRV}" != "NOT_NEEDED" ] && [ -x "${LLVM_SPIRV}" ]; then
  HAVE_TRANSLATOR=1
fi

if [ "${HAVE_BACKEND}" -eq 0 ] && [ "${HAVE_TRANSLATOR}" -eq 0 ]; then
  echo "FAIL: neither the in-tree SPIR-V backend nor llvm-spirv is available,"
  echo "      so this test would prove nothing. Check the toolchain configuration."
  exit 1
fi

"${OPT}" -load-pass-plugin "${PLUGIN}" -passes=hip-post-link-passes \
    "${SRC_DIR}/TestLowerWideMul.ll" -o lowered.bc

# 1. No 128-bit integer may be left. Match the type, not SSA names such as
#    %retval.0.i128.
"${LLVM_DIS}" lowered.bc -o lowered.ll
if grep -qE '[ (<]i128[ ,)>]' lowered.ll; then
  echo "FAIL: a 128-bit integer survived hip-post-link-passes"
  grep -nE '[ (<]i128[ ,)>]' lowered.ll | head -5
  exit 1
fi
echo "checked: no i128 left after hip-post-link-passes"

# 2. The in-tree SPIR-V backend.
if [ "${HAVE_BACKEND}" -eq 1 ]; then
  if ! "${CLANG}" -cc1 -triple spirv64v1.3-unknown-chipstar -emit-obj \
          lowered.bc -o backend.img > backend.log 2>&1; then
    echo "FAIL: the in-tree SPIR-V backend could not emit the lowered module"
    grep -iE "error" backend.log | head -3
    exit 1
  fi
  echo "checked: in-tree SPIR-V backend emitted the lowered module"
fi

# 3. The external translator, with the extension set chipStar permits.
if [ "${HAVE_TRANSLATOR}" -eq 1 ]; then
  EXTS="-all,+SPV_INTEL_function_pointers,+SPV_INTEL_subgroups"
  EXTS="${EXTS},+SPV_KHR_bit_instructions,+SPV_EXT_shader_atomic_float_add"
  if ! "${LLVM_SPIRV}" "--spirv-ext=${EXTS}" lowered.bc -o translated.spv \
          > translate.log 2>&1; then
    echo "FAIL: llvm-spirv could not translate the lowered module"
    head -3 translate.log
    exit 1
  fi
  echo "checked: llvm-spirv translated the lowered module"
fi

echo "PASSED"
