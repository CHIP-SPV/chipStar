#=============================================================================
#  CMake build system files
#
#  Copyright (c) 2022 chipStar developers
#
#  Permission is hereby granted, free of charge, to any person obtaining a copy
#  of this software and associated documentation files (the "Software"), to deal
#  in the Software without restriction, including without limitation the rights
#  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#  copies of the Software, and to permit persons to whom the Software is
#  furnished to do so, subject to the following conditions:
#
#  The above copyright notice and this permission notice shall be included in
#  all copies or substantial portions of the Software.
#
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
#  THE SOFTWARE.
#
#=============================================================================

add_hip_test(implicitCasts.cpp)

# Device-side malloc requires the device heap program-scope global, which is
# omitted when CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS is OFF. Only register
# this compile test when the feature is enabled.
# Add this as a hipcc otherwise the `make all` will fail which is not convenient indicator for test failure
# Device malloc is unavailable on the native Vulkan path.
if(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS AND NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_test(NAME "deviceMallocCompile"
    COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc
    ${CMAKE_CURRENT_SOURCE_DIR}/deviceMallocCompile.cpp)
endif()

add_hip_test(sincospifSpotTest.cc)
add_hip_test(shfl_sync.cpp)

set_tests_properties(shfl_sync PROPERTIES
  FAIL_REGULAR_EXPRESSION "FAIL")
set_tests_properties(shfl_sync PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS")

add_hip_test(shfl_width.cpp)

set_tests_properties(shfl_width PROPERTIES
  FAIL_REGULAR_EXPRESSION "FAIL")
set_tests_properties(shfl_width PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS")

# Verify OCML (irif.h) does not emit i128 - buggy irif uses wrong types for OpenCL
# Run after build (ocml built as part of devicelib; Vulkan builds use libclc)
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
add_test(NAME irif_no_i128
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/../irif_no_i128.bash
    ${CMAKE_BINARY_DIR}
    ${CLANG_ROOT_PATH_BIN}/llvm-dis)
set_tests_properties(irif_no_i128 PROPERTIES
  FAIL_REGULAR_EXPRESSION "FAIL"
  PASS_REGULAR_EXPRESSION "PASS")
endif()

add_hip_test(TestAtomicMinMaxFloat.cpp)
set_tests_properties(TestAtomicMinMaxFloat PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS")

add_hip_test(TestStdModfFloat.cpp)
set_tests_properties(TestStdModfFloat PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestAtomicIncDecMod.cpp)
set_tests_properties(TestAtomicIncDecMod PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestAtomicIncDecScope.cpp)
set_tests_properties(TestAtomicIncDecScope PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1827Bf16HneNaN.cpp)
set_tests_properties(TestFix1827Bf16HneNaN PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestAtomicFPMinMaxBuiltins.cpp)
set_tests_properties(TestAtomicFPMinMaxBuiltins PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1813HalfCmpNaN.cpp)
set_tests_properties(TestFix1813HalfCmpNaN PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestStdLlroundFloat.cpp)
set_tests_properties(TestStdLlroundFloat PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestStdLdexp.cpp)
set_tests_properties(TestStdLdexp PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1781RhaddSad.cpp)
set_tests_properties(TestFix1781RhaddSad PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1752OcmlClass.cpp)
set_tests_properties(TestFix1752OcmlClass PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix2016ScalblnfNarrow.cpp)
set_tests_properties(TestFix2016ScalblnfNarrow PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

# The long double / floating-point abs ambiguity of CHIP-SPV/chipStar#1583 only
# shows up with a C++ standard library whose host math overloads are not
# constexpr - libc++, i.e. every macOS build. libstdc++ marks them constexpr,
# which makes them implicitly __host__ __device__ and hides the gap. Register
# the compile check only where libc++ is actually usable.
set(LIBCXX_PROBE_SRC ${CMAKE_CURRENT_BINARY_DIR}/libcxx_probe.cpp)
file(WRITE ${LIBCXX_PROBE_SRC}
  "#include <cmath>\nint main() { return static_cast<int>(std::sqrt(4.0)); }\n")
execute_process(
  COMMAND ${CLANG_ROOT_PATH_BIN}/clang++ -stdlib=libc++ -fsyntax-only ${LIBCXX_PROBE_SRC}
  RESULT_VARIABLE LIBCXX_PROBE_RESULT
  OUTPUT_QUIET ERROR_QUIET)
if(LIBCXX_PROBE_RESULT EQUAL 0)
  add_test(NAME "TestFix1583LongDoubleMath"
    COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -stdlib=libc++ -c
      -o ${CMAKE_CURRENT_BINARY_DIR}/TestFix1583LongDoubleMath.o
      ${CMAKE_CURRENT_SOURCE_DIR}/TestFix1583LongDoubleMath.cpp)
endif()

# The integer-argument ambiguity of CHIP-SPV/chipStar#1586 is not libc++
# specific: an unqualified call is ambiguous with any standard library,
# because both candidates come from devicelib itself.
add_test(NAME "TestFix1586IntArgMath"
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -c
    -o ${CMAKE_CURRENT_BINARY_DIR}/TestFix1586IntArgMath.o
    ${CMAKE_CURRENT_SOURCE_DIR}/TestFix1586IntArgMath.cpp)

add_test(NAME "TestFix2695FloatMathNoHeader"
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -c
    -o ${CMAKE_CURRENT_BINARY_DIR}/TestFix2695FloatMathNoHeader.o
    ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2695FloatMathNoHeader.cpp)

add_hip_test(TestFix1750FunnelShift.cpp)
set_tests_properties(TestFix1750FunnelShift PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1782NormRnorm.cpp)
set_tests_properties(TestFix1782NormRnorm PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1889SinfAccuracy.cpp)
set_tests_properties(TestFix1889SinfAccuracy PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix1736Float2HalfRd.cpp)
set_tests_properties(TestFix1736Float2HalfRd PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix2018BesselI1Neg.cpp)
set_tests_properties(TestFix2018BesselI1Neg PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_hip_test(TestFix2015DsqrtDouble.cpp)
set_tests_properties(TestFix2015DsqrtDouble PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED")

add_test(NAME "TestFix3124PowfSingle"
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc --offload-device-only -S -emit-llvm -O1 -o -
    ${CMAKE_CURRENT_SOURCE_DIR}/TestFix3124PowfSingle.cpp)
set_tests_properties(TestFix3124PowfSingle PROPERTIES
  FAIL_REGULAR_EXPRESSION "fpext")
