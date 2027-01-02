#=============================================================================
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

# add_hipcc_test(<main-source>
#  [TEST_NAME <name>]
#  [HIPCC_OPTIONS <option>...])
function(add_hipcc_test MAIN_SOURCE)
  set(oneValueArgs TEST_NAME)
  set(multiValueArgs HIPCC_OPTIONS)
  cmake_parse_arguments(TESTOPT
    "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(TESTOPT_TEST_NAME)
    set(TEST_NAME ${TESTOPT_TEST_NAME})
  else()
    get_filename_component(MAIN_NAME ${MAIN_SOURCE} NAME_WLE)
    set(TEST_NAME "hipcc-${MAIN_NAME}")
  endif()

  add_test(NAME "${TEST_NAME}"
    COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc
    ${TESTOPT_HIPCC_OPTIONS}
    ${CMAKE_CURRENT_SOURCE_DIR}/${MAIN_SOURCE} -o /dev/null)
    
endfunction()

function(add_hipcc_test_run MAIN_SOURCE)
  set(oneValueArgs TEST_NAME)
  set(multiValueArgs HIPCC_OPTIONS)
  cmake_parse_arguments(TESTOPT
    "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(TESTOPT_TEST_NAME)
    set(TEST_NAME ${TESTOPT_TEST_NAME})
  else()
    get_filename_component(MAIN_NAME ${MAIN_SOURCE} NAME_WLE)
    set(TEST_NAME "hipcc-${MAIN_NAME}")
  endif()

  # Build and run as a single test
  set(EXEC_PATH ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME})
  add_test(NAME "${TEST_NAME}-build"
    COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc
    ${TESTOPT_HIPCC_OPTIONS}
    ${CMAKE_CURRENT_SOURCE_DIR}/${MAIN_SOURCE} -o ${EXEC_PATH})

  add_test(NAME "${TEST_NAME}-run"
    COMMAND ${EXEC_PATH})
  
  # Only run if build succeeds, and check for PASSED output
  set_tests_properties("${TEST_NAME}-run" PROPERTIES
    PASS_REGULAR_EXPRESSION "PASSED"
    DEPENDS "${TEST_NAME}-build")
    
endfunction()

# add_shell_test(<script-file>)
# These inspect the OpenCL-path *-lower.bc, which the native Vulkan build
# does not produce, or OpenCL-path texture diagnostics (Vulkan has no textures).
# CanarySitofpI1Backend probes upstream LLVM, which the Vulkan fork is not.
set(NATIVE_VULKAN_NA_SCRIPTS TestFix1677PrintfCallConv.bash
  TestFix1662DynMemUserCallsUser.bash TestFix1670DynMemCallArgs.bash
  TestFix1673DynMemCallConv.bash TestFix1680DuplicatePhiPreds.bash
  TestSpirvDuplicatePhiHip.bash TestFix1634ZeroLengthCopy.bash
  TestDeadVTableVirtualBase.bash TestFix582VarInitWorkItems.bash
  TestPrefetchLowering.bash TestFix1911SyncwarpLocalFence.bash
  TestTextureUnsupportedMixedDim.bash CanarySitofpI1Backend.bash
  TestFix2605TextureBuiltin.bash TestFix2621NoinlineTexture.bash
  TestFix2567ByvalTextureLowering.bash)

function(add_shell_test SCRIPT)
  if(CHIP_USE_NATIVE_VULKAN_SPIRV AND SCRIPT IN_LIST NATIVE_VULKAN_NA_SCRIPTS)
    return()
  endif()
  get_filename_component(TEST_NAME ${SCRIPT} NAME_WLE)
  configure_file(${SCRIPT} ${SCRIPT} @ONLY)
  add_test(NAME ${TEST_NAME}
    COMMAND /bin/bash ${CMAKE_CURRENT_BINARY_DIR}/${SCRIPT})
endfunction()

add_hipcc_test(TestNoinlineAttrs.hip HIPCC_OPTIONS -c)
add_hipcc_test(TestAPIObjects.hip HIPCC_OPTIONS -c)

# Calls HipPrintf builds must use their callee's convention (#1677).
add_shell_test(TestFix1677PrintfCallConv.bash)

# Test the hip_runtime.h header compiles in C++ mode. If the test
# passes - the header probably is compilable by other regular C++
# compilers too (e.g. g++).
add_hipcc_test(TestHipRuntimeHeaderInclude.cpp
  TEST_NAME hip-runtime-header-cpp-mode
  HIPCC_OPTIONS -x c++ -fsyntax-only)

# The __HIPCC_RTC__ branch of the vector types header must compile (#1899).
add_test(NAME TestFix1899VectorTypesRtc
  COMMAND ${CMAKE_CXX_COMPILER} -x c++ -std=c++17 -fsyntax-only
    -D__HIPCC_RTC__ -D__device__= -D__host__= -I${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/TestFix1899VectorTypesRtc.cpp)

# The HIP headers must compile as C++11 (#1909).
add_hipcc_test(TestFix1909VectorTypesCxx11.cpp
  TEST_NAME TestFix1909VectorTypesCxx11
  HIPCC_OPTIONS -x c++ -std=c++11 -fsyntax-only)

# A shared memory clone must not keep memory(argmem: none) (#1679).
add_shell_test(TestFix1679DynMemCloneMemoryAttr.bash)

add_hipcc_test(TestFixDivideNameLeak.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestFix2876OclNameLeak.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestAtomicAddNoRet.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestFix2796Trap.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestFloat128Macros.hip TEST_NAME TestFloat128gnupp14
  HIPCC_OPTIONS -std=gnu++14 -fsyntax-only)

add_hipcc_test(TestDoubleShuffleOverloads.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestFix797ShflHalf.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestHipComplexInclude.hip HIPCC_OPTIONS)

add_shell_test(TestFix1650NonLoweredInitGlobalAddress.bash)
if(CHIP_LLVM_USE_INTERGRATED_SPIRV)
  # Fails the day the backend accepts the shape HipOffsetBeforeCastPass
  # rewrites. Read its header before acting.
  add_shell_test(CanaryGepOverCastInitializer.bash)
  # Fails the day the backend stops taking an initializer's byte offset as an
  # array index. Read its header before acting.
  add_shell_test(CanaryByteOffsetInitializer.bash)
  # Fails the day the backend stops emitting memmove as OpCopyMemorySized (#1958).
  add_shell_test(CanaryMemmoveCopyMemorySized.bash)
  add_shell_test(TestFix1958MemmoveOverlap.bash)
endif()
# A small Vulkan memmove must not compare pointers (#2394).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanSmallMemmove.bash)
  # native_* builtins must skip the precise fdiv/sqrt expansion (#2779).
  add_shell_test(TestVulkanNativeMathFast.bash)
  # A specialised __clc_fma with fewer arguments must not crash the lowering (#2789).
  add_shell_test(TestVulkanClcFmaArity.bash)
  add_shell_test(TestVulkanSelectLaneStep.bash)
  add_shell_test(TestVulkanSharedConstRoundTrip.bash)
  # Shared memory typed as a struct wrapping an array must be retyped (#2791).
  add_shell_test(TestVulkanRetypeStruct.bash)
  add_shell_test(TestVulkanRetypeStructMembers.bash)
  # -fno-math-errno keeps double math valid for Vulkan (#2860).
  add_shell_test(TestVulkanNoMathErrno.bash)
endif()
# A packed struct in shared memory (#2863).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanPackedSharedStruct.bash)
endif()
# Empty inline assembly (#2873).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanEmptyAsm.bash)
endif()

# An indexed choice between two shared arrays.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanSharedSelect.bash)
endif()

add_hipcc_test(TestHipccAcceptCcFiles.cc HIPCC_OPTIONS)
add_hipcc_test(TestHipccAcceptCppFiles.cpp HIPCC_OPTIONS)

# HIP device kernel + host (CPU) OpenMP in one TU must compile and link with
# -fopenmp.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  add_hipcc_test(TestHipccFopenmp.cc HIPCC_OPTIONS -fopenmp)
endif()

# -fopenmp-simd must stay host-only; on the device clang asserts (#1566).
add_hipcc_test(TestHipccAcceptCcFiles.cc TEST_NAME TestFix1566FopenmpSimd
  HIPCC_OPTIONS -fopenmp-simd)

add_hipcc_test(Test513Regression.hip HIPCC_OPTIONS)

# -ffast-math / --use_fast_math must relax float '/' too (#3145). Check the
# command line hipcc builds.
foreach(FM -ffast-math --use_fast_math)
  set(T "TestFix3145HipccFastMathDiv${FM}")
  add_hipcc_test(TestAtomicAddNoRet.hip TEST_NAME ${T}
    HIPCC_OPTIONS ${FM} -fsyntax-only)
  set_tests_properties(${T} PROPERTIES ENVIRONMENT HIPCC_VERBOSE=1
    PASS_REGULAR_EXPRESSION "hipcc-cmd: .*-fno-hip-fp32-correctly-rounded-divide-sqrt"
    FAIL_REGULAR_EXPRESSION "error:;compilation: '-fno-hip-fp32")
endforeach()
add_hipcc_test(TestAtomicAddNoRet.hip TEST_NAME TestFix3145HipccNoFastMath
  HIPCC_OPTIONS -fsyntax-only)
set_tests_properties(TestFix3145HipccNoFastMath PROPERTIES
  ENVIRONMENT HIPCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "hipcc-cmd: "
  FAIL_REGULAR_EXPRESSION "error:;fno-hip-fp32-correctly-rounded-divide-sqrt")
# Not every command compiles for the device; the option must not warn there.
add_hipcc_test(TestAtomicAddNoRet.hip TEST_NAME TestFix3145HipccFastMathDeps
  HIPCC_OPTIONS -ffast-math -MM)
set_tests_properties(TestFix3145HipccFastMathDeps PROPERTIES
  ENVIRONMENT HIPCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "hipcc-cmd: .*-fno-hip-fp32-correctly-rounded-divide-sqrt"
  FAIL_REGULAR_EXPRESSION "error:;compilation: '-fno-hip-fp32")

# The spilled kernel must call the original one the way it is declared.
add_shell_test(TestFix1678SpillerCallConv.bash)
# A large copy out of a constant table folds to constant stores (spm-hip).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanConstTableCopy.bash)
endif()
# An integer the client passed is used as a buffer address (#2850).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanIntToPtr.bash)
endif()
# A local array of buffer pointers read at a run-time index.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanPointerArrayIndex.bash)
endif()

# Kernels whose lanes exchange data are pinned to the warp size (#1409).
add_shell_test(TestFix1409WarpsPin.bash)
# One elected lane per subgroup tries a shared float atomic's lock.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanFloatAtomicLockElect.bash)
endif()
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanRetypeWideLane.bash)
endif()

add_test(NAME "TestHipccNeedsDashO"
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc
  ${CMAKE_CURRENT_SOURCE_DIR}/TestHipccNeedDashO.cc)

# A shared memory user that calls another user must be lowered once (#1662).
add_shell_test(TestFix1662DynMemUserCallsUser.bash)

add_hipcc_test(TestHipVersion.cc HIPCC_OPTIONS)

add_test(NAME "TestHipccHalfConversions"
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -D__HIP_NO_HALF_CONVERSIONS__=1
  ${CMAKE_CURRENT_SOURCE_DIR}/TestHipccHalfConversions.cc)

add_test(NAME "TestHipccHalfOperators"
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -D__HIP_NO_HALF_OPERATORS__=1
  ${CMAKE_CURRENT_SOURCE_DIR}/TestHipccHalfConversions.cc)

add_hipcc_test(TestFix1248HalfHostOps.hip HIPCC_OPTIONS -fsyntax-only)

# A call to a shared memory user must pass the caller's argument (#1670).
add_shell_test(TestFix1670DynMemCallArgs.bash)
# Loops get one exit before StructurizeCFG (mr-hip).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanLoopExits.bash)
endif()
# A shared pointer that may be null (#1740).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanSharedNullPointer.bash)
endif()
# A by-value argument's pointer array indexed at run time (#2781).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanByvalPtrTable.bash)
endif()

# A local array initialized with shared memory addresses must compile (#1692).
add_hipcc_test(TestFix1692DynSharedLocalInit.hip HIPCC_OPTIONS -O2 -c)
# TIMEOUT is a hang guard only; the test takes about a second.
set_tests_properties(hipcc-TestFix1692DynSharedLocalInit PROPERTIES TIMEOUT 120)
# Fails the day clang stops hoisting such an initializer, which is the signal to
# delete HipSharedAddrLocalInitPass. Read its header before acting.
add_shell_test(CanarySharedAddrInitHoisted.bash)
# A static table of dynamic shared addresses cannot be lowered; hipcc must say so.
add_hipcc_test(TestFix1692DynSharedStaticTable.hip HIPCC_OPTIONS -c)
set_tests_properties(hipcc-TestFix1692DynSharedStaticTable PROPERTIES TIMEOUT 120
  PASS_REGULAR_EXPRESSION "initialized with the address of dynamic shared memory")

add_hipcc_test(TestHalfDeviceMathFuncs.hip HIPCC_OPTIONS -fsyntax-only)

add_hipcc_test(TestFix1582StdTraitSpecialization.hip HIPCC_OPTIONS -fsyntax-only)

add_hipcc_test(TestRocmVersionHeader.hip HIPCC_OPTIONS -fsyntax-only)

# A call rewritten for shared memory must keep how it calls the callee (#1673).
add_shell_test(TestFix1673DynMemCallConv.bash)
# A load or store behind a phi of pointers moves into the branches (#2496).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanPhiAccess.bash)
  # Nor may the moved access run on a path that never reached it (#2848).
  add_shell_test(TestVulkanPhiAccessSwitch.bash)
  # And one that cannot move branches on an index at each access (#2880).
  add_shell_test(TestVulkanPointerPhiIndex.bash)
endif()

add_hipcc_test(TestZeroLenArrayTypes.hip TEST_NAME TestZeroLenArrayTypes-O0
  HIPCC_OPTIONS -O0 -c)
add_hipcc_test(TestZeroLenArrayTypes.hip TEST_NAME TestZeroLenArrayTypes-O1
  HIPCC_OPTIONS -O1 -c)
add_hipcc_test(TestPrintfLonePercent.hip HIPCC_OPTIONS -c)
add_hipcc_test(inputs/testIssue606.cpp HIPCC_OPTIONS -D__HIP_PLATFORM_SPIRV__ -x c++ -c)

# Lowering a module with many shared memory users must be reproducible (#1661).
add_shell_test(TestFix1661DynMemOrder.bash)
# A template instance named like an OpenCL builtin is not one (#2390).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanTemplateNotBuiltin.bash)
endif()
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanRetypeAtomicWord.bash)
endif()

add_shell_test(TestHipccCompileAndLink.bash)
add_shell_test(TestHipccCompileThenLink.bash)
add_shell_test(TestHipcc588.bash)
add_shell_test(TestHipcc621.bash)
add_shell_test(TestHipccAcceptCFiles.bash)
add_shell_test(TestRDCWithSingleHipccCmd.bash)
add_shell_test(TestRDCWithMultipleHipccCmds.bash)
add_shell_test(TestWholeProgramCompilation.bash)
add_shell_test(TestHipccDashX.bash)
add_shell_test(TestHipccFp16Include.bash)
add_shell_test(TestHipcc692Regression.bash)
add_shell_test(TestHipccFileOrderPreservation.bash)
add_shell_test(TestHipcc945MacroSpace.bash)
add_shell_test(TestHipccArgOrder.bash)
add_shell_test(TestFix1631HipccClangFallback.bash)
# Separate compilation and -fgpu-rdc use clang-offload-bundler which calls
# llvm-objcopy with options not supported on MachO (macOS).
if(NOT APPLE)
  add_shell_test(TestSeparateCompilation.bash)
  add_shell_test(TestRDCNoDataLayoutWarning.bash)
  # Two translation units both including hip_bf16.h, device-linked with -fgpu-rdc.
  add_shell_test(TestBFloat16RDC.bash)
endif()
add_subdirectory(rdcLink)
add_test(NAME "TestHipccMultiSource" COMMAND 
  ${CMAKE_BINARY_DIR}/bin/hipcc ${CMAKE_CURRENT_SOURCE_DIR}/TestHipccCompileThenLinkMain.cpp ${CMAKE_CURRENT_SOURCE_DIR}/TestHipccCompileThenLinkKernel.cpp -o TestHipccMultiSource)
add_shell_test(TestPrintfStaticString.bash)

add_shell_test(TestFix1680DuplicatePhiPreds.bash)
# Regression test for HipCoalesceDuplicatePhiPredsPass (#1680). Translates to
# SPIR-V and runs spirv-val; skips when LLVM_SPIRV is NOT_NEEDED.
add_shell_test(TestSpirvDuplicatePhiHip.bash)
add_shell_test(TestFix1577PointerVectors.bash)
# Texture lowering must not need a linked _impl function (#2605).
add_shell_test(TestFix2605TextureBuiltin.bash)
# Byval texture handles lower, other ways to reach a texture call are diagnosed (#2567).
add_shell_test(TestFix2567ByvalTextureLowering.bash)
# Vulkan cannot select between private variables a load goes through.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanSelectLoad.bash)
endif()
# Nor through a phi of two shared arrays indexed by another phi (#1740).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanPhiArraysPhiIndex.bash)
endif()
# A constant zero length copy must not reach SPIR-V emission.
add_shell_test(TestFix1634ZeroLengthCopy.bash)
add_shell_test(TestFix2110GlobalVarUsedList.bash)
add_shell_test(TestFix2108AbortUsedList.bash)
if(NOT CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS)
  add_shell_test(TestFix2115KernelInUsedList.bash)
endif()
# With the option OFF this test's holder becomes a kernel argument and is removed.
if(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS)
  add_shell_test(TestFix2217LocalHolderVisibility.bash)
endif()
add_shell_test(TestFix1640AggregateInitGlobalAddress.bash)
# A float division allowed 2.5 ulp keeps its plain fdiv (#2778).
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanRelaxedDivide.bash)
  add_shell_test(TestVulkanSharedNullAtomic.bash)
  add_shell_test(TestVulkanSharedIntToPtr.bash)
  add_shell_test(TestVulkanSharedPtrToInt.bash)
  add_shell_test(TestVulkanDeadPointerStore.bash)
  add_shell_test(TestVulkanPrivateSelectLoad.bash)
  add_shell_test(TestVulkanPrivatePhiGepLoad.bash)
  add_shell_test(CanaryVulkanPhiGepLoadPtrcast.bash)
  add_shell_test(TestVulkanRetypeVectorSize.bash)
  add_shell_test(TestVulkanSplitPointerVectors.bash)
  add_shell_test(TestVulkanStructPhi.bash)
  add_shell_test(TestVulkanMemsetWords.bash)
  add_shell_test(TestVulkanUserFma.bash)
  add_shell_test(TestVulkanMixedLoadedPointer.bash)
  add_shell_test(TestVulkanRetypeDeadStore.bash)
  add_shell_test(TestVulkanUnrollPrivate.bash)
  add_shell_test(TestVulkanFuseMulAdd.bash)
endif()
if(CHIP_LLVM_USE_INTERGRATED_SPIRV)
  add_shell_test(TestFix1654FPContract.bash)
  # Fails the day the backend stops forcing ContractionOff. Read its header.
  add_shell_test(CanaryFPContractionOff.bash)
endif()
# HipVerify must validate with the backend's producer, not llvm-spirv (#2100).
if(CHIP_HIPVERIFY_BACKEND_EXT)
  add_shell_test(TestFix2100VerifyProducer.bash)
endif()
if(LLVM_VERSION_MAJOR GREATER_EQUAL 23 AND NOT CHIP_LLVM_USE_INTERGRATED_SPIRV
   AND NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestFix2238VerifyVersionedTriple.bash)
endif()
# Fail the day the SPIR-V backend fixes the bug behind a native Vulkan
# workaround (#1738, #1742). Read their headers before acting.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestVulkanTwoReturns.bash)
  add_shell_test(TestVulkanExitGuard.bash)
  add_shell_test(CanaryVulkanStructurizerExitGuard.bash)
  add_shell_test(CanaryVulkanStructurizerSelectionMerge.bash)
  add_shell_test(TestVulkanEndlessLoop.bash)
  add_shell_test(CanaryVulkanEndlessLoop.bash)
  add_shell_test(CanaryVulkanBitcastFewerElements.bash)
  add_shell_test(CanaryVulkanConstantSplat.bash)
  add_shell_test(TestVulkanConstantSplat.bash)
  add_shell_test(TestVulkanByteStrideGEP.bash)
  add_shell_test(TestVulkanByteStrideNested.bash)
  add_shell_test(TestVulkanByvalPtrForward.bash)
  add_shell_test(TestVulkanSplitAfterDeadEscape.bash)
  add_shell_test(TestVulkanNullAccess.bash)
  add_shell_test(TestVulkanSignedRem.bash)
  add_shell_test(TestVulkanEmptyLoop.bash)
  add_shell_test(CanaryVulkanEmptyLoop.bash)
  add_shell_test(TestVulkanPointerFieldBytes.bash)
endif()
# Fails the day upstream stops rejecting <N x ptr>, which is the signal to
# delete the hip-lower-pointer-vectors pass. Read its header before acting.
add_shell_test(CanaryPointerVectorsRejected.bash)
# Fails the day llvm-spirv stops rejecting one of the hint intrinsics, which is
# the signal to delete that case. Read its header before acting. Needs the
# translator, so it is not registered when LLVM_SPIRV is NOT_NEEDED.
if(NOT LLVM_SPIRV STREQUAL "NOT_NEEDED")
  add_shell_test(CanaryHintIntrinsicsRejected.bash)
  # Fails once llvm-spirv carries KhronosGroup/SPIRV-LLVM-Translator#3866; read its header.
  add_shell_test(CanaryDuplicatePhiPredecessors.bash)
  # Fails once llvm-spirv carries KhronosGroup/SPIRV-LLVM-Translator#3918; read its header.
  add_shell_test(CanarySitofpI1Translator.bash)
endif()
if(CHIP_LLVM_USE_INTERGRATED_SPIRV)
  # Fails once the backend carries llvm/llvm-project#209232; read its header.
  add_shell_test(CanarySitofpI1Backend.bash)
endif()
# Fails once IGC stops gathering a constant-offset shuffle; read its header.
add_shell_test(CanaryIgcShuffleRotateGather.bash)
set_tests_properties(CanaryIgcShuffleRotateGather PROPERTIES
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

add_shell_test(TestTextureUnsupportedMixedDim.bash)
add_shell_test(TestFix2621NoinlineTexture.bash)

add_hipcc_test(TestLdg.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestSwitchCase.hip HIPCC_OPTIONS -O1 -c)
# Device side C++ virtual dispatch (CHIP-SPV/chipStar#1373). Compile only: -c
# already runs the device link that translates to SPIR-V, which is where the
# unfixed compiler failed. The dispatch is executed by
# tests/runtime/TestDeviceVirtualDispatch.hip on devices that can run it.
# Vulkan compute has no function pointers.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_hipcc_test(TestDeviceVirtualFunctions.hip HIPCC_OPTIONS -c)
endif()
# Dead vtables of an explicit instantiation must not survive into the device
# module (#1382). Inspects the lowered device bitcode.
add_shell_test(TestDeadVTableVirtualBase.bash)
# Program-scope variable init kernels must use their work items (#582).
add_shell_test(TestFix582VarInitWorkItems.bash)
add_hipcc_test(TestFix1647ShadowKernelNames.hip HIPCC_OPTIONS -c)
add_hipcc_test(TestHostSideHIPVectors.hip HIPCC_OPTIONS -fsyntax-only)
add_hipcc_test(TestAlignAttr.hip HIPCC_OPTIONS -fsyntax-only)
# Check CHIP_FAST_MATH is set for -ffast-math and preprocessor guards
# using it are not hiding errors.
add_hipcc_test(TestFastMath.hip HIPCC_OPTIONS -fsyntax-only -ffast-math)
add_hipcc_test(TestDim3Cast.hip HIPCC_OPTIONS -fsyntax-only)
# TestPlacement uses device-side new[]/delete[], which require device malloc
# (the device heap program-scope global). Skip when that feature is disabled.
if(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS AND NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_hipcc_test(TestPlacement.hip)
endif()

# Test for math header conflicts between system cmath and HIP device math
add_hipcc_test(TestMathHeaderConsolidated.hip HIPCC_OPTIONS -fsyntax-only)

# Builtins whose intrinsics reach the device link and fail there. -O0 only:
# LLVM's LowerConstantIntrinsics folds llvm.objectsize away from -O1 up.
foreach(HINT_TEST
    TestBuiltinPrefetch
    TestBuiltinReadCycleCounter
    TestBuiltinReadSteadyCounter
    TestBuiltinFltRounds
    TestBuiltinAllowRuntimeCheck
    TestBuiltinReturnAddress
    TestBuiltinFrameAddress
    TestBuiltinMemcpyInline
    TestBuiltinObjectSize)
  add_hipcc_test(${HINT_TEST}.hip HIPCC_OPTIONS -O0 -c)
endforeach()
# A prefetch on a global pointer reaches SPIR-V as a real OpenCL prefetch.
add_shell_test(TestPrefetchLowering.bash)
# __ballot_sync must call a __chip_ballot_sync of matching type (#1723).
add_shell_test(TestFix1723BallotSyncType.bash)
# __syncwarp must fence __shared__ memory (#1911).
add_shell_test(TestFix1911SyncwarpLocalFence.bash)

# __ballot must keep lanes 32..63 with a 64 wide warp (#1746).
add_shell_test(TestFix1746BallotWarp64.bash)
# Small constant memsets must survive HipLowerMemset (#2128); Mali builds
# expand them.
if(NOT CHIP_MALI_GPU_WORKAROUNDS)
  add_shell_test(TestFix2128ConstMemset.bash)
endif()
# A Vulkan zero memset of a whole variable must be a typed store (#2391).
add_shell_test(TestFix2391VulkanZeroMemset.bash)

# Add the promoteInt tests
add_subdirectory(promoteInt)

# Add the IR verification tests
add_subdirectory(irVerification)

# Add the 8 and 16 bit atomic lowering pass tests
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_subdirectory(subwordAtomics)
endif()

# Add the untranslatable math intrinsic (llround / llrint / ldexp) pass tests
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_subdirectory(mathIntrinsics)
endif()
# Add the volatile global access lowering pass tests
add_subdirectory(volatileAccesses)
