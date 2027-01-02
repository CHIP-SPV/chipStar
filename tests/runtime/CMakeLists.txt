#======================================================================#  CMake build system files
#
#  Copyright (c) 2023 chipStar developers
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
#======================================================================
set(CHIP_SKIP_TEST 77)

# add_hip_runtime_test(<source> [MODES <mode>...])
#
# With MODES, one ctest is registered per mode and the mode is passed as the
# executable's only argument. Each mode is then its own process with its own
# result, so a mode that skips or dies cannot take the others down with it.
function(add_hip_runtime_test MAIN_SOURCE)
  cmake_parse_arguments(ARG "" "" "MODES" ${ARGN})
  get_filename_component(EXEC_NAME ${MAIN_SOURCE} NAME_WLE)
  set_source_files_properties(${MAIN_SOURCE} PROPERTIES LANGUAGE CXX)
  add_executable("${EXEC_NAME}" ${MAIN_SOURCE})
  set_target_properties("${EXEC_NAME}" PROPERTIES CXX_STANDARD_REQUIRED ON)
  target_link_libraries("${EXEC_NAME}" CHIP deviceInternal)

  # Inherit all include directories of the CHIP including the private
  # ones for internal testing purposes only.
  target_include_directories("${EXEC_NAME}"
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)

  target_compile_definitions("${EXEC_NAME}"
    PRIVATE CHIP_SKIP_TEST=${CHIP_SKIP_TEST})

  if(ARG_MODES)
    set(TEST_NAMES)
    foreach(MODE IN LISTS ARG_MODES)
      add_test(NAME ${EXEC_NAME}_${MODE} COMMAND ${HIP_PROFILE_TESTS_COMMAND} ${SKIP_DOUBLE_TESTS} ${CMAKE_CURRENT_BINARY_DIR}/${EXEC_NAME} ${MODE})
      list(APPEND TEST_NAMES ${EXEC_NAME}_${MODE})
    endforeach()
  else()
    add_test(NAME ${EXEC_NAME} COMMAND ${HIP_PROFILE_TESTS_COMMAND} ${SKIP_DOUBLE_TESTS} ${CMAKE_CURRENT_BINARY_DIR}/${EXEC_NAME})
    set(TEST_NAMES ${EXEC_NAME})
  endif()

  set_tests_properties(${TEST_NAMES} PROPERTIES
    SKIP_RETURN_CODE ${CHIP_SKIP_TEST})
  set_tests_properties(${TEST_NAMES} PROPERTIES
    PASS_REGULAR_EXPRESSION "PASS")
  set_tests_properties(${TEST_NAMES} PROPERTIES
    FAIL_REGULAR_EXPRESSION "FAIL")
  set_tests_properties(${TEST_NAMES} PROPERTIES
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

endfunction()

# add_shell_test(<script-file>)
# The pass emits one of two shapes and the build picks it, so the shell gates
# have to assert the one this build produces.
if(CHIP_VOLATILE_LOWERING_ATOMIC)
  set(VOLATILE_LOWERING "atomic")
else()
  set(VOLATILE_LOWERING "cachectl")
endif()

function(add_shell_test SCRIPT)
  get_filename_component(TEST_NAME ${SCRIPT} NAME_WLE)
  configure_file(${SCRIPT} ${SCRIPT} @ONLY)
  add_test(NAME ${TEST_NAME}
    COMMAND /bin/bash ${CMAKE_CURRENT_BINARY_DIR}/${SCRIPT})
  # Without this a script that prints the skip marker is reported as a pass,
  # so an unsupported configuration is indistinguishable from a tested one.
  set_tests_properties(${TEST_NAME} PROPERTIES
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")
endfunction()

# Tests are registered by globbing Test*.hip and Test*.cpp, so adding one is a
# matter of dropping the file into this directory. CONFIGURE_DEPENDS re-runs the
# glob during the build when the set of matching files changes.
#
# Anything that needs more than a plain add_hip_runtime_test() call is listed
# here and registered by hand below instead.
set(RUNTIME_TESTS_MANUAL
  TestBufferDevAddr.hip           # guarded on OpenCL_LIBRARY
  TestDeviceAbortStderr.hip       # SIGABRT death + stderr checked by a driver script
  TestEnvVars.hip                 # driven by ../run_testenvvars.sh, not by ctest
  TestFix1393ExitDuringModuleBuild.hip # run under an interposer by a driver script
  TestFix1962PooledResidencyEviction.hip # guarded on LevelZero_LIBRARY
  TestFix2282ReinitPerThreadQueue.hip # guarded on LevelZero_LIBRARY
  TestL0FinishSharedWithExternalCmdList.hip # guarded on LevelZero_LIBRARY
  TestFix2285NativeContextRetain.hip # guarded on OpenCL_LIBRARY
  TestFix315PlatformOutOfRange.hip # run under env -u CHIP_DEVICE_TYPE, registered below
  TestFix1604ClFlushErrorMap.hip  # run under an interposer by a driver script
  TestFix2008ClSetEventCallbackErrorMap.hip # links an interposer
  TestFix2362CoarseMapHostPointer.hip # links an interposer
  TestFix1543SwitchModeEventLeak.hip # run under an interposer by a driver script
  TestFixFunctionLocalStaticDeviceVar.hip # multi-TU, second TU under inputs/
  TestFix1601ExtractorMultiTUDoubles.hip # multi-TU, compiled by its .bash, not a test
  TestFixLlvmUsedAddrspace.hip    # not registered as a test
  TestFix1592ExtractorExitStatus.hip # compiled by TestFix1592ExtractorExitStatus.bash, not a test
  TestFix1600ExtractorArgvBoundaries.hip # compiled by TestFix1600ExtractorArgvBoundaries.bash, not a test
  TestFix1693StringTableOffset.hip # needs program-scope globals, registered below
  TestFix1703ByteOffsetTable.hip # needs program-scope globals, registered below
  TestFix2269BackendDtorDeleteOnce.cpp # host-only, built without -xhip so no real backend starts
  TestFix2027StaleModuleCache.hip # loads the libraries below, registered below
  TestFix2027StaleModuleCacheLib.hip # built into the libraries below

  TestFixVolatileLoadLowering.hip # compiled by TestFixVolatileLoadLoweringSPIRV.bash, not a test
  TestFixKokkosUnorderedMapInsert.hip # reference idiom only, see the comment below
  TestFix3039ExitNoKernels.cpp    # no embedded kernels, registered below
  TestModuleCacheInvalidation.hip # run several times through a driver script
  TestStreamWaitEventOrdering.cpp # not registered as a test
  TestTemplateKernelModules.hip   # multi-TU, linked from hand-built objects
)

file(GLOB RUNTIME_TEST_SOURCES CONFIGURE_DEPENDS
  RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/Test*.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/Test*.cpp)
list(REMOVE_ITEM RUNTIME_TEST_SOURCES ${RUNTIME_TESTS_MANUAL})
# Vulkan compute has no function pointers, no numeric __shared__ addresses
# and no pointers made from integers.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestIndirectCall.hip
    TestDeviceVirtualDispatch.hip TestFix1691SharedAddrLocalInit.hip
    TestSubwordAtomics.hip TestAlignAttrRuntime.hip
    TestNegativeHasNoIGBAs2.hip TestFixRuntimeWarpSize.hip)
endif()
# The interposers rely on ELF symbol interposition, so native Vulkan on ELF only.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV OR APPLE)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2263VulkanCallbackTeardownHang.hip)
endif()
# Native Vulkan only: its lowering of division.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFloatDivisionRounding.hip)
  # Exhausts the native Vulkan command buffer ring from a stream callback.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2313VulkanCallbackManySubmits.hip)
  # Native Vulkan only: elsewhere an undefined function fails the whole module.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFixVulkanRejectedKernel.hip)
  # Native Vulkan only: it exercises that queue's waits on submitted work.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2364VulkanCallbackWaits.hip
    TestFix2348VulkanCallbackBlockingCalls.hip)
  # Fills the native Vulkan command buffer ring while a stream callback gates it.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2349VulkanFullRingCallback.hip)
  # Native Vulkan only: that queue's cross-stream wait on an event.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2379VulkanWaitEventCallback.hip)
  # Native Vulkan only: that queue's destructor waits on the shared VkQueue.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES
    TestFix2286VulkanDestroyStreamInCallback.hip)
  # Native Vulkan only: that backend marks floating-point arithmetic exact.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanFloatNoRearrange.hip)
  # Native Vulkan only: elsewhere a function pointer needs an INTEL extension.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanFnPtrNullCheck.hip)
  # Native Vulkan only: its lowering of a null shared pointer.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanSharedNullPointer.hip)
  # Native Vulkan only: it counts private memory from the SPIR-V.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanLocalSize.hip)
  # Native Vulkan only: its retype of shared memory.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanPackedSharedStruct.hip)
  # Native Vulkan only: it prunes large modules; the Mali OpenCL driver
  # segfaults on this one.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanLargeModule.hip)
  # Native Vulkan only: virtual bases need its constant vtable lowering.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanVirtualBase.hip)
  # Native Vulkan only: its lowering of pointer parameters.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanVolatilePointerParam.hip
    TestVulkanPointerInMemory.hip TestVulkanManagedPointerInMemory.hip)
  # Native Vulkan only: its lowering of a choice between shared arrays.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanSharedSelect.hip)
  # Native Vulkan only: OpenCL leaves %s of a null pointer undefined.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanPrintfNullString.hip)
  # Native Vulkan only: its module cache.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanModuleCacheAllPipelines.hip)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix3161VulkanCacheRewrite.hip)
  # Native Vulkan only: its module reflection.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanHostRegisterInStruct.hip)
  # Native Vulkan only: its lowering of a by-value argument's pointer array.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanByvalPointerTable.hip)
  # Native Vulkan only: its copy of a by-value argument read by byte offsets.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanByvalByteOffset.hip)
  # Native Vulkan only: a local has no address there.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanLocalAddressCompare.hip)
  # Native Vulkan only: its forwarding of a pointer kept in a local.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanLocalSelfPointer.hip)
  # Native Vulkan only: its lowering of an integer used as a pointer.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanIntToPtr.hip)
  # Native Vulkan only: its widening of 8 bit atomics.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanSubwordAtomic.hip)
  # Native Vulkan only: its lowering of a local array of pointers.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanPointerArrayIndex.hip)
  # Native Vulkan only: its atomic helper lowering.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2412VulkanSharedScalarAtomic.hip
    TestVulkanLocalMemory.hip)
  # Native Vulkan only: that backend takes ldexp from libclc.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanLdexpHugeExponent.hip)
endif()
# Vulkan compute has no texture support.
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2567ByvalTextureFields.hip)
  # Vulkan lays kernel arguments out itself (3-component vector is 12 bytes).
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2712Vec3Arg.hip)
endif()
# Warp votes link the device library, and Mali's clLinkProgram fails (-59).
if(CHIP_MALI_GPU_WORKAROUNDS)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestWarpVotePartialWarp.hip)
endif()
# Need what rusticl/radeonsi, the target of program-scope globals OFF, lacks:
# a generic address space (a run-time __shared__-or-global pointer faults,
# chipStar#1807), fp64, and for TestPointerSelection program-scope globals.
if(NOT CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS AND NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestPointerSelection.hip
    TestSharedFloatAtomicAdd.hip)
  # Reading a device variable outside a kernel needs program-scope globals.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2952VulkanGlobalVarInHelper.hip)
endif()
# Native Vulkan only: it turns calls through function pointers into a switch.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix2947VulkanFunctionPointer.hip)
endif()
# Native Vulkan only: its lowering of shared float atomics.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES
    TestFix2563VulkanContendedSharedFloatAtomic.hip
    TestFix2467VulkanAggregatedFloatAtomicAdd.hip)
endif()
# Native Vulkan only: its lowering of pointers stored in shared memory.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanSharedPointerSlots.hip
    TestVulkanSharedGlobalPointer.hip)
endif()
# Native Vulkan only: its retyping of private struct arrays.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanPrivateStructArray.hip)
  # Its buffer for large private arrays.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanPrivateArraySlices.hip)
  # Its first, timed slice of a launch; minutes on a CPU device.
  list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestVulkanSlowKernelSlices.hip)
endif()
list(SORT RUNTIME_TEST_SOURCES)
# Registered per mode below, not by the glob.
list(REMOVE_ITEM RUNTIME_TEST_SOURCES TestFix1508VolatileGlobalStaleness.hip)

foreach(RUNTIME_TEST_SOURCE IN LISTS RUNTIME_TEST_SOURCES)
  add_hip_runtime_test(${RUNTIME_TEST_SOURCE})
endforeach()
# Built without deviceInternal: a fat binary would start a real backend before main.
add_executable(TestFix2269BackendDtorDeleteOnce TestFix2269BackendDtorDeleteOnce.cpp)
target_link_libraries(TestFix2269BackendDtorDeleteOnce CHIP)
target_include_directories(TestFix2269BackendDtorDeleteOnce
  PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)
add_test(NAME TestFix2269BackendDtorDeleteOnce COMMAND TestFix2269BackendDtorDeleteOnce)
set_tests_properties(TestFix2269BackendDtorDeleteOnce PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")
# Plain C++: with no fat binary only the exit of the process stops the backend.
add_executable(TestFix3039ExitNoKernels TestFix3039ExitNoKernels.cpp)
target_link_libraries(TestFix3039ExitNoKernels CHIP)
target_compile_definitions(TestFix3039ExitNoKernels PRIVATE __HIP_PLATFORM_SPIRV__)
target_include_directories(TestFix3039ExitNoKernels
  PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)
add_test(NAME TestFix3039ExitNoKernels COMMAND TestFix3039ExitNoKernels)
set_tests_properties(TestFix3039ExitNoKernels PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS")
# The kernel output is the check; a filtered-out test has no entry to set.
if(TEST TestVulkanPrintfNullString)
  set_tests_properties(TestVulkanPrintfNullString PROPERTIES
    PASS_REGULAR_EXPRESSION "s=\\(null\\) p=")
endif()
# The fold to sitofp i1 that #1891 miscompiles only happens with optimization.
target_compile_options(TestFix1891SitofpBool PRIVATE -O2)
# Exports its vkQueueSubmit interposer so libCHIP binds to it.
set_target_properties(TestFix2335VulkanRecordMarkerFail PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2335VulkanRecordMarkerFail ${CMAKE_DL_LIBS})
# Exports its vkBeginCommandBuffer/vkQueueWaitIdle interposers so libCHIP binds to them.
set_target_properties(TestFix2344VulkanPrintfReplay PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2344VulkanPrintfReplay ${CMAKE_DL_LIBS})
# Exports its vkBeginCommandBuffer/vkQueueWaitIdle interposers so libCHIP binds to them.
set_target_properties(TestFix2333VulkanDrainThrow PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2333VulkanDrainThrow ${CMAKE_DL_LIBS})
# Exports its vkQueueSubmit, vkEndCommandBuffer and query pool interposers so libCHIP binds to them.
set_target_properties(TestFix2334VulkanFailedRecordSlot PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2334VulkanFailedRecordSlot ${CMAKE_DL_LIBS})
# Exports its vkCreatePipelineCache interposers so libCHIP binds to them.
set_target_properties(TestFix2164VulkanFailedModuleLeak PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2164VulkanFailedModuleLeak ${CMAKE_DL_LIBS})
# Exports its clFinish interposer so libCHIP binds to it.
set_target_properties(TestFix2243OpenCLExitFinishError PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2243OpenCLExitFinishError ${CMAKE_DL_LIBS})
# The verdict must be the exit code: PASS would print before teardown.
set_tests_properties(TestFix2243OpenCLExitFinishError PROPERTIES PASS_REGULAR_EXPRESSION "")
# Exports its OpenCL event interposers so libCHIP binds to them.
set_target_properties(TestFix1384QueueSyncMarkerLeak PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix1384QueueSyncMarkerLeak ${CMAKE_DL_LIBS})
# Exports its vkQueueSubmit interposer so libCHIP binds to it.
set_target_properties(TestFix2273VulkanFailedSubmitTimeline PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2273VulkanFailedSubmitTimeline ${CMAKE_DL_LIBS})
set_target_properties(TestFix2257VulkanOrphanedStaging PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2257VulkanOrphanedStaging ${CMAKE_DL_LIBS})
if(CHIP_USE_NATIVE_VULKAN_SPIRV AND NOT APPLE)
  set_target_properties(TestFix2263VulkanCallbackTeardownHang PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(TestFix2263VulkanCallbackTeardownHang ${CMAKE_DL_LIBS})
endif()
# Exports its vkGetFenceStatus interposers so libCHIP binds to them.
set_target_properties(TestFix2214VulkanMonitorHardError PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2214VulkanMonitorHardError ${CMAKE_DL_LIBS})
# Exports its vkSignalSemaphore interposer so libCHIP binds to it.
set_target_properties(TestFix2224VulkanSignalFail PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2224VulkanSignalFail ${CMAKE_DL_LIBS})
# Exports its zeCommandQueueSynchronize interposers so libCHIP binds to them.
set_target_properties(TestFix2244Level0SyncErrorTable PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(TestFix2244Level0SyncErrorTable ${CMAKE_DL_LIBS})
# Makes IGC compile the test's unpinned kernel at SIMD16; ignored elsewhere.
# Lazy JIT lets the test skip before PoCL compiles its indirect call.
if(TEST TestFixRuntimeWarpSize)
  set_tests_properties(TestFixRuntimeWarpSize PROPERTIES
    ENVIRONMENT "IGC_ForceOCLSIMDWidth=16;CHIP_LAZY_JIT=1")
endif()
# Allocates over 8 GiB, so it must not run beside other tests.
set_tests_properties(TestFix2312Memset3DSlicePitchTruncation PROPERTIES
  ENVIRONMENT "CHIP_UNRESTRICTED_ALLOC_SIZE=1" RUN_SERIAL TRUE)

# The staleness probe needs several work-groups to make progress against each
# other and skips on a device that cannot run it, for instance where Mesa
# deletes the spin loop. The host-allocation guard needs one work-item and no
# inter-work-group visibility, and it is the check that catches an atomic
# lowering faulting on pinned or managed memory, so it must not be lost with
# the probe. The timeout mode checks a reader that never sees the flag skips,
# rather than failing as a stale read or passing.
add_hip_runtime_test(TestFix1508VolatileGlobalStaleness.hip MODES staleness guard timeout)
set_tests_properties(TestFix1508VolatileGlobalStaleness_timeout PROPERTIES
  PASS_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")
if(CHIP_VOLATILE_LOWERING_ATOMIC)
  target_compile_definitions(TestFix1508VolatileGlobalStaleness
    PRIVATE CHIP_VOLATILE_LOWERING_ATOMIC)
endif()

# hipGraphGetEdges overflowing the caller's arrays must abort at the free
# instead of depending on the heap layout to surface it.
set_tests_properties(TestFix1524GetEdgesCapacity PROPERTIES
  ENVIRONMENT "MALLOC_CHECK_=3")

# The eager JIT build error must be replayed at launch.
set_tests_properties(TestFix2025EagerJitBuildError PROPERTIES
  ENVIRONMENT "CHIP_LAZY_JIT=0" FAIL_REGULAR_EXPRESSION "")
set_tests_properties(TestFix2026MissingKernelEagerJit PROPERTIES
  ENVIRONMENT "CHIP_LAZY_JIT=0")

# Two libraries from one source, loaded one after the other (#2027).
set_source_files_properties(TestFix2027StaleModuleCacheLib.hip
  PROPERTIES LANGUAGE CXX)
foreach(V 1 2)
  add_library(TestFix2027Lib${V} SHARED TestFix2027StaleModuleCacheLib.hip)
  target_compile_definitions(TestFix2027Lib${V} PRIVATE VAL=${V})
  target_link_libraries(TestFix2027Lib${V} CHIP deviceInternal)
  target_include_directories(TestFix2027Lib${V}
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)
endforeach()
add_hip_runtime_test(TestFix2027StaleModuleCache.hip)
target_compile_definitions(TestFix2027StaleModuleCache PRIVATE
  LIB_A="$<TARGET_FILE_NAME:TestFix2027Lib1>"
  LIB_B="$<TARGET_FILE_NAME:TestFix2027Lib2>")
target_link_libraries(TestFix2027StaleModuleCache ${CMAKE_DL_LIBS})
add_dependencies(TestFix2027StaleModuleCache TestFix2027Lib1 TestFix2027Lib2)

# Names that the Test* glob does not match.
add_hip_runtime_test(RegressionTest302.hip)
add_hip_runtime_test(host-math-funcs.hip)

# CatchMemLeak1 monitors RSS growth which is unreliable on macOS
# (different ru_maxrss units, PoCL JIT memory behavior varies)
if(NOT APPLE)
  add_hip_runtime_test(CatchMemLeak1.hip)
endif()
if(OpenCL_LIBRARY) # Depends on OpenCL
  add_hip_runtime_test(TestBufferDevAddr.hip)
  add_hip_runtime_test(TestFix2285NativeContextRetain.hip)
endif()
if(LevelZero_LIBRARY) # Depends on Level Zero
  add_hip_runtime_test(TestFix1962PooledResidencyEviction.hip)
  add_hip_runtime_test(TestFix2282ReinitPerThreadQueue.hip)
  add_hip_runtime_test(TestL0FinishSharedWithExternalCmdList.hip)
endif()
# String literals are initialized program-scope globals, which rusticl/Mesa
# rejects ("Initializer for CrossWorkgroup variable not yet supported"), and
# native Vulkan has no numeric addresses for constant data.
if(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS AND NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_hip_runtime_test(TestFix1693StringTableOffset.hip)
  add_hip_runtime_test(TestFix1703ByteOffsetTable.hip)
endif()

add_shell_test(TestAssert.bash)
add_shell_test(TestAssertFail.bash)
add_shell_test(TestForgottenModuleUnload.bash)
add_shell_test(TestModuleLoadFromFile.bash)
add_shell_test(TestLinkHiprtc.bash)
add_shell_test(TestRuntimeWarnings.bash)

find_program(SPIRV_DIS spirv-dis)
find_program(
  CLANG_OFFLOAD_BUNDLER
  NAMES clang-offload-bundler-${LLVM_VERSION_MAJOR} clang-offload-bundler
  PATHS ${HIP_CLANG_PATH})
if(SPIRV_DIS AND (NOT USE_NEW_OFFLOAD_DRIVER OR CLANG_OFFLOAD_BUNDLER))
  # Inspects OpenCL-flavored (OpEntryPoint Kernel) SPIR-V.
  if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
    add_shell_test(TestBoolKernelParamSPIRV.bash)
  endif()
endif()

# The runtime's stderr must stay NUL-free at CHIP_LOGLEVEL=info (the Level
# Zero build log dump wrote the driver's terminating NUL and printed the
# "ZE Build Log:" line for empty logs; gtest death tests read captured stderr
# as a C string). Runs TestFixByvalStructArgSize and inspects its stderr; only
# meaningful for the build log path on the Level Zero backend.
add_shell_test(TestFixZeBuildLogNul.bash)

# spirv-extractor --check-for-doubles must see every device module in a binary,
# not just the first, or a multi-TU test runs on a device without fp64.
add_shell_test(TestFix1601ExtractorMultiTUDoubles.bash)

# The same defect, asserted where the wrapper actually runs. The shell test
# above cannot ship to the cross-staged aarch64 target, which takes no shell
# tests at all, so build the two translation units into a fixture and register
# THAT under the doubles wrapper: the fixture exits non-zero if it is ever
# executed, so ctest goes red exactly when the wrapper fails to look past the
# first device module, and reports a skip when it does. Only meaningful where
# the wrapper is in use.
if(CHIP_SKIP_TESTS_WITH_DOUBLES)
  set_source_files_properties(
    TestFix1601ExtractorMultiTUDoubles.hip
    inputs/ExtractorMultiTUDoublesTU2.hip PROPERTIES LANGUAGE CXX)
  add_executable(TestFix1601MultiTUDoublesFixture
    TestFix1601ExtractorMultiTUDoubles.hip
    inputs/ExtractorMultiTUDoublesTU2.hip)
  set_target_properties(TestFix1601MultiTUDoublesFixture PROPERTIES
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(TestFix1601MultiTUDoublesFixture CHIP deviceInternal)
  add_test(NAME TestFix1601MultiTUDoublesSkipped
    COMMAND ${SKIP_DOUBLE_TESTS}
            ${CMAKE_CURRENT_BINARY_DIR}/TestFix1601MultiTUDoublesFixture)
  # Assert the wrapper's OUTPUT, not its exit status. On a tree without the fix
  # for CHIP-SPV/chipStar#1592 the wrapper returns system()'s raw wait status
  # from main(), which keeps only the low 8 bits, and every child outcome maps
  # to 0 there: an exit code E arrives as E<<8, and a signal death arrives as
  # the shell's own 128+signal, likewise shifted. So an exit-status gate cannot
  # fail on such a tree, while a missing marker still can.
  set_tests_properties(TestFix1601MultiTUDoublesSkipped PROPERTIES
    PASS_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST: Kernel uses doubles"
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST: Kernel uses doubles")
endif()

# spirv-extractor --check-for-doubles wraps every test when
# CHIP_SKIP_TESTS_WITH_DOUBLES=ON; it must propagate the wrapped exit status.
add_shell_test(TestFix1592ExtractorExitStatus.bash)

# The same wrapper must also hand the test its arguments byte for byte; a
# Catch2 case name containing a space was being re-split by the shell.
add_shell_test(TestFix1600ExtractorArgvBoundaries.bash)

# --validate and -o must handle a module of any SPIR-V version (#1696).
# Validates the extracted module against the OpenCL environment.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestFix1696ExtractorSpirvVersion.bash)
endif()

# They must also exit 0 when the module uses fp64 (#1770).
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestFix1770ExtractorFp64ExitStatus.bash)
endif()

# The two volatile reproducers above are deliberately not registered as ctests:
# both PASS on a chipStar built without HipLowerVolatileAccessesPass, so neither
# can gate a regression. TestFixVolatileLoadLowering only checks that the
# accesses still compute the right values and is the compile input for the
# SPIR-V check below. TestFixKokkosUnorderedMapInsert is the real Kokkos insert
# idiom and is kept for reference, but it is a race: measured pre-fix it failed
# 1 of 3 runs on PVC and 0 of 3 on a B570 and a UHD 770.
# TestFix1508VolatileGlobalStaleness replaces them as the gate. It removes the
# race by priming the reader's cache before the writer runs, and pre-fix it
# fails 35840 of 35840 readers on both PVC and B570 while passing on parts whose
# global loads are already coherent. It is picked up by the Test*.hip glob.

# Volatile global accesses must reach the SPIR-V producer rewritten to bypass
# the core-private cache (Kokkos::volatile_load on PVC reads stale L1 data
# otherwise), in whichever of the two forms this build selected. Inspects the
# lowered device bitcode of TestFixVolatileLoadLowering.hip, and the SPIR-V
# module when spirv-dis exists.
# Inspects the OpenCL-path *-lower.bc, absent on the native Vulkan build.
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_shell_test(TestFixVolatileLoadLoweringSPIRV.bash)
endif()

# The SPIR-V check above proves what chipStar emits; this one proves what the
# consumer generates from it. IGC discards a cache hint when it widens adjacent
# stores, which let an A380 run unfixed code while every SPIR-V level check
# passed. Uses ocloc, which is an offline compiler and needs no GPU.
add_shell_test(TestFixVolatileLoadLoweringISA.bash)

add_shell_test(../run_testenvvars.sh)
set_tests_properties(run_testenvvars PROPERTIES
  TIMEOUT 60)

######################################
# Per-test properties, for tests registered above.
######################################

# This test checks if zeEventQuery is a blocking operation
# TODO - this should check if immediate cmd lists are being used
set_tests_properties(TestRecordEventBlocking PROPERTIES
  TIMEOUT 60)

# TestCompileError intentionally triggers ZE_RESULT_ERROR_MODULE_LINK_FAILURE
# so we need to clear the default FAIL regex which would match "FAILURE"
set_tests_properties(TestCompileError PROPERTIES FAIL_REGULAR_EXPRESSION "")

# Reproducer for issue #632: __syncthreads() must fence global memory.
set_tests_properties(TestSyncThreadsGlobalMem PROPERTIES TIMEOUT 300)

set_tests_properties(TestIGCCaching PROPERTIES
  TIMEOUT 60
  ENVIRONMENT "CHIP_MODULE_CACHE_DIR=/tmp/chipstar_test_cache_igc")

if(TEST TestFix3161VulkanCacheRewrite)
  # Exports its pipeline cache interposers so libCHIP binds to them.
  set_target_properties(TestFix3161VulkanCacheRewrite PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(TestFix3161VulkanCacheRewrite ${CMAKE_DL_LIBS})
  set_tests_properties(TestFix3161VulkanCacheRewrite PROPERTIES ENVIRONMENT
    "CHIP_MODULE_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/vk-cache-rewrite")
endif()

if(TEST TestVulkanModuleCacheAllPipelines)
  set_tests_properties(TestVulkanModuleCacheAllPipelines PROPERTIES ENVIRONMENT
    "CHIP_MODULE_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/vk-module-cache")
endif()

# Test hipLaunchHostFunc with multi-stream and events (from PR #1071)
set_tests_properties(TestHipLaunchHostFuncMultiStream PROPERTIES
  TIMEOUT 30)

set_tests_properties(TestEventResetWarnFlood PROPERTIES
  ENVIRONMENT "CHIP_LOGLEVEL=warn"
  FAIL_REGULAR_EXPRESSION "FAIL;reset\\(\\) called while event is recording")

# Reproducer for #1360 (sneaky_snake miscompile). Force -O2: the
# __clz(0)-poison miscompile only manifests at -O1 and above.
target_compile_options(TestSnakeMiscompileO2 PRIVATE -O2)

# Reproducer for the unresolved C99 <cmath> float libcalls (tgammaf and co).
# Run at warn level so the runtime's "Missing definition for 'tgammaf'" report
# is visible, and fail on it: on Level Zero the unresolved import surfaces only
# later, as ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED after the relink fallback.
set_tests_properties(TestFixStdCmathFloatLibcalls PROPERTIES
  ENVIRONMENT "CHIP_LOGLEVEL=warn"
  FAIL_REGULAR_EXPRESSION "FAIL;Missing definition for")

# CHIP_DEVICE_TYPE must be unset: combined with CHIP_PLATFORM it aborts before main.
set_source_files_properties(TestFix315PlatformOutOfRange.hip PROPERTIES LANGUAGE CXX)
add_executable(TestFix315PlatformOutOfRange TestFix315PlatformOutOfRange.hip)
target_link_libraries(TestFix315PlatformOutOfRange CHIP deviceInternal)
add_test(NAME TestFix315PlatformOutOfRange
  COMMAND env -u CHIP_DEVICE_TYPE CHIP_PLATFORM=99
    $<TARGET_FILE:TestFix315PlatformOutOfRange>)
set_tests_properties(TestFix315PlatformOutOfRange PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")

if(OpenCL_LIBRARY)
  # A bad allocation strategy must fail initialization, not crash in cleanup.
  add_test(NAME TestFix2258OpenCLInitFailure
    COMMAND env CHIP_BE=opencl CHIP_OCL_USE_ALLOC_STRATEGY=bogus
      $<TARGET_FILE:TestFix315PlatformOutOfRange>)
  set_tests_properties(TestFix2258OpenCLInitFailure PROPERTIES
    PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")
endif()

######################################
# Extra ctest invocations of already-registered executables.
######################################

add_test(NAME TestDefaultBackend_NoBE
  COMMAND env -u CHIP_BE -u CHIP_DEVICE_TYPE -u CHIP_PLATFORM -u CHIP_DEVICE
    ${CMAKE_CURRENT_BINARY_DIR}/TestDefaultBackend)
set_tests_properties(TestDefaultBackend_NoBE PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS")

# An empty CHIP_LOGLEVEL leaves the compiled-in default, which must not log at debug in non-Debug builds.
if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_test(NAME TestFix2237DefaultLogLevel
    COMMAND ${CMAKE_CURRENT_BINARY_DIR}/TestDefaultBackend)
  set_tests_properties(TestFix2237DefaultLogLevel PROPERTIES
    ENVIRONMENT "CHIP_LOGLEVEL="
    FAIL_REGULAR_EXPRESSION "CHIP (trace|debug|info) ")
endif()

# Regression test for https://github.com/CHIP-SPV/chipStar/issues/1199
# hipGetBackendNativeHandles must return "opencl" or "level0" in NativeHandles[0],
# never "default", even when CHIP_BE is unset.
add_test(NAME TestNativeHandlesBackendName_NoBE
  COMMAND env -u CHIP_BE -u CHIP_DEVICE_TYPE -u CHIP_PLATFORM -u CHIP_DEVICE
    ${CMAKE_CURRENT_BINARY_DIR}/TestNativeHandlesBackendName)
set_tests_properties(TestNativeHandlesBackendName_NoBE PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS"
  SKIP_RETURN_CODE ${CHIP_SKIP_TEST}
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

######################################
# Tests built by hand.
######################################

# Multi-TU test: same template instantiation in two separate TUs (#808)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -c
    ${CMAKE_CURRENT_SOURCE_DIR}/inputs/TemplatedKernelAddOne.hip
    -o ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o
    -MD -MF ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o.d -MT ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o
  DEPFILE ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o.d
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/inputs/TemplatedKernelAddOne.hip
    hipcc.bin CHIP devicelib_bc ${HIP_DEVICE_TOOLCHAIN_STAMP}
)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -c
    ${CMAKE_CURRENT_SOURCE_DIR}/inputs/TemplatedKernelAddTwo.hip
    -o ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o
    -MD -MF ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o.d -MT ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o
  DEPFILE ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o.d
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/inputs/TemplatedKernelAddTwo.hip
    hipcc.bin CHIP devicelib_bc ${HIP_DEVICE_TOOLCHAIN_STAMP}
)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc -c
    ${CMAKE_CURRENT_SOURCE_DIR}/TestTemplateKernelModules.hip
    -o ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o
    -MD -MF ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o.d -MT ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o
  DEPFILE ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o.d
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/TestTemplateKernelModules.hip
    hipcc.bin CHIP devicelib_bc ${HIP_DEVICE_TOOLCHAIN_STAMP}
)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules
  COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc
    ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o
    ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o
    ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o
    -o ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules
  DEPENDS
    ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules.o
    ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddOne.o
    ${CMAKE_CURRENT_BINARY_DIR}/TemplatedKernelAddTwo.o
  COMMENT "Linking TestTemplateKernelModules (multi-TU)"
)
add_custom_target(TestTemplateKernelModulesBuild ALL
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules)
add_test(NAME TestTemplateKernelModules
  COMMAND ${CMAKE_CURRENT_BINARY_DIR}/TestTemplateKernelModules)
set_tests_properties(TestTemplateKernelModules PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS"
  FAIL_REGULAR_EXPRESSION "device function is already registered"
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST"
  TIMEOUT 60)

# Module cache invalidation. The executable is built like any other runtime
# test, but it has to be run several times with different compilation inputs
# under one fresh cache directory, so it is registered through a driver script
# instead of add_hip_runtime_test's single invocation.
set_source_files_properties(TestModuleCacheInvalidation.hip PROPERTIES LANGUAGE CXX)
add_executable(TestModuleCacheInvalidation TestModuleCacheInvalidation.hip)
set_target_properties(TestModuleCacheInvalidation PROPERTIES CXX_STANDARD_REQUIRED ON)
target_link_libraries(TestModuleCacheInvalidation CHIP deviceInternal)
target_include_directories(TestModuleCacheInvalidation
  PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)
target_compile_definitions(TestModuleCacheInvalidation
  PRIVATE CHIP_SKIP_TEST=${CHIP_SKIP_TEST})
add_test(NAME TestModuleCacheInvalidation
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestModuleCacheInvalidation>
    -P ${CMAKE_SOURCE_DIR}/tests/run_module_cache_invalidation_test.cmake)
set_tests_properties(TestModuleCacheInvalidation PROPERTIES
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

# A device compiler that terminates the process during a module build must not
# leave the runtime deadlocked in its own exit handler (#1393). The exit is
# injected by an LD_PRELOAD interposer rather than by feeding a backend a module
# it rejects, so the test does not move with backend compiler behaviour, and a
# driver script owns the verdict because the expected outcome is a specific
# non-zero exit status.
if(UNIX AND NOT APPLE)
  set_source_files_properties(TestFix1393ExitDuringModuleBuild.hip
    PROPERTIES LANGUAGE CXX)
  add_executable(TestFix1393ExitDuringModuleBuild
    TestFix1393ExitDuringModuleBuild.hip)
  set_target_properties(TestFix1393ExitDuringModuleBuild PROPERTIES
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(TestFix1393ExitDuringModuleBuild CHIP deviceInternal)
  target_include_directories(TestFix1393ExitDuringModuleBuild
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)

  add_library(ExitDuringModuleBuildInterposer MODULE
    ExitDuringModuleBuildInterposer.cpp)
  target_link_libraries(ExitDuringModuleBuildInterposer ${CMAKE_DL_LIBS})
  # backtrace_symbols() names a frame only if its symbol is in a dynamic symbol
  # table, which is how the interposer recognises getOrCreateModule.
  target_link_options(ExitDuringModuleBuildInterposer PRIVATE -rdynamic)

  add_test(NAME TestFix1393ExitDuringModuleBuild
    COMMAND ${CMAKE_COMMAND}
      -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1393ExitDuringModuleBuild>
      -DINTERPOSER=$<TARGET_FILE:ExitDuringModuleBuildInterposer>
      -DEXPECTED_EXIT_CODE=93
      -DTEST_TIMEOUT=60
      -P ${CMAKE_SOURCE_DIR}/tests/run_exit_during_module_build_test.cmake)
  set_tests_properties(TestFix1393ExitDuringModuleBuild PROPERTIES
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST"
    TIMEOUT 120)
endif()

# A clFlush that fails with a status the conversion table does not map aborts
# the process instead of raising a HIP error (#1604). The failure cannot be
# provoked from HIP, so an interposer returns CL_OUT_OF_RESOURCES from one
# clFlush call, and a driver script owns the verdict because it has to sweep
# the ordinal and because the outcome under test is whether the process
# survives at all.
if(UNIX AND NOT APPLE)
  set_source_files_properties(TestFix1604ClFlushErrorMap.hip
    PROPERTIES LANGUAGE CXX)
  add_executable(TestFix1604ClFlushErrorMap TestFix1604ClFlushErrorMap.hip)
  set_target_properties(TestFix1604ClFlushErrorMap PROPERTIES
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(TestFix1604ClFlushErrorMap CHIP deviceInternal)
  target_include_directories(TestFix1604ClFlushErrorMap
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)

  add_library(ClFlushErrorInterposer MODULE ClFlushErrorInterposer.cpp)
  target_link_libraries(ClFlushErrorInterposer ${CMAKE_DL_LIBS})

  add_test(NAME TestFix1604ClFlushErrorMap
    COMMAND ${CMAKE_COMMAND}
      -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1604ClFlushErrorMap>
      -DINTERPOSER=$<TARGET_FILE:ClFlushErrorInterposer>
      -DTEST_TIMEOUT=60
      -P ${CMAKE_SOURCE_DIR}/tests/run_clflush_error_map_test.cmake)
  set_tests_properties(TestFix1604ClFlushErrorMap PROPERTIES
    PASS_REGULAR_EXPRESSION "PASS"
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST"
    TIMEOUT 300)
endif()

# An unmapped clSetEventCallback error aborts instead of raising a HIP error
# (#2008); the test links an interposer that fails the first call.
if(UNIX AND NOT APPLE)
  set_source_files_properties(TestFix2008ClSetEventCallbackErrorMap.hip
    PROPERTIES LANGUAGE CXX)
  add_executable(TestFix2008ClSetEventCallbackErrorMap
    TestFix2008ClSetEventCallbackErrorMap.hip
    ClSetEventCallbackErrorInterposer.cpp)
  target_link_libraries(TestFix2008ClSetEventCallbackErrorMap
    CHIP deviceInternal)
  target_include_directories(TestFix2008ClSetEventCallbackErrorMap
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)

  add_test(NAME TestFix2008ClSetEventCallbackErrorMap
    COMMAND TestFix2008ClSetEventCallbackErrorMap)
  set_tests_properties(TestFix2008ClSetEventCallbackErrorMap PROPERTIES
    SKIP_RETURN_CODE ${CHIP_SKIP_TEST})
endif()

# hipMemset on a hipHostRegister'ed pointer must not SVM map it on coarse grain
# SVM (#2362); the test links an interposer that reports coarse-only SVM.
if(UNIX AND NOT APPLE)
  add_hip_runtime_test(TestFix2362CoarseMapHostPointer.hip)
  target_sources(TestFix2362CoarseMapHostPointer PRIVATE
    CoarseSvmMapInterposer.cpp)
  target_link_libraries(TestFix2362CoarseMapHostPointer ${CMAKE_DL_LIBS})
  set_tests_properties(TestFix2362CoarseMapHostPointer PROPERTIES
    ENVIRONMENT "CHIP_OCL_USE_ALLOC_STRATEGY=svm")
endif()

# A failed device-side assertion must report its message on stderr, where ROCm
# writes it and where gtest death tests (Kokkos hip_DeathTest.abort_from_device)
# look for it; device printf only reaches stdout. The expected outcome is a
# SIGABRT death plus specific stderr content, which add_hip_runtime_test cannot
# express, so a driver script owns the verdict.
#
# Registered only with program-scope globals enabled: __assert_fail is a weak
# noinline device function, so the abort flag it sets is loaded outside any
# kernel and the globals-as-kernel-args lowering (HipGlobalVariables.cpp,
# CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS=OFF) leaves it a program-scope
# global with an initializer, which rusticl/Mesa rejects at spirv_to_nir
# ("Initializer for CrossWorkgroup variable not yet supported"). Any device
# abort reached through a non-inlined function fails the same way there.
if(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS)
  set_source_files_properties(TestDeviceAbortStderr.hip PROPERTIES LANGUAGE CXX)
  add_executable(TestDeviceAbortStderr TestDeviceAbortStderr.hip)
  set_target_properties(TestDeviceAbortStderr PROPERTIES CXX_STANDARD_REQUIRED ON)
  target_link_libraries(TestDeviceAbortStderr CHIP deviceInternal)
  target_include_directories(TestDeviceAbortStderr
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)
  add_test(NAME TestDeviceAbortStderr
    COMMAND ${CMAKE_COMMAND}
      -DTEST_EXECUTABLE=$<TARGET_FILE:TestDeviceAbortStderr>
      -DTEST_TIMEOUT=60
      -P ${CMAKE_SOURCE_DIR}/tests/run_device_abort_stderr_test.cmake)
  set_tests_properties(TestDeviceAbortStderr PROPERTIES TIMEOUT 120)
endif()
# Reproducer for the unregistered comdat device variables (a function-local
# static __device__ variable, an inline __device__ variable, a template static
# data member). The bug needs two device modules carrying the same variables,
# so the test is linked from two translation units, which
# add_hip_runtime_test cannot express. Run at warn level so the runtime's
# device variable diagnostics are visible in the log.
#
# The function-local static and the inline variable are not lowered by
# HipGlobalVariables (not externally_initialized, local_unnamed_addr) and stay
# initialized program-scope globals in the device module. That is what
# CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS=OFF is built for avoiding: its
# target drivers (rusticl/radeonsi) reject the module outright ("Initializer
# for CrossWorkgroup variable not yet supported in Mesa", #1279), so the test
# is only registered when the option is ON.
if(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS)
set_source_files_properties(TestFixFunctionLocalStaticDeviceVar.hip
  inputs/FunctionLocalStaticDeviceVarTU2.hip PROPERTIES LANGUAGE CXX)
add_executable(TestFixFunctionLocalStaticDeviceVar
  TestFixFunctionLocalStaticDeviceVar.hip
  inputs/FunctionLocalStaticDeviceVarTU2.hip)
set_target_properties(TestFixFunctionLocalStaticDeviceVar PROPERTIES
  CXX_STANDARD_REQUIRED ON)
target_link_libraries(TestFixFunctionLocalStaticDeviceVar CHIP deviceInternal)
target_include_directories(TestFixFunctionLocalStaticDeviceVar
  PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)
target_compile_definitions(TestFixFunctionLocalStaticDeviceVar
  PRIVATE CHIP_SKIP_TEST=${CHIP_SKIP_TEST})
add_test(NAME TestFixFunctionLocalStaticDeviceVar
  COMMAND ${HIP_PROFILE_TESTS_COMMAND} ${SKIP_DOUBLE_TESTS}
    ${CMAKE_CURRENT_BINARY_DIR}/TestFixFunctionLocalStaticDeviceVar)
set_tests_properties(TestFixFunctionLocalStaticDeviceVar PROPERTIES
  ENVIRONMENT "CHIP_LOGLEVEL=warn"
  PASS_REGULAR_EXPRESSION "PASS"
  FAIL_REGULAR_EXPRESSION "FAIL"
  SKIP_RETURN_CODE ${CHIP_SKIP_TEST}
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST"
  TIMEOUT 120)
endif()

# The OpenCL backend's queue mode switch must not leak the barrier event it
# enqueues (#1543). The leak cannot be seen through the HIP API, so an
# LD_PRELOAD interposer keeps the reference balance of every barrier event and
# a driver script turns its report into the verdict.
if(UNIX AND NOT APPLE)
  set_source_files_properties(TestFix1543SwitchModeEventLeak.hip
    PROPERTIES LANGUAGE CXX)
  add_executable(TestFix1543SwitchModeEventLeak
    TestFix1543SwitchModeEventLeak.hip)
  set_target_properties(TestFix1543SwitchModeEventLeak PROPERTIES
    CXX_STANDARD_REQUIRED ON)
  target_link_libraries(TestFix1543SwitchModeEventLeak CHIP deviceInternal)
  target_include_directories(TestFix1543SwitchModeEventLeak
    PRIVATE $<TARGET_PROPERTY:CHIP,INCLUDE_DIRECTORIES>)

  add_library(BarrierEventLeakInterposer MODULE
    BarrierEventLeakInterposer.cpp)
  target_link_libraries(BarrierEventLeakInterposer ${CMAKE_DL_LIBS})

  add_test(NAME TestFix1543SwitchModeEventLeak
    COMMAND ${CMAKE_COMMAND}
      -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1543SwitchModeEventLeak>
      -DINTERPOSER=$<TARGET_FILE:BarrierEventLeakInterposer>
      -DTEST_TIMEOUT=60
      -P ${CMAKE_SOURCE_DIR}/tests/run_barrier_event_leak_test.cmake)
  set_tests_properties(TestFix1543SwitchModeEventLeak PROPERTIES
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST"
    TIMEOUT 120)
endif()
