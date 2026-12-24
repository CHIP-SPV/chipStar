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

add_hip_test(TestHiprtcCPPKernels.cc)
add_hip_test(TestHiprtcOptions.cc)
add_hip_test(TestShellMetacharacters.cc)
add_hip_test(TestConstantMemory.cc)
add_hip_test(TestProjectionBasisKernel.cc)
add_hip_test(TestFixHiprtcFp64Skip.cc)

# The two tests above compile an fp64 kernel through hipRTC and skip themselves
# when the device reports no doubles. Assert their OUTPUT rather than their exit
# status, because the status carries no verdict on the devices these gates are
# for: there the run goes through ${SKIP_DOUBLE_TESTS}, whose main() returns
# system()'s raw wait status, and ctest keeps only the low 8 bits of it, so a
# child that exits 1 arrives as 0. A gate on the status therefore cannot go red
# on an fp64-less device however broken the skip is, while a missing marker
# still can.
set_tests_properties(TestFixHiprtcFp64Skip PROPERTIES
  PASS_REGULAR_EXPRESSION "PASSED|HIP_SKIP_THIS_TEST")
set_tests_properties(TestProjectionBasisKernel PROPERTIES
  PASS_REGULAR_EXPRESSION
    "All projection basis HIPRTC tests PASSED|HIP_SKIP_THIS_TEST")

add_hip_test(TestFix1887HipFuncGetAttribute.cc)
if(NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  add_hip_test(TestFix2705PackedArgs.cc)
endif()

add_executable(TestFix1335HiprtcCacheForcedInclude EXCLUDE_FROM_ALL
  TestFix1335HiprtcCacheForcedInclude.cc)
# Plain C++, no deviceInternal: no fat binary, so no backend init and no GPU.
target_link_libraries(TestFix1335HiprtcCacheForcedInclude host)
target_include_directories(TestFix1335HiprtcCacheForcedInclude
  PUBLIC ${CMAKE_BINARY_DIR}/include)
add_dependencies(build_tests TestFix1335HiprtcCacheForcedInclude)
add_test(NAME TestFix1335HiprtcCacheForcedInclude
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1335HiprtcCacheForcedInclude>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)

add_hip_test(TestHiprtcCacheNameExpressions.cc)
# This test exercises the HIPRTC SPIR-V cache, so it needs CHIP_MODULE_CACHE_DIR
# set in the environment at libCHIP static-init time. Use a private directory
# under the build tree so the test does not collide with the default cache
# location. The test itself clears any stale `hiprtc/` subdir at startup so
# repeat ctest invocations always start from a known-empty cache.
set_tests_properties(TestHiprtcCacheNameExpressions PROPERTIES
  ENVIRONMENT "CHIP_MODULE_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/test_cache_TestHiprtcCacheNameExpressions")

add_executable(TestFix1682HiprtcCacheNameExprMacro EXCLUDE_FROM_ALL
  TestFix1682HiprtcCacheNameExprMacro.cc)
# Plain C++, no deviceInternal: no fat binary, so no backend init and no GPU.
target_link_libraries(TestFix1682HiprtcCacheNameExprMacro host)
target_include_directories(TestFix1682HiprtcCacheNameExprMacro
  PUBLIC ${CMAKE_BINARY_DIR}/include)
add_dependencies(build_tests TestFix1682HiprtcCacheNameExprMacro)
add_test(NAME TestFix1682HiprtcCacheNameExprMacro
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1682HiprtcCacheNameExprMacro>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)

# TestHiprtcCacheIncludes needs its cache env set before the process starts (see
# tests/run_test_with_fresh_cache.cmake), so instead of add_hip_test's plain
# command we build the executable the same way and register it through the run
# wrapper that provisions a fresh, unique cache directory per run.
add_executable(TestHiprtcCacheIncludes EXCLUDE_FROM_ALL TestHiprtcCacheIncludes.cc)
set_target_properties(TestHiprtcCacheIncludes PROPERTIES CXX_STANDARD_REQUIRED ON)
target_link_libraries(TestHiprtcCacheIncludes CHIP deviceInternal)
target_include_directories(TestHiprtcCacheIncludes
  PUBLIC ${CMAKE_SOURCE_DIR}/HIP/include ${CMAKE_SOURCE_DIR}/include)
add_dependencies(build_tests TestHiprtcCacheIncludes)
add_test(NAME TestHiprtcCacheIncludes
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestHiprtcCacheIncludes>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)
set_tests_properties(TestHiprtcCacheIncludes PROPERTIES
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

# TestHiprtcCacheProgramLog likewise needs a guaranteed-empty cache before the
# process starts, so that its first compile is a cold miss and its second is a
# hit. Registered through the same run wrapper.
add_executable(TestHiprtcCacheProgramLog EXCLUDE_FROM_ALL TestHiprtcCacheProgramLog.cc)
set_target_properties(TestHiprtcCacheProgramLog PROPERTIES CXX_STANDARD_REQUIRED ON)
target_link_libraries(TestHiprtcCacheProgramLog CHIP deviceInternal)
target_include_directories(TestHiprtcCacheProgramLog
  PUBLIC ${CMAKE_SOURCE_DIR}/HIP/include ${CMAKE_SOURCE_DIR}/include)
add_dependencies(build_tests TestHiprtcCacheProgramLog)
add_test(NAME TestHiprtcCacheProgramLog
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestHiprtcCacheProgramLog>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)
set_tests_properties(TestHiprtcCacheProgramLog PROPERTIES
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

add_executable(TestFix1660HiprtcCacheToolchain EXCLUDE_FROM_ALL
  TestFix1660HiprtcCacheToolchain.cc)
# Plain C++, no deviceInternal: no fat binary, so no backend init and no GPU.
target_link_libraries(TestFix1660HiprtcCacheToolchain host)
target_include_directories(TestFix1660HiprtcCacheToolchain
  PUBLIC ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(TestFix1660HiprtcCacheToolchain
  PRIVATE PASS_PLUGIN="$<TARGET_FILE:LLVMHipPasses>")
add_dependencies(build_tests TestFix1660HiprtcCacheToolchain)
add_test(NAME TestFix1660HiprtcCacheToolchain
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1660HiprtcCacheToolchain>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)
# The mtime bump changes every concurrent hipRTC cache key, so run alone.
set_tests_properties(TestFix1660HiprtcCacheToolchain PROPERTIES RUN_SERIAL TRUE)

add_executable(TestFix1660HiprtcCacheOptions EXCLUDE_FROM_ALL
  TestFix1660HiprtcCacheOptions.cc)
target_link_libraries(TestFix1660HiprtcCacheOptions host)
target_include_directories(TestFix1660HiprtcCacheOptions
  PUBLIC ${CMAKE_BINARY_DIR}/include)
add_dependencies(build_tests TestFix1660HiprtcCacheOptions)
add_test(NAME TestFix1660HiprtcCacheOptions
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1660HiprtcCacheOptions>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)

add_executable(TestFix1665HiprtcCacheEnv EXCLUDE_FROM_ALL
  TestFix1665HiprtcCacheEnv.cc)
target_link_libraries(TestFix1665HiprtcCacheEnv host)
target_include_directories(TestFix1665HiprtcCacheEnv
  PUBLIC ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(TestFix1665HiprtcCacheEnv
  PRIVATE CLANGXX="${LLVM_TOOLS_BINARY_DIR}/clang++")
add_dependencies(build_tests TestFix1665HiprtcCacheEnv)
add_test(NAME TestFix1665HiprtcCacheEnv
  COMMAND ${CMAKE_COMMAND}
    -DTEST_EXECUTABLE=$<TARGET_FILE:TestFix1665HiprtcCacheEnv>
    -P ${CMAKE_SOURCE_DIR}/tests/run_test_with_fresh_cache.cmake)
