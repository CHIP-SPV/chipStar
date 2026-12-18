function(add_hip_test MAIN_SOURCE)
  get_filename_component(EXEC_NAME ${MAIN_SOURCE} NAME_WLE)
  set_source_files_properties(${MAIN_SOURCE} PROPERTIES LANGUAGE CXX)
  add_executable("${EXEC_NAME}" EXCLUDE_FROM_ALL ${MAIN_SOURCE})
  set_target_properties("${EXEC_NAME}" PROPERTIES CXX_STANDARD_REQUIRED ON)

  target_link_libraries("${EXEC_NAME}" CHIP deviceInternal)
  target_include_directories("${EXEC_NAME}"
    PUBLIC ${CMAKE_SOURCE_DIR}/HIP/include ${CMAKE_SOURCE_DIR}/include)

  add_test(NAME ${EXEC_NAME} COMMAND ${SKIP_DOUBLE_TESTS} ${CMAKE_CURRENT_BINARY_DIR}/${EXEC_NAME})
  set_tests_properties("${EXEC_NAME}" PROPERTIES
    SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")
  add_dependencies(build_tests "${EXEC_NAME}")
endfunction()

# configure_llvm.sh must not depend on the network to check out a pinned tag it
# already has. Needs only git, so it runs everywhere.
add_test(NAME configure_llvm_pinned_fetch
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/configure_llvm_pinned_fetch.bash
    ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/configure_llvm.sh)
set_tests_properties(configure_llvm_pinned_fetch PROPERTIES
  FAIL_REGULAR_EXPRESSION "FAIL"
  PASS_REGULAR_EXPRESSION "PASSED")

# The Mali workflow's image GC must not delete the image the run just built.
# Needs only text processing, no docker.
add_test(NAME cross_image_gc
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/cross_image_gc.bash
    ${CMAKE_CURRENT_SOURCE_DIR}/../.github/workflows/unit-tests-arm64-mali.yml)
set_tests_properties(cross_image_gc PROPERTIES
  FAIL_REGULAR_EXPRESSION "FAIL"
  PASS_REGULAR_EXPRESSION "PASSED")

add_subdirectory(compiler)
add_subdirectory(cuda)
add_subdirectory(devicelib)
add_subdirectory(fromLibCeed)
add_subdirectory(hiprtc)
add_subdirectory(post-install)
add_subdirectory(runtime)
add_subdirectory(libraries)
add_subdirectory(benchmarks)
add_subdirectory(regression)

# Reproducer for CHIP-SPV/chipStar#1488. clang loads lib/libLLVMHipSpvPasses.so
# as a pass plugin (through --hip-path) while compiling HIP device code, so
# every object compiled from a HIP source has to be ordered after that link.
# The walk follows order-only inputs, which is where the Ninja generator puts
# target-level dependencies. One probe per registration path: the Test* glob
# in runtime/, add_hip_test(), and the catch suite, whose own CMake tree
# compiles with hipcc.bin and never links CHIP.
if(CMAKE_GENERATOR MATCHES "Ninja")
  find_package(Python3 COMPONENTS Interpreter)
endif()
if(CMAKE_GENERATOR MATCHES "Ninja" AND Python3_Interpreter_FOUND)
  set(BUILD_ORDER_PROBES
    $<TARGET_OBJECTS:TestKernelArgs>
    $<TARGET_OBJECTS:TestFixUmul64hi>)
  if(TARGET ErrorHandlingTest)
    list(APPEND BUILD_ORDER_PROBES $<TARGET_OBJECTS:ErrorHandlingTest>)
  endif()
  add_test(NAME TestFix1488PassPluginBuildOrder
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_build_order.py
      --ninja ${CMAKE_MAKE_PROGRAM} --build-dir ${CMAKE_BINARY_DIR}
      --required $<TARGET_FILE:LLVMHipPasses> ${BUILD_ORDER_PROBES})
endif()

# Reproduce #1486: the SPIRV-Tools ExternalProject named its compilers by bare
# name, so a PATH that differs between two builds made cmake wipe the
# external's cache and `ninja install` wrote to /usr/local. Script test:
# configures the module on its own and drives the generated configure step.
add_test(NAME TestFix1486SpirvToolsInstallPrefix
  COMMAND ${CMAKE_COMMAND}
    -DCHIPSTAR_SOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DGENERATOR=${CMAKE_GENERATOR}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix1486SpirvToolsInstallPrefix.cmake)
set_tests_properties(TestFix1486SpirvToolsInstallPrefix PROPERTIES TIMEOUT 300)

# Reproduce #2220: https://github.com/CHIP-SPV/chipStar/issues/2220 (CHIP_PLATFORM=0 reaches the OpenCL table call)
if(UNIX AND NOT APPLE AND NOT CHIP_BUILD_SHARED_LIBS)
  add_library(TestFix2220DriverError MODULE TestFix2220DriverError.cc)
  add_dependencies(build_tests TestFix2220DriverError hipInfoBin)
  set(TestFix2220_Level0 "hipErrorNotInitialized \\(ZE_RESULT_ERROR_DEVICE_LOST \\)")
  set(TestFix2220_OpenCL "hipErrorInvalidDevice \\(CL_INVALID_PLATFORM \\)")
  foreach(BE Level0 OpenCL)
    string(TOUPPER ${BE} BE_UC)
    string(TOLOWER ${BE} BE_LC)
    if(HAVE_${BE_UC})
      add_test(NAME TestFix2220StaticErrorTable${BE} COMMAND env -u CHIP_DEVICE_TYPE ${CMAKE_BINARY_DIR}/hipInfo)
      set_tests_properties(TestFix2220StaticErrorTable${BE} PROPERTIES
        ENVIRONMENT "CHIP_BE=${BE_LC};CHIP_PLATFORM=0;CHIP_LOGLEVEL=err;LD_PRELOAD=$<TARGET_FILE:TestFix2220DriverError>"
        PASS_REGULAR_EXPRESSION "${TestFix2220_${BE}}"
        SKIP_REGULAR_EXPRESSION "failed to initialize any devices" TIMEOUT 120)
    endif()
  endforeach()
endif()

# Reproduce #2082: SPIRV-Tools tracked the fork's main, so reused and fresh build dirs differed.
add_test(NAME TestFix2082SpirvToolsPinned
  COMMAND ${CMAKE_COMMAND}
    -DCHIPSTAR_SOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DGENERATOR=${CMAKE_GENERATOR}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2082SpirvToolsPinned.cmake)
set_tests_properties(TestFix2082SpirvToolsPinned PROPERTIES TIMEOUT 300)

# Reproduce #2205: find_package(SPIRV-Tools) left no SPIRV-Tools target, so CHIP linked a bare -lSPIRV-Tools.
add_test(NAME TestFix2205SpirvToolsTarget
  COMMAND ${CMAKE_COMMAND}
    -DCHIPSTAR_SOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DLLVM_CONFIG_BIN=${LLVM_CONFIG_BIN}
    -DGENERATOR=${CMAKE_GENERATOR}
    -DOpenCL_LIBRARY=${OpenCL_LIBRARY}
    -DOpenCL_INCLUDE_DIR=${OpenCL_INCLUDE_DIR}
    -DLevelZero_LIBRARY=${LevelZero_LIBRARY}
    -DCHIP_USE_NATIVE_VULKAN_SPIRV=${CHIP_USE_NATIVE_VULKAN_SPIRV}
    -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
    -DLLVM_SPIRV=${LLVM_SPIRV}
    -DCHIP_LLVM_USE_INTERGRATED_SPIRV=${CHIP_LLVM_USE_INTERGRATED_SPIRV}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2205SpirvToolsTarget.cmake)
set_tests_properties(TestFix2205SpirvToolsTarget PROPERTIES TIMEOUT 300
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

# Reproduce #1632: a build directory reconfigured with a different
# LLVM_CONFIG_BIN kept the first LLVM's tools, packages and compilers.
add_test(NAME TestFix1632LlvmConfigChanged
  COMMAND ${CMAKE_COMMAND}
    -DCHIPSTAR_SOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DLLVM_CONFIG_BIN=${LLVM_CONFIG_BIN}
    -DGENERATOR=${CMAKE_GENERATOR}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix1632LlvmConfigChanged.cmake)
set_tests_properties(TestFix1632LlvmConfigChanged PROPERTIES TIMEOUT 300
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

# https://github.com/CHIP-SPV/chipStar/issues/2212 (logDebug is compiled out of non-Debug builds)
if(NOT CHIP_BUILD_SHARED_LIBS AND CHIP_DEBUG_BUILD)
  add_dependencies(build_tests hipInfoBin)
  add_test(NAME TestFix2212StaticEnvReadBeforeBackend COMMAND ${CMAKE_BINARY_DIR}/hipInfo)
  set_tests_properties(TestFix2212StaticEnvReadBeforeBackend PROPERTIES
    ENVIRONMENT "CHIP_BE=default;CHIP_LOGLEVEL=debug"
    PASS_REGULAR_EXPRESSION "CHIP_BE = default.*__hipRegisterFatBinary" TIMEOUT 120)
endif()

add_test(NAME TestFix1635HostTarget
  COMMAND ${CMAKE_COMMAND}
    -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
    -DCXX_COMPILER_TARGET=${CMAKE_CXX_COMPILER_TARGET}
    -DHIP_INFO=${CMAKE_BINARY_DIR}/share/.hipInfo
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix1635HostTarget.cmake)
set_tests_properties(TestFix1635HostTarget PROPERTIES
  SKIP_REGULAR_EXPRESSION "HIP_SKIP_THIS_TEST")

if(NOT CHIP_BUILD_SHARED_LIBS AND NOT APPLE AND NOT CMAKE_CROSSCOMPILING)
  # Reproduce #2202: consumers link libCHIP.a without -flto, so it must not hold bitcode.
  add_test(NAME TestFix2202StaticLibLinksWithoutLTO
    COMMAND ${CMAKE_CXX_COMPILER} -r -nostdlib -Wl,--whole-archive $<TARGET_FILE:CHIP>
      -o ${CMAKE_CURRENT_BINARY_DIR}/TestFix2202StaticLibLinksWithoutLTO.o)
endif()

if(CHIP_BUILD_SHARED_LIBS AND NOT APPLE AND NOT CMAKE_CROSSCOMPILING)
  # Reproduce #2787: FindCUDA links libcudart_static.a by full path with the host compiler.
  add_test(NAME TestFix2787CudartStatic
    COMMAND ${CMAKE_CXX_COMPILER} ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2787CudartStatic.cc
      ${CMAKE_BINARY_DIR}/libcudart_static.a -Wl,-rpath,${CMAKE_BINARY_DIR}
      -o ${CMAKE_CURRENT_BINARY_DIR}/TestFix2787CudartStatic)
endif()

# Reproduce #2200: concurrent installs must each keep their own .hipInfo.
add_test(NAME TestFix2200ConcurrentInstallHipInfo
  COMMAND ${CMAKE_COMMAND}
    -DBUILD_DIR=${CMAKE_BINARY_DIR}
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/TestFix2200ConcurrentInstallHipInfo
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2200ConcurrentInstallHipInfo.cmake)
set_tests_properties(TestFix2200ConcurrentInstallHipInfo PROPERTIES RESOURCE_LOCK chipStarInstall)

if(CHIP_BUILD_SHARED_LIBS AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
# Reproduce #2042: CMake's CUDA language and find_package(CUDAToolkit) must
# work with the installed cucc, with or without the toolchain file.
add_test(NAME TestFix2042CMakeCuda
  COMMAND ${CMAKE_COMMAND}
    -DBUILD_DIR=${CMAKE_BINARY_DIR}
    -DGENERATOR=${CMAKE_GENERATOR}
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/TestFix2042CMakeCuda
    -DCONSUMER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/TestFix2042CMakeCuda
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2042CMakeCuda.cmake)
set_tests_properties(TestFix2042CMakeCuda PROPERTIES TIMEOUT 900 RESOURCE_LOCK chipStarInstall)
# Reproduce #2046: CUDA_SEPARABLE_COMPILATION needs cucc -rdc and -dlink.
if(NOT APPLE)
add_test(NAME TestFix2046CMakeCudaRdc
  COMMAND ${CMAKE_COMMAND}
    -DBUILD_DIR=${CMAKE_BINARY_DIR}
    -DGENERATOR=${CMAKE_GENERATOR}
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/TestFix2046CMakeCudaRdc
    -DCONSUMER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/TestFix2046CMakeCudaRdc
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2042CMakeCuda.cmake)
set_tests_properties(TestFix2046CMakeCudaRdc PROPERTIES TIMEOUT 900 RESOURCE_LOCK chipStarInstall)
endif()
endif()

add_test(NAME TestFix2047InstallPrefixSpace
  COMMAND ${CMAKE_COMMAND}
    -DBUILD_DIR=${CMAKE_BINARY_DIR}
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/TestFix2047InstallPrefixSpace
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2047InstallPrefixSpace.cmake)
set_tests_properties(TestFix2047InstallPrefixSpace PROPERTIES RESOURCE_LOCK chipStarInstall)

if(CHIP_USE_NATIVE_VULKAN_SPIRV)
# Reproduce #2216: find_package(hip) must find Vulkan::Vulkan, which hip::CHIP links.
add_test(NAME TestFix2216VulkanConsumer
  COMMAND ${CMAKE_COMMAND}
    -DBUILD_DIR=${CMAKE_BINARY_DIR}
    -DGENERATOR=${CMAKE_GENERATOR}
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/TestFix2216VulkanConsumer
    -DCONSUMER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/post-install/HipHostTarget
    -P ${CMAKE_CURRENT_SOURCE_DIR}/TestFix2216VulkanConsumer.cmake)
set_tests_properties(TestFix2216VulkanConsumer PROPERTIES RUN_SERIAL TRUE)
endif()

if(NOT CHIP_BUILD_SHARED_LIBS)
  # Reproduce #2203: hipcc links libCHIP.a, whose own dependencies .hipInfo must also list.
  add_test(NAME TestFix2203StaticHipccLink
    COMMAND ${CMAKE_BINARY_DIR}/bin/hipcc ${CMAKE_SOURCE_DIR}/samples/hipInfo/hipInfo.cpp
      -o ${CMAKE_CURRENT_BINARY_DIR}/TestFix2203StaticHipccLink)
endif()
