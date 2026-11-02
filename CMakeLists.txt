# =============================================================================
# CMake build system files
#
# Copyright (c) 2021-22 chipStar developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# =============================================================================

execute_process(
  COMMAND uname -m
  OUTPUT_VARIABLE DETECTED_ARCHITECTURE
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "Detected architecture: ${DETECTED_ARCHITECTURE}")

# temporary
add_compile_options(-Wno-format-extra-args)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-duplicate-decl-specifier \
-Wno-tautological-constant-compare  -Wno-c++20-extensions -Wno-unused-result \
-Wno-delete-abstract-non-virtual-dtor -Wno-deprecated-declarations -Wunused-command-line-argument -gdwarf-4")

# Find GCC installation path
execute_process(
  COMMAND which gcc
  OUTPUT_VARIABLE GCC_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Resolve symlinks first: on distros where `gcc` is a ccache shim
# (e.g. Fedora's /usr/lib64/ccache/gcc -> /usr/bin/ccache), the unresolved
# path yields a wrong --gcc-toolchain base (issue #937).
get_filename_component(GCC_PATH "${GCC_PATH}" REALPATH)

# Extract the base path (removing /bin/gcc from the end)
get_filename_component(GCC_BASE_PATH ${GCC_PATH} DIRECTORY)
get_filename_component(GCC_BASE_PATH ${GCC_BASE_PATH} DIRECTORY)

message(STATUS "GCC base path: ${GCC_BASE_PATH}")
# Necessary on some systems with nonstandard GCC installations
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --gcc-toolchain=${GCC_BASE_PATH}")

# end temporary
cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

set(CHIPSTAR_MAJOR_VERSION 1)
set(CHIPSTAR_MINOR_VERSION 4)
set(CHIPSTAR_PATCH_VERSION 0)
set(CHIPSTAR_VERSION "${CHIPSTAR_MAJOR_VERSION}.${CHIPSTAR_MINOR_VERSION}.${CHIPSTAR_PATCH_VERSION}")

project(chipStar
  VERSION ${CHIPSTAR_VERSION}
  DESCRIPTION "HIP implementation for runtimes that support SPIR-V"
  LANGUAGES NONE)

include(FindLLVM) # Enables C, CXX
include(LLVMCheck)
include(chip_spv_cmake_macros)
enable_testing()

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/install" CACHE PATH "..." FORCE)
endif()

set(REQUIRED_DIRECTORIES
    HIPCC
    HIP
    bitcode/ROCm-Device-Libs
    hip-tests
    hip-testsuite
)

foreach(dir ${REQUIRED_DIRECTORIES})
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/${dir}")
        message(FATAL_ERROR "Directory '${dir}' is missing. Please execute: git submodule update --init")
    endif()
endforeach()

# =============================================================================
# chipStar CMAKE DEPENDENCIES
if(NOT DEFINED OpenCL_LIBRARY)
  if(APPLE)
    # On macOS, search DYLD_LIBRARY_PATH and LIBRARY_PATH for ocl-icd-loader
    # Prefer ocl-icd-loader over macOS OpenCL framework (which lacks SPIR-V support)
    message(STATUS "OpenCL_LIBRARY was not set. Searching for libOpenCL in DYLD_LIBRARY_PATH/LIBRARY_PATH")
    # Never Apple's OpenCL.framework (OpenCL 1.2, no SPIR-V)
    set(_CHIP_FIND_FRAMEWORK "${CMAKE_FIND_FRAMEWORK}")
    set(CMAKE_FIND_FRAMEWORK NEVER)
    find_library(OpenCL_LIBRARY NAMES OpenCL libOpenCL.dylib
      PATHS ENV DYLD_LIBRARY_PATH ENV LIBRARY_PATH
      NO_DEFAULT_PATH NO_CACHE)
    if(NOT OpenCL_LIBRARY)
      # Fallback to default search
      find_library(OpenCL_LIBRARY NAMES OpenCL NO_CACHE)
    endif()
    set(CMAKE_FIND_FRAMEWORK "${_CHIP_FIND_FRAMEWORK}")
  else()
    message(STATUS "OpenCL_LIBRARY was not set. Searching for libOpenCL.so in LD_LIBRARY_PATH")
    find_library(OpenCL_LIBRARY NAMES OpenCL libOpenCL.so.1 PATHS ENV LD_LIBRARY_PATH ./ NO_CACHE)
    if(NOT OpenCL_LIBRARY)
      # Fall back to ld.so.conf-registered locations (e.g. vendor ICD loaders
      # not on LD_LIBRARY_PATH nor CMake's default paths). Issue #542.
      execute_process(COMMAND ldconfig -p OUTPUT_VARIABLE _ldconfig_out ERROR_QUIET)
      string(REGEX MATCH "libOpenCL\\.so\\.1[^\n]* => ([^\n]+)" _unused "${_ldconfig_out}")
      if(CMAKE_MATCH_1)
        string(STRIP "${CMAKE_MATCH_1}" OpenCL_LIBRARY)
        message(STATUS "Found libOpenCL via ldconfig: ${OpenCL_LIBRARY}")
      endif()
    endif()
  endif()
endif()

if(OpenCL_LIBRARY)
  get_filename_component(OpenCL_DIR ${OpenCL_LIBRARY} DIRECTORY CACHE)
  message(STATUS "Setting OpenCL_DIR to ${OpenCL_DIR}")
else()
  message(STATUS "OpenCL not found")
endif()

if(NOT DEFINED LevelZero_LIBRARY)
  message(STATUS "LevelZero_LIBRARY was not set. Searching for ze_loader.so in LD_LIBRARY_PATH")
  find_library(LevelZero_LIBRARY NAMES ze_loader PATHS ENV LD_LIBRARY_PATH NO_CACHE)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/tools/spirv-extractor)

if(LevelZero_LIBRARY)
  get_filename_component(LevelZeroLib_DIR ${LevelZero_LIBRARY} DIRECTORY CACHE)
  # Check if the library is in the system path
  if("${LevelZeroLib_DIR}" STREQUAL "/usr/lib/x86_64-linux-gnu")
    set(LevelZeroInclude_DIR "/usr/include/level_zero")
  else()
    # get the path to the LevelZero directory
    set(LevelZeroInclude_DIR "${LevelZeroLib_DIR}/../include/level_zero")
  endif()

  message(STATUS "Setting LevelZeroInclude_DIR to ${LevelZeroInclude_DIR}")
  message(STATUS "Setting LevelZeroLib_DIR to ${LevelZeroLib_DIR}")

  # make sure that ze_api.h exists in LevelZeroInclude_DIR
  if(NOT EXISTS "${LevelZeroInclude_DIR}/ze_api.h")
    message(FATAL_ERROR "ze_api.h was not found in ${LevelZeroInclude_DIR}")
  endif()

  # Re-enable this check once more deployments reach 1.6
  # # grep ze_api.h for @version and make sure it's at least 1.6
  # execute_process(COMMAND grep "@version" "${LevelZeroInclude_DIR}/ze_api.h" OUTPUT_VARIABLE ZE_API_VERSION)
  # string(REGEX MATCHALL "[0-9]+" ZE_API_VERSION "${ZE_API_VERSION}")
  # list(GET ZE_API_VERSION 0 ZE_API_MAJOR)
  # list(GET ZE_API_VERSION 1 ZE_API_MINOR)
  # if(ZE_API_MAJOR LESS 1 OR (ZE_API_MAJOR EQUAL 1 AND ZE_API_MINOR LESS 6))
  #   message(FATAL_ERROR "LevelZero version must be at least 1.6")
  # else()
  #   message(STATUS "LevelZero version: ${ZE_API_MAJOR}.${ZE_API_MINOR}")
  # endif()
  
else()
  message(STATUS "Level Zero not found")
endif()

message(STATUS "OpenCL_LIBRARY: ${OpenCL_LIBRARY}")
message(STATUS "LevelZero_LIBRARY: ${LevelZero_LIBRARY}")

option(CHIP_USE_NATIVE_VULKAN_SPIRV
  "Compile HIP kernels to Vulkan SPIR-V (spirv64-unknown-chipstar-shadervulkan) \
and build the native Vulkan backend. Requires LLVM 24+."
  OFF)
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  find_package(Vulkan 1.3 REQUIRED)
  message(STATUS "Vulkan_LIBRARY: ${Vulkan_LIBRARY}")
endif()

if(NOT OpenCL_LIBRARY AND NOT LevelZero_LIBRARY AND NOT Vulkan_FOUND)
  message(FATAL_ERROR "At least one of OpenCL,Level0,Vulkan libraries must be available")
endif()

set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)
set(PTHREAD_LIBRARY Threads::Threads)

include(CheckIncludeFileCXX)
check_include_file_cxx("filesystem" HAS_FILESYSTEM)

if(NOT HAS_FILESYSTEM)
  check_include_file_cxx("experimental/filesystem" HAS_EXPERIMENTAL_FILESYSTEM)
endif()

if(NOT HAS_FILESYSTEM AND NOT HAS_EXPERIMENTAL_FILESYSTEM)
  message(FATAL_ERROR "<filesystem> was not found.")
endif()

# chipStar CMAKE DEPENDENCIES
# =============================================================================

# =============================================================================
# chipStar CMAKE VARIABLBLES/OPTIONS
set(CHIP_SRC
  src/spirv.cc
  src/spirv_hiprtc.cc
  src/CHIPDriver.cc
  src/CHIPBackend.cc
  src/SPVRegister.cc
  src/CHIPGraph.cc
  src/CHIPBindings.cc
  src/logging.cc
  src/Utils.cc
  src/ModuleCache.cc
  src/SPIRVFuncInfo.cc
)

if(OpenCL_LIBRARY)
  list(APPEND CHIP_SRC
    src/backend/OpenCL/CHIPBackendOpenCL.cc
    src/backend/OpenCL/MemoryManager.cc)
endif()

if(LevelZero_LIBRARY)
  list(APPEND CHIP_SRC
    src/backend/Level0/CHIPBackendLevel0.cc)
endif()

if(Vulkan_FOUND)
  list(APPEND CHIP_SRC
    src/SPVReflection.cc
    src/backend/Vulkan/CHIPBackendVulkan.cc)
endif()

set(CHIP_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE INTERNAL "chipStar source directory")

list(APPEND CHIP_SPV_DEFINITIONS "")

# used by hipcc/hipconfig
set(HIP_COMPILER "clang" CACHE STRING "chipStar compiler")
set(HIP_RUNTIME "spirv" CACHE STRING "chipStar runtime")
set(HIP_PLATFORM "spirv" CACHE STRING "chipStar platform")
set(HIP_ARCH "spirv" CACHE STRING "chipStar architecture")
get_filename_component(HIP_CLANG_PATH ${CMAKE_CXX_COMPILER} DIRECTORY)
get_filename_component(HIP_CLANG_PATH "${HIP_CLANG_PATH}../" DIRECTORY CACHE)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "The C++ standard to use.")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# INSTALL DIRECTORY VARIABLES
# Relative to the install prefix so `cmake --install --prefix` and DESTDIR apply.
set(BIN_INSTALL_DIR bin)
set(LIB_INSTALL_DIR lib)
set(INCLUDE_INSTALL_DIR include)
set(SHARE_INSTALL_DIR share)
set(CONFIG_PACKAGE_INSTALL_DIR ${LIB_INSTALL_DIR}/cmake/hip)
set(CONFIG_LANG_PACKAGE_INSTALL_DIR ${LIB_INSTALL_DIR}/cmake/hip-lang)

set(HAVE_CLANG_NEW_OFFLOAD_DRIVER OFF)
if(LLVM_VERSION_MAJOR GREATER_EQUAL 23)
  # LLVM-22: The new offload driver exists on this version but HIPSPV
  # toolchain doesn't support it.
  #
  # LLVM-23: HIPSPV toolchain supports the new offload driver. The new
  # offload driver is enabled by default. To disable it
  # --no-offload-new-driver needs to be issued in HIP compilation and
  # link steps.
  #
  # LLVM-23+: the old offload driver may be removed.
  set(HAVE_CLANG_NEW_OFFLOAD_DRIVER ON)
endif()

include(CMakeDependentOption)

# HIP options
option(STANDALONE_TESTS "Create a separate executable for each test instead of combining tests into a shared lib by category" ON)

# chipStar options
option(CHIP_ERROR_IF_NOT_IMPLEMENTED "Some HIP functionality is not yet implemented in chipStar. If such a function is called, throw hipErrorNotSupported" ON)
option(CHIP_VERBOSE "Verbose compilation" OFF)
option(CHIP_BUILD_SHARED_LIBS "Build chipStar as a shared library" ON)
option(CHIP_BUILD_DOCS "Build doxygen documentation" OFF)
option(CHIP_LLVM_USE_INTERGRATED_SPIRV "Use LLVM's intergrated SPIR-V backend for emitting device binary instead of SPIR-V translator. Auto-detected from LLVM targets when LLVM >= 22." OFF)
option(CHIP_ATOMICS_CACHE_BYPASS_WORKAROUND "Lower volatile global accesses to relaxed device-scope atomics instead of SPV_INTEL_cache_controls decorations. The decorations are the better lowering (they bypass only the core-private cache and need no atomic capability on the allocation), but a module carrying OpCapability CacheControlsINTEL is rejected by a consumer that does not support it: rusticl fails clBuildProgram with -11 spirv_to_nir failed. Enable this when building for such a target." OFF)
option(CHIP_FP64_EMU_SHUFFLE_WORKAROUND "Shuffle doubles as long, for Intel GPUs that run IGC fp64 emulation, where a double add of a sub-group shuffle hangs (CHIP-SPV/chipStar#2106)." OFF)

option(CHIP_KEEP_KERNEL_DEBUG_INFO "Keep device debug info in kernels. No SPIR-V producer emits debug info that validates, and only IGC on Intel Data Center GPU Max tolerates it, so this is off by default and should only be enabled for that device." OFF)
option(CHIP_SET_RPATH "Add CMAKE_INSTALL_PREFIX/lib to the RPATH for chipStar executables" ON)
option(CHIP_SET_RPATH_OCL "Add OpenCL_DIR to the RPATH for chipStar executables" ON)
option(CHIP_SET_RPATH_L0 "Add LevelZeroLib_DIR to the RPATH for chipStar executables" ON)
option(CHIP_ENABLE_UNCOMPILABLE_TESTS "Enable tests which are known to not compile" OFF)
option(CHIP_BUILD_TESTS "Enable build_tests target" ON)
option(CHIP_BUILD_SAMPLES "Build samples" ON)
option(CHIP_USE_EXTERNAL_HIP_TESTS "Use Catch2 tests from the hip-tests submodule" ON)
option(CHIP_FETCH_BOOST "Download the Boost headers hip-tests needs instead of using a system Boost" ON)
option(CHIP_USE_INTEL_USM "When enabled, cl_intel_unified_shared_memory extension, when available, will be used for HIP allocations in the OpenCL backend" ON)
option(CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS "Enable device-side features that emit program-scope \
CrossWorkgroup globals: dynamic memory allocation (malloc/free, via __chipspv_device_heap) and \
clock()/clock64()/wall_clock() (via __chip_clk_counter). Some OpenCL drivers (e.g. rusticl/radeonsi) \
cannot consume program-scope globals; disable this to omit them, at the cost of device-side malloc/free \
(unavailable) and clock* (return 0). See issue #1279." ON)
option(CATCH2_DISCOVER_TESTS_COMPILE_TIME "Discover the tests at compile time" ON)
option(CHIP_SKIP_TESTS_WITH_DOUBLES "Skip tests where kernels use doubles." OFF)

# This mitigation might be necessary on some systems with an older runtime. 
# This mitigation makes memory resident (disable swapping) on the GPU
# This has a significant impact on the cost of a GPU malloc 
# If your application does a lot of small allocations, it might be slow
# https://github.com/CHIP-SPV/chipStar/issues/458 https://github.com/intel/compute-runtime/issues/631
option(CHIP_L0_MAKE_MEM_RESIDENT "First-touch workaround for Level Zero." OFF)
set(CHIP_DEFAULT_JIT_FLAGS "-cl-kernel-arg-info -cl-std=CL3.0")

# This mitigation might be necessary for PVC on Aurora (https://github.com/argonne-lcf/AuroraBugTracking/issues/124)
option(CHIP_LZ_API_QUERY_QUEUE_EMPTY "This uses zeCommandListHostSynchronize(CmdList, 0) to query if CmdList is empty instead of using a boolean." OFF)

option(CHIP_PROFILE_TESTS "Attach iprof to each test under ctest" OFF)
if (CHIP_PROFILE_TESTS)
  set(HIP_PROFILE_TESTS_COMMAND "iprof" "-m" "full" "--")
  else()
  set(HIP_PROFILE_TESTS_COMMAND "")
endif()


option(OCML_BASIC_ROUNDED_OPERATIONS "Use OCML implementations for devicelib functions with explicit rounding mode such as __dadd_rd. Otherwise, rounding mode will be ignored" OFF)

# (old) ARM Mali GPU driver is known to fail to process valid SPIR-V
# modules with NoRwrite and NoReadWrite parameter attributes. Enabling
# this option will strip the such attributes.
option(CHIP_MALI_GPU_WORKAROUNDS "Apply work-arounds for avoiding SPIR-V \
consumption issues in ARM Mali GPU driver." OFF)

cmake_dependent_option(
  USE_NEW_OFFLOAD_DRIVER "Use Clang's new offload driver."
  ON HAVE_CLANG_NEW_OFFLOAD_DRIVER OFF)

if(CHIP_EXT_FLOAT_ATOMICS)
  message(DEPRECATION "-DCHIP_EXT_FLOAT_ATOMICS is no longer effective.")
endif()

# Warpsize would optimally be a device-specific, queried and made
# effective at runtime. However, we need to fix the warpsize since SPIR-Vs need
# to be portable across multiple devices. It should be more portable to
# fix it to 32 instead of 64, with a trade-off of potential underutilization
# with GPUs with 64 wide warps.
# The ARM Mali GPU has 8-wide subgroups and cannot honor a fixed 32-wide
# subgroup size (it rejects the SubgroupDispatch capability, see
# CHIP_MALI_GPU_WORKAROUNDS), so default the warp size to 8 for Mali builds.
if(CHIP_MALI_GPU_WORKAROUNDS)
  set(_CHIP_DEFAULT_WARP_SIZE 8)
else()
  set(_CHIP_DEFAULT_WARP_SIZE 32)
endif()
set(DEFAULT_WARP_SIZE ${_CHIP_DEFAULT_WARP_SIZE} CACHE STRING "The warp size to use.")

# Set the default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "The build type to use Debug, Release, RelWithDebInfo, MinRelSize" FORCE)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

set(CHIP_SPV_DEFAULT_INSTALL_DIR "${CMAKE_SOURCE_DIR}/install" CACHE PATH "The installation directory for chipStar")
set(HIP_ENABLE_SPIRV "-D__HIP_PLATFORM_SPIRV__=" CACHE INTERNAL "Compiler difinition which enables SPIR-V defines")

# FOR EXTERNAL USE
set(HIP_OFFLOAD_COMPILE_OPTIONS "" CACHE STRING "space separated list of compiler flags needed for generating offload code")
set(HIP_OFFLOAD_LINK_OPTIONS "" CACHE STRING "space separated list of compiler flags needed for linking binaries with GPU offload")

# chipStar CMAKE VARIABLBLES/OPTIONS
# =============================================================================

# =============================================================================
# chipStar CMAKE OPTIONS PARSING


set(DISABLE_OPAQUE_PTRS_OPT "")

if(NOT CLANG_VERSION_LESS_15 AND CLANG_VERSION_LESS_16)
  # LLVM 15 switches to opaque pointer mode by default which
  # llvm-spirv currently does not support. Switch the mode off.
  #
  # NOTE: https://reviews.llvm.org/D130766 will disable the mode off
  # for SPIR-V targets but the patch has not yet landed on the
  # LLVM 15 branch.
  #
  # For LLVM 16+ we swtich to use opaque pointers.
  #
  # NOTE: Bitcode library must be compiled with the same opaque
  # pointer setting.
  set(DISABLE_OPAQUE_PTRS_OPT -Xclang -no-opaque-pointers)
endif()

set(SPIRV_EMITTER_OPTS "")
if(CHIP_LLVM_USE_INTERGRATED_SPIRV)
  set(SPIRV_EMITTER_OPTS "-fintegrated-objemitter")
endif()
# The translator variant's flag is defined next to the OFFLOAD_TRIPLE
# definition below: it needs the triple for its -Xoffload-compiler prefix
# and, unlike this one, it may only reach non-RDC compilations.

if(CHIP_VERBOSE)
  set(CMAKE_VERBOSE_MAKEFILE ON)
  add_compile_options("-v")
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" uppercase_CMAKE_BUILD_TYPE)
if(uppercase_CMAKE_BUILD_TYPE STREQUAL "DEBUG")
  set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "The build type to use Debug, Release, RelWithDebInfo, MinRelSize" FORCE)
elseif(uppercase_CMAKE_BUILD_TYPE STREQUAL "RELEASE")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "The build type to use Debug, Release, RelWithDebInfo, MinRelSize" FORCE)
elseif(uppercase_CMAKE_BUILD_TYPE STREQUAL "RELEASEWITHDEBINFO")
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "The build type to use Debug, Release, RelWithDebInfo, MinRelSize" FORCE)
elseif(uppercase_CMAKE_BUILD_TYPE STREQUAL "MINRELSIZE")
  set(CMAKE_BUILD_TYPE "MinRelSize" CACHE STRING "The build type to use Debug, Release, RelWithDebInfo, MinRelSize" FORCE)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_options(-Wall)
  set(SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_TRACE)
else()
  set(SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_INFO)
endif()

if(CHIP_BUILD_SHARED_LIBS)
  message(STATUS "Buiding chipStar as a shared library")
  add_library(CHIP SHARED ${CHIP_SRC})
else()
  message(STATUS "Buiding chipStar as a static library")
  add_library(CHIP STATIC ${CHIP_SRC})
endif()

# Check if the compiler supports F16C
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|i[3-6]86)$")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mf16c" COMPILER_SUPPORTS_F16C)
    if(COMPILER_SUPPORTS_F16C) 
      add_compile_options(-mf16c) 
    endif()
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT SUPPORTS_IPO OUTPUT IPO_ERROR)
message(STATUS "Interprocedural optimizations (IPO): ${SUPPORTS_IPO}.")
if(SUPPORTS_IPO)
  # A static libCHIP.a would hold bitcode that consumers link without LTO.
  set_property(TARGET CHIP PROPERTY INTERPROCEDURAL_OPTIMIZATION ${CHIP_BUILD_SHARED_LIBS})
else()
  message(NOTICE "To enable IPO with clang you may need to re-configure \
  LLVM/Clang with -DLLVM_BINUTILS_INCDIR for locating plugin-api.h from \
  binutils-dev package. You may use scripts/configure_llvm.sh to compile a LLVM \
  with binutils-dev support.")
endif()

set(CHIP_INTERFACE_LIBS ${PTHREAD_LIBRARY})

if(OpenCL_LIBRARY)
  set(HAVE_OPENCL 1)
  list(PREPEND CHIP_INTERFACE_LIBS ${OpenCL_LIBRARY})
endif()

if(LevelZero_LIBRARY)
  set(HAVE_LEVEL0 1)
  list(PREPEND CHIP_INTERFACE_LIBS ${LevelZero_LIBRARY})
endif()

if(Vulkan_FOUND)
  set(HAVE_VULKAN 1)
  list(PREPEND CHIP_INTERFACE_LIBS Vulkan::Vulkan)
endif()

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${CHIP_SPV_DEFAULT_INSTALL_DIR}" CACHE PATH "Install path prefix")
endif()

message(STATUS "chipStar will be installed to: ${CMAKE_INSTALL_PREFIX}")

if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  if(LLVM_VERSION_MAJOR LESS 24)
    message(FATAL_ERROR "CHIP_USE_NATIVE_VULKAN_SPIRV requires LLVM 24+")
  endif()
  set(OFFLOAD_TRIPLE spirv64-unknown-chipstar-shadervulkan)
elseif(LLVM_VERSION_MAJOR GREATER_EQUAL 23)
  # On LLVM-23+ the emitted SPIR-V version can be controlled with the
  # subarch string (v#.#). The "chipstar" OS component sets allowed
  # SPIR-V extensions tailored for chipStar; both variants use it, since
  # a plain spirv64 triple would select the generic SPIRV toolchain,
  # whose in-tree backend emission rejects chipStar's printf lowering
  # (SPV_EXT_relaxed_printf_string_address_space is not in its allow
  # list) and whose device link runs spirv-link.
  #
  # v1.3: Arm Mali's clLinkProgram is broken, so shuffles cannot come
  # from a runtime-linked rtdevlib module and are inlined into user
  # kernels instead. An inlined shuffle is a GroupNonUniform* op whose
  # capability is SPIR-V 1.3, so shuffle-using modules genuinely require
  # a 1.3 stamp; the versioned triple applies it to every module, which
  # over-stamps shuffle-free ones. All targeted runtimes accept 1.3
  # headers (LLVM 22's unversioned triple shipped them all along, and
  # Intel NEO and Mali were verified by direct clCreateProgramWithIL
  # probe).
  set(OFFLOAD_TRIPLE spirv64v1.3-unknown-chipstar)
else()
  set(OFFLOAD_TRIPLE spirv64)
endif()

# Translator selection is emitted twice because SPIR-V is produced in a
# different job depending on the mode: at compile time without -fgpu-rdc
# (NONRDC_EMITTER_OPTS) and inside clang-linker-wrapper at link time with
# -fgpu-rdc (RDC_EMITTER_SUPPLEMENT). An RDC compile has no device codegen
# job at all, so a single always-on flag would sit unclaimed there and
# clang reports it as an unused argument.
set(RDC_EMITTER_SUPPLEMENT "")
set(NONRDC_EMITTER_OPTS "")
if(LLVM_VERSION_MAJOR GREATER_EQUAL 23 AND NOT CHIP_LLVM_USE_INTERGRATED_SPIRV
   AND NOT CHIP_USE_NATIVE_VULKAN_SPIRV)
  # Select the llvm-spirv translator in the HIPSPV toolchain. The flag must
  # travel via -Xoffload-compiler: passed plainly in -xhip offload mode the
  # driver validates it against the host toolchain, which rejects it, and
  # -Xarch_device silently drops it before the device link.
  set(NONRDC_EMITTER_OPTS
    -Xoffload-compiler-${OFFLOAD_TRIPLE} -fno-integrated-objemitter)
  set(RDC_EMITTER_SUPPLEMENT
    " -Xoffload-compiler-${OFFLOAD_TRIPLE} -fno-integrated-objemitter")
endif()
string(REPLACE ";" " " NONRDC_EMITTER_OPTS_STR "${NONRDC_EMITTER_OPTS}")

# =============================================================================
# chipStar BINARIES & TESTS
# The cache-control lowering needs SPV_INTEL_cache_controls in the extension
# allow list the HIPSPV toolchain hands the SPIR-V producer. Only the
# llvm-patches/llvm-23 series adds it, and without it every decorated access
# fails to translate ("RequiresExtension: SPV_INTEL_cache_controls", clang
# exit 18), so fall back to the atomic lowering rather than produce a compiler
# that cannot build a volatile access.
#
# Ask the driver rather than inspecting its binaries: -### prints the very
# device-compilation command chipStar will run, including the extension list,
# so this tests the configured toolchain's actual behavior. Both flags matter:
# --offload-device-only because LLVM 23's offload driver otherwise defers the
# SPIR-V step to clang-linker-wrapper and prints no extension list at all, and
# the versioned OFFLOAD_TRIPLE because the HIPSPV allow list is only selected
# for it; a plain spirv64 triple takes an upstream path that passes +all and
# would answer a different question. Re-probed on every configure, so pointing
# an existing build directory at a different toolchain re-decides instead of
# keeping the first answer.
#
# The probe writes its own internal variable and never the user's option, so
# there is no value in the cache that the user did not put there and a later
# -DCHIP_ATOMICS_CACHE_BYPASS_WORKAROUND=ON is honoured on the configure that
# passes it.
set(_cc_probe_src "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/chip_cache_controls_probe.hip")
file(WRITE "${_cc_probe_src}" "__attribute__((device)) void chipCacheControlsProbe(void) {}\n")
execute_process(
  COMMAND ${CMAKE_CXX_COMPILER} "-###" -x hip -nogpulib -nogpuinc -c
          --offload-device-only --offload=${OFFLOAD_TRIPLE} ${SPIRV_EMITTER_OPTS}
          "${_cc_probe_src}"
  OUTPUT_VARIABLE _cc_out ERROR_VARIABLE _cc_err RESULT_VARIABLE _cc_rc)
set(_cc_cmds "${_cc_out}${_cc_err}")
# Either the extension is listed for the producer, or the list is unrestricted.
if(_cc_cmds MATCHES "spirv-ext=[^ \"]*(\\+all|\\+SPV_INTEL_cache_controls)")
  set(_cc_supported ON)
else()
  set(_cc_supported OFF)
endif()
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  # Vulkan SPIR-V has no extension list and no cache controls.
  set(_cc_supported OFF)
elseif(NOT _cc_cmds MATCHES "spirv-ext=")
  # No extension list at all means the probe did not reach a device
  # compilation, so its answer says nothing about the toolchain.
  message(WARNING "Could not read an extension list from ${CMAKE_CXX_COMPILER} "
                  "(exit ${_cc_rc}); assuming SPV_INTEL_cache_controls is unavailable")
  set(_cc_supported OFF)
endif()
set(CHIP_CACHE_CONTROLS_SUPPORTED ${_cc_supported} CACHE INTERNAL
    "the configured toolchain's HIPSPV extension list carries SPV_INTEL_cache_controls")

# The single variable every consumer of the choice reads.
if(CHIP_ATOMICS_CACHE_BYPASS_WORKAROUND OR NOT CHIP_CACHE_CONTROLS_SUPPORTED)
  set(CHIP_VOLATILE_LOWERING_ATOMIC ON)
  if(CHIP_ATOMICS_CACHE_BYPASS_WORKAROUND)
    message(STATUS "CHIP_ATOMICS_CACHE_BYPASS_WORKAROUND=ON was requested: "
                   "volatile accesses lower to relaxed device-scope atomics")
  else()
    message(STATUS "SPV_INTEL_cache_controls is not in this toolchain's HIPSPV "
                   "extension list: volatile accesses lower to relaxed "
                   "device-scope atomics instead")
  endif()
else()
  set(CHIP_VOLATILE_LOWERING_ATOMIC OFF)
  message(STATUS "SPV_INTEL_cache_controls available: volatile accesses lower "
                 "to cache-control decorations")
endif()

# HipVerify validates with the producer the probe shows: clang -cc1 with the
# probe's extension list when clang's in-tree backend emits the SPIR-V.
if(CHIP_LLVM_USE_INTERGRATED_SPIRV AND
   _cc_cmds MATCHES "\"-emit-obj\" \"-mllvm\" \"-spirv-ext=([^\"]*)\"")
  set(CHIP_HIPVERIFY_BACKEND_EXT "${CMAKE_MATCH_1}")
endif()

add_subdirectory(llvm_passes)
# Shared LLVM libraries that device code compilation loads; bitcode commands depend on them.
set(CHIP_LLVM_SHARED_LIBS)
foreach(_lib libLLVM${CMAKE_SHARED_LIBRARY_SUFFIX} libclang-cpp${CMAKE_SHARED_LIBRARY_SUFFIX})
  if(EXISTS ${LLVM_LIBRARY_DIR}/${_lib})
    file(REAL_PATH ${LLVM_LIBRARY_DIR}/${_lib} _real)
    list(APPEND CHIP_LLVM_SHARED_LIBS ${_real})
  endif()
endforeach()
unset(_lib)
unset(_real)
add_subdirectory(bitcode)

# Embed HIP device built-in implementations which are linked into users' device
# programs at runtime based on device capabilities.
target_sources(CHIP PRIVATE $<TARGET_OBJECTS:rtdevlib>)

set(HIPCC_BUILD_PATH "${CMAKE_BINARY_DIR}/bin")
set(HIPCC_SPIRV_TRIPLE ${OFFLOAD_TRIPLE})
add_subdirectory(HIPCC)

# Override stale version set by HIPCC subdirectory with values from HIP/VERSION
file(STRINGS "${CMAKE_SOURCE_DIR}/HIP/VERSION" _hip_version_lines)
foreach(_line ${_hip_version_lines})
  if(_line MATCHES "^([0-9]+)$")
    if(NOT DEFINED _hip_ver_major)
      set(_hip_ver_major "${CMAKE_MATCH_1}")
    elseif(NOT DEFINED _hip_ver_minor)
      set(_hip_ver_minor "${CMAKE_MATCH_1}")
    elseif(NOT DEFINED _hip_ver_patch)
      set(_hip_ver_patch "${CMAKE_MATCH_1}")
    endif()
  endif()
endforeach()
set(HIP_VERSION_MAJOR "${_hip_ver_major}")
set(HIP_VERSION_MINOR "${_hip_ver_minor}")
set(HIP_VERSION_PATCH "${_hip_ver_patch}")
unset(_hip_version_lines)
unset(_line)
unset(_hip_ver_major)
unset(_hip_ver_minor)
unset(_hip_ver_patch)

# Everything a HIP compile against the build tree needs from the in-tree
# toolchain: hipcc, the device bitcode library, and the pass plugin that
# clang loads from <hip-path>/lib while emitting device code.
#
# This is a utility target rather than a plain add_dependencies() on
# LLVMHipPasses because of how the Ninja generator orders object compiles.
# A dependency on a library target only orders a consumer's objects after
# that library's own objects, not after its link, so a test TU could be
# compiled, and its device link could dlopen lib/libLLVMHipSpvPasses.so,
# while the plugin was still being relinked (CHIP-SPV/chipStar#1488). A
# utility target is waited on completely, and so is every target it
# depends on.
#
# HIP objects list this stamp in their depfile, so a device library, pass
# plugin, LLVM tool, hipcc or .hipInfo change recompiles them.
set(HIP_DEVICE_TOOLCHAIN_STAMP ${CMAKE_BINARY_DIR}/hip_device_toolchain.stamp)
# LLVM executables hipcc runs to emit device code, and the shared libraries they load.
set(HIP_DEVICE_LLVM_TOOLS)
foreach(_tool clang clang++ llvm-link opt llvm-spirv-${LLVM_VERSION_MAJOR} llvm-spirv
    clang-offload-bundler llvm-objcopy llvm-offload-binary clang-linker-wrapper)
  unset(_path CACHE)
  find_program(_path ${_tool} NO_DEFAULT_PATH PATHS ${CLANG_ROOT_PATH_BIN} ENV PATH)
  if(_path)
    list(APPEND HIP_DEVICE_LLVM_TOOLS ${_path})
  endif()
endforeach()
list(APPEND HIP_DEVICE_LLVM_TOOLS ${CHIP_LLVM_SHARED_LIBS})
unset(_tool)
unset(_path CACHE)
add_custom_command(OUTPUT ${HIP_DEVICE_TOOLCHAIN_STAMP}
  COMMAND ${CMAKE_COMMAND} -E touch ${HIP_DEVICE_TOOLCHAIN_STAMP}
  DEPENDS $<TARGET_FILE:LLVMHipPasses> $<TARGET_FILE:hipcc.bin>
    ${CMAKE_BINARY_DIR}/share/.hipInfo
    ${CMAKE_BINARY_DIR}/lib/hip-device-lib/hipspv-${OFFLOAD_TRIPLE}.bc
    ${HIP_DEVICE_LLVM_TOOLS}
  VERBATIM)
add_custom_target(hip_device_toolchain DEPENDS ${HIP_DEVICE_TOOLCHAIN_STAMP})
add_dependencies(hip_device_toolchain LLVMHipPasses devicelib_bc hipcc.bin)

# The CHIP module itself needs none of this, but HIP program compilation
# does, and everything that compiles HIP code against the build tree
# links CHIP: the ordering reaches their object compiles through CHIP.
add_dependencies(CHIP hip_device_toolchain hipconfig.bin)

file(MAKE_DIRECTORY ${HIPCC_BUILD_PATH})
if(NOT EXISTS "${HIPCC_BUILD_PATH}/hipcc")
  file(CREATE_LINK hipcc.bin ${HIPCC_BUILD_PATH}/hipcc SYMBOLIC)
endif()
if(NOT EXISTS "${HIPCC_BUILD_PATH}/hipconfig")
  file(CREATE_LINK hipconfig.bin ${HIPCC_BUILD_PATH}/hipconfig SYMBOLIC)
endif()

add_subdirectory(bin)

# Find SPIRV-Tools before adding spirv-extractor subdirectory
find_package(SPIRV-Tools)
if (NOT SPIRV-Tools_FOUND)
  message(STATUS "spirv-tools not found, building...")
  include(cmake/SpirvToolsExternal.cmake)
  set(CHIP_SPIRV_VAL "${SPIRV_TOOLS_INSTALL_DIR}/bin/spirv-val")
else()
  message(STATUS "spirv-tools: ${SPIRV-Tools_FOUND}")
  if(NOT TARGET SPIRV-Tools AND TARGET SPIRV-Tools-static)
    # An ALIAS would export as -lSPIRV-Tools-static to consumers of a static CHIP.
    add_library(SPIRV-Tools INTERFACE IMPORTED)
    target_link_libraries(SPIRV-Tools INTERFACE SPIRV-Tools-static)
  endif()
  # spirv-val is not part of the SPIRV-Tools package; look beside that package.
  find_program(CHIP_SPIRV_VAL spirv-val HINTS "${SPIRV-Tools_DIR}/../../../bin")
endif()

add_subdirectory(tools/spirv-extractor)
if(OpenCL_LIBRARY)
  add_subdirectory(tools/opencl-spirv-compiler)
endif()
if (CHIP_SKIP_TESTS_WITH_DOUBLES)
  set(SKIP_DOUBLE_TESTS "${CMAKE_BINARY_DIR}/bin/spirv-extractor" "--check-for-doubles")
  else()
  set(SKIP_DOUBLE_TESTS "")
endif()

# once hipcc.bin is built, execute hipcc ./samples/hipSample.cpp
add_custom_command(
  OUTPUT ${CMAKE_BINARY_DIR}/hipInfo
  COMMAND ${HIPCC_BUILD_PATH}/hipcc ${CMAKE_SOURCE_DIR}/samples/hipInfo/hipInfo.cpp -o ${CMAKE_BINARY_DIR}/hipInfo
    -MD -MF ${CMAKE_BINARY_DIR}/hipInfo.d -MT ${CMAKE_BINARY_DIR}/hipInfo
  DEPFILE ${CMAKE_BINARY_DIR}/hipInfo.d
  DEPENDS ${CMAKE_SOURCE_DIR}/samples/hipInfo/hipInfo.cpp hipcc.bin CHIP devicelib_bc
    ${HIP_DEVICE_TOOLCHAIN_STAMP}
)

add_custom_target(hipInfoBin ALL
  DEPENDS ${CMAKE_BINARY_DIR}/hipInfo
)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/known_failures.yaml
  ${CMAKE_CURRENT_SOURCE_DIR}/scripts/manage_known_failures.py)
execute_process(
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/manage_known_failures.py
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/known_failures.yaml
    --generate ${CMAKE_BINARY_DIR}/test_lists
    --target-llvm-major-version ${LLVM_VERSION_MAJOR}
  RESULT_VARIABLE result_var
  ERROR_VARIABLE error_var
)
message("Result: ${result_var}")
# if the script fails, print the error and abort
if(NOT result_var EQUAL 0)
  message(FATAL_ERROR "manage_known_failures.py: ${error_var}")
endif()
# chipStar BINARIES & TESTS
# =============================================================================

# =============================================================================
# chipStar COMPILATION SETUP
# For building on top of HIP-COMMON
target_compile_definitions(
  CHIP PRIVATE ${HIP_ENABLE_SPIRV} ${CHIP_SPV_DEFINITIONS})

target_link_libraries(CHIP PRIVATE SPIRV-Tools)

target_link_libraries(CHIP PUBLIC ${CHIP_INTERFACE_LIBS})

if(HAS_EXPERIMENTAL_FILESYSTEM)
  target_link_libraries(CHIP PUBLIC stdc++fs)
endif()

# Previously these were set to SYSTEM which resulted in CMake picking up
# OpenCL headers from the system where the version might differ resulting in errors.
target_include_directories(CHIP
  PUBLIC
  "$<INSTALL_INTERFACE:${INCLUDE_INSTALL_DIR}>"
  "$<INSTALL_INTERFACE:${INCLUDE_INSTALL_DIR}/cuspv>"
  "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/bitcode>"
  "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/HIP/include>"
  "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include/cuspv>"
  PRIVATE
  "${CMAKE_BINARY_DIR}/include" # for chipStarConfig.hh, should be first
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_BINARY_DIR}/bitcode"
)

if(Vulkan_FOUND)
  include(FetchContent)
  FetchContent_Declare(VulkanMemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        b3cbbb43ea3a506dffe10759e205a41c27c35ae2)
  FetchContent_MakeAvailable(VulkanMemoryAllocator)
  target_include_directories(CHIP PRIVATE
    "${vulkanmemoryallocator_SOURCE_DIR}/include")
endif()

# For cucc tool which uses HIP_PATH for locating headers.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include")
if(NOT EXISTS "${CMAKE_BINARY_DIR}/include/cuspv")
  file(CREATE_LINK "${CMAKE_SOURCE_DIR}/include/cuspv"
    ${CMAKE_BINARY_DIR}/include/cuspv SYMBOLIC)
endif()

# =============================================================================
# HIP OFFLOAD FLAGS
set(HIP_OFFLOAD_COMPILE_ONLY_OPTIONS_
  --offload=${OFFLOAD_TRIPLE} ${SPIRV_EMITTER_OPTS} ${DISABLE_OPAQUE_PTRS_OPT}
  # By default RocmInstallationDetector::AddHIPIncludeArgs in the
  # HIP-Clang inserts include wrapper headers which cause compile
  # errors when compiling HIP sources for SPIR-V target.  This flag
  # excludes the wrappers.
  -nohipwrapperinc)
if(CHIP_USE_NATIVE_VULKAN_SPIRV)
  # Vulkan has no double transcendentals: keep libm calls, which the device
  # library implements, instead of LLVM math intrinsics.
  list(APPEND HIP_OFFLOAD_COMPILE_ONLY_OPTIONS_ -fmath-errno)
  # WORKAROUND(CHIP-SPV/chipStar#2510, no Mesa report): keep int loop counters
  # 32-bit; ANV miscomputes a widened 64-bit one masked back to 32 bits.
  list(APPEND HIP_OFFLOAD_COMPILE_ONLY_OPTIONS_
    -Xarch_device -mllvm=-indvars-widen-indvars=false)
endif()

if(LLVM_VERSION_MAJOR GREATER_EQUAL 23 AND NOT USE_NEW_OFFLOAD_DRIVER)
  list(APPEND HIP_OFFLOAD_COMPILE_ONLY_OPTIONS_ --no-offload-new-driver)
endif()

# Include a header for applying fixups before any user or system includes.
set(HIP_FIXUPS_HEADER_BUILD
  -include ${CMAKE_SOURCE_DIR}/include/hip/spirv_fixups.h)
set(HIP_FIXUPS_HEADER_INSTALL
  -include $<INSTALL_PREFIX>/include/hip/spirv_fixups.h)

# Flags needed additionally for linking phase with -fgpu-rdc.
#
# --hip-path is also needed in RDC linking stage but on purpose it is
# not added to HIP_RDC_SUPPLEMENT_LINK_FLAGS_ (different option value
# is needed for build and installation). The option is used to
# implicitly load and run chipStar's LLVM passes during this stage.
#
# On the new offload driver, the --hip-path needs to be wrapped in
# -Xoffload-compiler-${OFFLOAD_TRIPLE}.
if(USE_NEW_OFFLOAD_DRIVER)
  # Extract device code from static libraries even when no object of the link has any.
  set(HIP_RDC_SUPPLEMENT_LINK_FLAGS_ --offload-link -Wl,--should-extract=generic)
else()
  set(HIP_RDC_SUPPLEMENT_LINK_FLAGS_
    # Infors clang the type of the code object inputs (which are different than
    # in regular host C/C++ linking).
    --hip-link
    # Required for selecting HIPSPV toolchain instead of AMD's one in clang.
    --offload=${OFFLOAD_TRIPLE})

  if(LLVM_VERSION_MAJOR GREATER_EQUAL 23)
    list(APPEND HIP_RDC_SUPPLEMENT_LINK_FLAGS_ --no-offload-new-driver)
  endif()
endif()

if (NOT CLANG_VERSION_LESS_15)
  list(APPEND HIP_RDC_SUPPLEMENT_LINK_FLAGS_
    -no-hip-rt) # Clang 15+: Prevents linking amdhip64 library.
endif()

# Keep hipcc on the CMake toolchain target; otherwise use the compiler default.
set(HOST_ARCH "")
if(CMAKE_CXX_COMPILER_TARGET)
  set(HOST_ARCH "--target=${CMAKE_CXX_COMPILER_TARGET}")
endif()

# Sysroot options given on the command line reach the build tree only; the
# installed files must not carry a path that exists on the build host alone.
# STRIP first: the split below is on spaces, so edge tabs and newlines would
# otherwise end up inside an argument.
string(STRIP "${HIP_SYSROOT_OPTIONS}" CHIP_BUILD_SYSROOT_OPTIONS_)
string(REPLACE " " ";" CHIP_BUILD_SYSROOT_OPTIONS_ "${CHIP_BUILD_SYSROOT_OPTIONS_}")
string(STRIP "${HIP_SYSROOT_LINK_OPTIONS}" CHIP_BUILD_SYSROOT_LINK_OPTIONS_)
string(REPLACE " " ";" CHIP_BUILD_SYSROOT_LINK_OPTIONS_ "${CHIP_BUILD_SYSROOT_LINK_OPTIONS_}")

# On macOS, pass the sysroot only to host compilation (-Xarch_host).
# The spirv64 device compilation cannot use the macOS SDK sysroot because
# TargetConditionals.h uses __is_target_arch which fails for spirv64.
# Instead, provide just the C++ stdlib headers to the device via -isystem.
set(HIP_SYSROOT_OPTIONS "")
set(HIP_SYSROOT_LINK_OPTIONS "")
if(APPLE)
  if(NOT CMAKE_OSX_SYSROOT)
    execute_process(COMMAND xcrun --show-sdk-path
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE CMAKE_OSX_SYSROOT
      RESULT_VARIABLE XCRUN_RESULT)
    if(NOT XCRUN_RESULT EQUAL 0)
      set(CMAKE_OSX_SYSROOT "")
    endif()
  endif()
  if(CMAKE_OSX_SYSROOT)
    # The macOS SDK TargetConditionals.h uses __is_target_arch() which fails
    # for the spirv64 target. Provide a stub override for device compilation.
    set(HIP_SYSROOT_OPTIONS
      "--sysroot=${CMAKE_OSX_SYSROOT}"
      "-Xarch_device;-I${CMAKE_SOURCE_DIR}/include/hip/devicelib/macOS")
    set(HIP_SYSROOT_LINK_OPTIONS "--sysroot=${CMAKE_OSX_SYSROOT}")
  endif()
endif()

set(HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL_
  ${HIP_ENABLE_SPIRV}
  ${HIP_OFFLOAD_COMPILE_ONLY_OPTIONS_}
  --hip-path=$<INSTALL_PREFIX>
  ${HOST_ARCH}
  ${HIP_SYSROOT_OPTIONS}
  ${HIP_FIXUPS_HEADER_INSTALL})

set(HIP_OFFLOAD_COMPILE_OPTIONS_BUILD_
  ${HIP_ENABLE_SPIRV}
  ${HIP_OFFLOAD_COMPILE_ONLY_OPTIONS_}
  --hip-path=${CMAKE_BINARY_DIR}
  ${HOST_ARCH}
  ${HIP_SYSROOT_OPTIONS}
  ${CHIP_BUILD_SYSROOT_OPTIONS_}
  ${HIP_FIXUPS_HEADER_BUILD}
  -I${CMAKE_SOURCE_DIR}/include
  -I${CMAKE_SOURCE_DIR}/HIP/include
  -I${CMAKE_BINARY_DIR}/include)

# HIP applications need to link against libCHIP.so; add it to rpath
#
# -no-hip-rt: Prevents linking amdhip64 library implicitly when doing
#             combined compile and link or when the --hip-link is
#             present at the link step.
#
# ocml_host_math_funcs is a host-only static library; pass it via -Wl, so
# clang's static-device-library handling does not unbundle it into empty
# device bitcode during -fgpu-rdc links (spurious "different data layouts"
# warnings from llvm-link, see issue #525).
list(APPEND HIP_OFFLOAD_LINK_OPTIONS_INSTALL_
  ${HOST_ARCH}
  ${HIP_SYSROOT_LINK_OPTIONS}
  "-L$<INSTALL_PREFIX>/lib" "-lCHIP" "-no-hip-rt -Wl,-locml_host_math_funcs")
list(APPEND HIP_OFFLOAD_LINK_OPTIONS_BUILD_
  ${HOST_ARCH}
  ${HIP_SYSROOT_LINK_OPTIONS}
  ${CHIP_BUILD_SYSROOT_LINK_OPTIONS_}
  "-L${CMAKE_BINARY_DIR}" "-lCHIP" "-no-hip-rt -Wl,-locml_host_math_funcs")

if(NOT CHIP_BUILD_SHARED_LIBS)
  # libCHIP.a has no link dependencies of its own; hipcc must link them after it.
  # -Wl, stops clang compiling a *.so under -xhip or unbundling an archive under -fgpu-rdc,
  # which includes libCHIP.a itself.
  list(TRANSFORM HIP_OFFLOAD_LINK_OPTIONS_INSTALL_ REPLACE "^-lCHIP$" "-Wl,-lCHIP")
  list(TRANSFORM HIP_OFFLOAD_LINK_OPTIONS_BUILD_ REPLACE "^-lCHIP$" "-Wl,-lCHIP")
  set(_chip_static_deps -Wl,-lSPIRV-Tools -pthread)
  foreach(_lib OpenCL_LIBRARY LevelZero_LIBRARY Vulkan_LIBRARY)
    if(${_lib})
      list(APPEND _chip_static_deps -Wl,${${_lib}})
    endif()
  endforeach()
  if(HAS_EXPERIMENTAL_FILESYSTEM)
    list(APPEND _chip_static_deps -Wl,-lstdc++fs)
  endif()
  if(OpenCL_LIBRARY AND CHIP_SET_RPATH_OCL)
    list(APPEND _chip_static_deps -Wl,-rpath,${OpenCL_DIR})
  endif()
  if(LevelZero_LIBRARY AND CHIP_SET_RPATH_L0)
    list(APPEND _chip_static_deps -Wl,-rpath,${LevelZeroLib_DIR})
  endif()
  if(SPIRV-Tools_FOUND) # the package lives in <libdir>/cmake/SPIRV-Tools
    get_filename_component(_spirv_lib_dir "${SPIRV-Tools_DIR}/../.." ABSOLUTE)
    list(APPEND _chip_static_deps -L${_spirv_lib_dir} -Wl,-rpath,${_spirv_lib_dir})
    target_link_directories(CHIP INTERFACE ${_spirv_lib_dir})
    target_link_options(CHIP INTERFACE -Wl,-rpath,${_spirv_lib_dir})
  else() # built from source: only its archive is needed
    list(APPEND HIP_OFFLOAD_LINK_OPTIONS_BUILD_ -L${SPIRV_TOOLS_INSTALL_DIR}/lib)
    install(FILES $<TARGET_FILE:SPIRV-Tools> DESTINATION ${CMAKE_INSTALL_LIBDIR})
    target_link_directories(CHIP INTERFACE $<INSTALL_INTERFACE:${CMAKE_INSTALL_LIBDIR}>)
  endif()
  list(APPEND HIP_OFFLOAD_LINK_OPTIONS_INSTALL_ ${_chip_static_deps})
  list(APPEND HIP_OFFLOAD_LINK_OPTIONS_BUILD_ ${_chip_static_deps})
endif()

if(OpenCL_LIBRARY)
  if(CHIP_SET_RPATH_OCL)
    target_link_options(CHIP INTERFACE -Wl,-rpath,${OpenCL_DIR})
    set_property(TARGET CHIP APPEND PROPERTY BUILD_RPATH "${OpenCL_DIR}")
    set_property(TARGET CHIP APPEND PROPERTY INSTALL_RPATH "${OpenCL_DIR}")
  endif()
  target_link_directories(CHIP PUBLIC ${OpenCL_DIR})
endif()

if(LevelZero_LIBRARY)
  include_directories(CHIP PUBLIC ${LevelZeroInclude_DIR})
  if(CHIP_SET_RPATH_L0)
    target_link_options(CHIP PUBLIC -Wl,-rpath,${LevelZeroLib_DIR})
  endif()
  target_link_directories(CHIP PUBLIC ${LevelZeroLib_DIR})
endif()

if(CHIP_SET_RPATH)
  list(APPEND HIP_OFFLOAD_LINK_OPTIONS_INSTALL_ "-Wl,-rpath,$<INSTALL_PREFIX>/lib")
  list(APPEND HIP_OFFLOAD_LINK_OPTIONS_BUILD_ "-Wl,-rpath,${CMAKE_BINARY_DIR}")
  set(CHIP_RPATH_ORIGIN "$ORIGIN")
  if(APPLE)
    set(CHIP_RPATH_ORIGIN "@loader_path")
  endif()
  set(CMAKE_INSTALL_RPATH "${CHIP_RPATH_ORIGIN}")
endif()

# Workaround istead of trying to generate the CMake generator expression
string(REPLACE ";" " " HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL "${HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL_}")
string(REPLACE ";" " " HIP_OFFLOAD_COMPILE_OPTIONS_BUILD "${HIP_OFFLOAD_COMPILE_OPTIONS_BUILD_}")
string(REPLACE ";" " " HIP_OFFLOAD_LINK_OPTIONS_INSTALL "${HIP_OFFLOAD_LINK_OPTIONS_INSTALL_}")
string(REPLACE ";" " " HIP_OFFLOAD_LINK_OPTIONS_BUILD "${HIP_OFFLOAD_LINK_OPTIONS_BUILD_}")
string(REPLACE ";" " " HIP_RDC_SUPPLEMENT_LINK_FLAGS
  "${HIP_RDC_SUPPLEMENT_LINK_FLAGS_}")
message(STATUS "Generated HIP_OFFLOAD_COMPILE_OPTIONS: ${HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL}")
message(STATUS "Generated HIP_OFFLOAD_LINK_OPTIONS: ${HIP_OFFLOAD_LINK_OPTIONS_INSTALL}")

# Must separate these targets into deviceInteral to be used for building samples,etc.
# and device for external export. Have to do this because generator expressions don't seem to work here.
# TODO: Is there a better way to do this?
add_library(deviceInternal INTERFACE)
target_compile_options(deviceInternal INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-xhip> ${HIP_OFFLOAD_COMPILE_OPTIONS_BUILD_}
  -Xclang=-fdepfile-entry=${HIP_DEVICE_TOOLCHAIN_STAMP}
  # Not part of HIP_OFFLOAD_COMPILE_OPTIONS_BUILD_: those flags are also
  # published in .hipInfo, where hipcc must be free to withhold the emitter
  # selection from RDC compiles.
  ${NONRDC_EMITTER_OPTS})
target_link_options(deviceInternal INTERFACE ${HOST_ARCH})
target_link_libraries(deviceInternal INTERFACE CHIP)

add_library(device INTERFACE)
# Offload flags stay off C sources: non-offload C compilers (gcc) reject them.
target_compile_options(device INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-xhip> ${HIP_ENABLE_SPIRV}
  "$<$<NOT:$<COMPILE_LANGUAGE:C>>:${HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL_};${NONRDC_EMITTER_OPTS}>")
target_link_options(device INTERFACE ${HOST_ARCH})
target_link_libraries(device INTERFACE CHIP)

# same as device on chipStar but provides compatibility with AMD
add_library(host INTERFACE)
target_compile_definitions(host INTERFACE ${HIP_ENABLE_SPIRV})
target_link_libraries(host INTERFACE CHIP)

# Interface libraries for compiling HIP sources conveniently in RDC
# (relocatable device code) mode.
add_library(deviceRDCInternal INTERFACE)
target_compile_options(deviceRDCInternal INTERFACE -fgpu-rdc)
target_link_options(deviceRDCInternal INTERFACE
  -fgpu-rdc ${HIP_RDC_SUPPLEMENT_LINK_FLAGS_}
  $<$<BOOL:${USE_NEW_OFFLOAD_DRIVER}>:-Xoffload-compiler-${OFFLOAD_TRIPLE}>
  --hip-path=${CMAKE_BINARY_DIR})
target_link_libraries(deviceRDCInternal INTERFACE deviceInternal)

add_library(deviceRDC INTERFACE)
target_compile_options(deviceRDC INTERFACE "$<$<NOT:$<COMPILE_LANGUAGE:C>>:-fgpu-rdc>")
target_link_options(deviceRDC INTERFACE
  -fgpu-rdc ${HIP_RDC_SUPPLEMENT_LINK_FLAGS_}
  $<$<BOOL:${USE_NEW_OFFLOAD_DRIVER}>:-Xoffload-compiler-${OFFLOAD_TRIPLE}>
  --hip-path=$<INSTALL_PREFIX>)
target_link_libraries(deviceRDC INTERFACE device)




# HIP OFFLOAD FLAGS
# =============================================================================

# =============================================================================
# PROJECT CONFIGURATION HEADER
set(CHIP_SOURCE_DIR ${CMAKE_SOURCE_DIR})
set(CHIP_BUILD_DIR ${CMAKE_BINARY_DIR})
set(CHIP_INSTALL_DIR ${CMAKE_INSTALL_PREFIX})
set(CHIP_CLANG_PATH ${CLANG_BIN_PATH})
set(CHIP_DEFAULT_WARP_SIZE ${DEFAULT_WARP_SIZE})
set(CHIP_DEBUG_BUILD 0)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(CHIP_DEBUG_BUILD 1)
endif()
# Toolchain version for the hipRTC compilation cache key (see spirv_hiprtc.cc).
set(CHIP_LLVM_VERSION_STRING "${LLVM_VERSION}")
configure_file(chipStarConfig.hh.in include/chipStarConfig.hh @ONLY)

# PROJECT CONFIGURATION HEADER
# =============================================================================

# =============================================================================
# chipStar INSTALLATION AND PACKAGING
set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)

# Install FindHIP.cmake and related files
install(FILES 
  ${CMAKE_SOURCE_DIR}/HIP/cmake/FindHIP.cmake
  DESTINATION ${CONFIG_PACKAGE_INSTALL_DIR}
)

# Install FindHIP helper files in the correct subdirectory
install(FILES 
  ${CMAKE_SOURCE_DIR}/HIP/cmake/FindHIP/run_hipcc.cmake
  ${CMAKE_SOURCE_DIR}/HIP/cmake/FindHIP/run_make2cmake.cmake
  DESTINATION ${CONFIG_PACKAGE_INSTALL_DIR}/FindHIP
)

# Setup .hipVersion
# Install .hipVersion for hipcc. The file is used to detect a HIP
# runtime and clang extracts HIP version from it.
set(_versionInfo "# Auto-generated by cmake\n")
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_SHORT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(HIP_VERSION_GITHASH ${GIT_SHORT_HASH})
set(HIP_VERSION_PATCH_GITHASH "${HIP_VERSION_PATCH}.${HIP_VERSION_GITHASH}")
set(HIP_VERSION "${HIP_VERSION_MAJOR}.${HIP_VERSION_MINOR}.${HIP_VERSION_PATCH}-${HIP_VERSION_GITHASH}")

add_to_config(_versionInfo HIP_VERSION_MAJOR "${HIP_VERSION_MAJOR}")
add_to_config(_versionInfo HIP_VERSION_MINOR "${HIP_VERSION_MINOR}")
add_to_config(_versionInfo HIP_VERSION_PATCH "${HIP_VERSION_PATCH}")
add_to_config(_versionInfo HIP_VERSION_GITHASH "${HIP_VERSION_GITHASH}")

# Generate and install .hipVersion file.
file(WRITE ${PROJECT_BINARY_DIR}/bin/.hipVersion ${_versionInfo})
install(FILES ${PROJECT_BINARY_DIR}/bin/.hipVersion DESTINATION bin)

# Rerun configure when a copied header is added, removed or edited.
file(GLOB_RECURSE CHIP_COPIED_HEADERS CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/HIP/include/* ${CMAKE_SOURCE_DIR}/include/*)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CHIP_COPIED_HEADERS})
# Remove copies whose source header is gone; the listed files are generated.
file(GLOB_RECURSE _built_headers RELATIVE ${CMAKE_BINARY_DIR}/include
     ${CMAKE_BINARY_DIR}/include/*)
list(REMOVE_ITEM _built_headers chipStarConfig.hh hip/hip_version.h
     rocm_version.h rocm-core/rocm_version.h)
foreach(_h IN LISTS _built_headers)
  if(NOT EXISTS ${CMAKE_SOURCE_DIR}/HIP/include/${_h} AND
     NOT EXISTS ${CMAKE_SOURCE_DIR}/include/${_h})
    file(REMOVE ${CMAKE_BINARY_DIR}/include/${_h})
  endif()
endforeach()
file(COPY ${CMAKE_SOURCE_DIR}/HIP/include/
     DESTINATION ${CMAKE_BINARY_DIR}/include)
file(COPY ${CMAKE_SOURCE_DIR}/include/
     DESTINATION ${CMAKE_BINARY_DIR}/include)

# Setup .hipInfo. One for install and another for build directory.
string(TIMESTAMP _timestamp UTC)
set(_hipInfo_install "# Auto-generated by cmake on ${_timestamp} UTC\n")
message(STATUS "HIP_PATH: " ${CMAKE_INSTALL_PREFIX})
message(STATUS "HIP Runtime: " ${HIP_RUNTIME})
message(STATUS "HIP Compiler: " ${HIP_COMPILER})
add_to_config(_hipInfo_install HIP_PATH "$<INSTALL_PREFIX>")
add_to_config(_hipInfo_install HIP_RUNTIME "${HIP_RUNTIME}")
add_to_config(_hipInfo_install HIP_COMPILER "${HIP_COMPILER}")
add_to_config(_hipInfo_install HIP_ARCH "${HIP_ARCH}")
add_to_config(_hipInfo_install HIP_CLANG_PATH "${HIP_CLANG_PATH}")
add_to_config(_hipInfo_install
  HIP_OFFLOAD_COMPILE_OPTIONS "${HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL}")
add_to_config(_hipInfo_install
  HIP_OFFLOAD_LINK_OPTIONS "${HIP_OFFLOAD_LINK_OPTIONS_INSTALL}")
# Emitter selection for compilations that do their device codegen at compile
# time. hipcc withholds it from RDC compiles, where codegen is deferred to the
# link and the flag would go unclaimed.
add_to_config(_hipInfo_install
  HIP_OFFLOAD_NONRDC_COMPILE_SUPPLEMENT_OPTIONS "${NONRDC_EMITTER_OPTS_STR}")
if(USE_NEW_OFFLOAD_DRIVER)
  add_to_config(_hipInfo_install
    HIP_OFFLOAD_RDC_SUPPLEMENT_LINK_OPTIONS
    "${HIP_RDC_SUPPLEMENT_LINK_FLAGS}${RDC_EMITTER_SUPPLEMENT} -Xoffload-compiler-${OFFLOAD_TRIPLE} --hip-path=$<INSTALL_PREFIX>")
else()
  add_to_config(_hipInfo_install
    HIP_OFFLOAD_RDC_SUPPLEMENT_LINK_OPTIONS
    "${HIP_RDC_SUPPLEMENT_LINK_FLAGS} --hip-path=$<INSTALL_PREFIX>")
endif()

# Build version
set(_hipInfo_build "# Auto-generated by cmake\n")
add_to_config(_hipInfo_build HIP_PATH "${CMAKE_BINARY_DIR}")
add_to_config(_hipInfo_build HIP_RUNTIME "${HIP_RUNTIME}")
add_to_config(_hipInfo_build HIP_COMPILER "${HIP_COMPILER}")
add_to_config(_hipInfo_build HIP_ARCH "${HIP_ARCH}")
add_to_config(_hipInfo_build HIP_CLANG_PATH "${HIP_CLANG_PATH}")
add_to_config(_hipInfo_build
  HIP_OFFLOAD_COMPILE_OPTIONS "${HIP_OFFLOAD_COMPILE_OPTIONS_BUILD}")
add_to_config(_hipInfo_build
  HIP_OFFLOAD_LINK_OPTIONS "${HIP_OFFLOAD_LINK_OPTIONS_BUILD}")
add_to_config(_hipInfo_build
  HIP_OFFLOAD_NONRDC_COMPILE_SUPPLEMENT_OPTIONS "${NONRDC_EMITTER_OPTS_STR}")
if(USE_NEW_OFFLOAD_DRIVER)
  add_to_config(_hipInfo_build
    HIP_OFFLOAD_RDC_SUPPLEMENT_LINK_OPTIONS
    "${HIP_RDC_SUPPLEMENT_LINK_FLAGS}${RDC_EMITTER_SUPPLEMENT} -Xoffload-compiler-${OFFLOAD_TRIPLE} --hip-path=${CMAKE_BINARY_DIR}")
else()
  add_to_config(_hipInfo_build
    HIP_OFFLOAD_RDC_SUPPLEMENT_LINK_OPTIONS
    "${HIP_RDC_SUPPLEMENT_LINK_FLAGS} --hip-path=${CMAKE_BINARY_DIR}")
endif()

add_library(hip::host ALIAS host)
add_library(hip::device ALIAS device)
add_library(hiprtc-lib SHARED src/stubs/hiprtc_stub.c)
set_target_properties(hiprtc-lib PROPERTIES OUTPUT_NAME hiprtc)
add_library(hiprtc::hiprtc ALIAS hiprtc-lib)

INSTALL(TARGETS CHIP host device deviceRDC hiprtc-lib
  EXPORT hip-targets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
INSTALL(EXPORT hip-targets DESTINATION ${CONFIG_PACKAGE_INSTALL_DIR} NAMESPACE hip::)
# export(EXPORT hip-targets FILE "${CHIP_BUILD_DIR}/hip-targets.cmake" NAMESPACE hip::)

# hip-config.cmake generation
include(CMakePackageConfigHelpers)

foreach(_var HIP_OFFLOAD_COMPILE_OPTIONS_INSTALL HIP_OFFLOAD_LINK_OPTIONS_INSTALL)
  string(REPLACE "$<INSTALL_PREFIX>" "\${PACKAGE_PREFIX_DIR}" ${_var} "${${_var}}")
endforeach()
configure_package_config_file(
  ${CMAKE_SOURCE_DIR}/cmake/hip-config-in.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/hip-config.cmake
  INSTALL_DESTINATION ${CONFIG_PACKAGE_INSTALL_DIR}
  PATH_VARS LIB_INSTALL_DIR INCLUDE_INSTALL_DIR BIN_INSTALL_DIR SHARE_INSTALL_DIR
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/hip-config-version.cmake
  VERSION "${HIP_VERSION_MAJOR}.${HIP_VERSION_MINOR}.${HIP_VERSION_GITDATE}"
  COMPATIBILITY SameMajorVersion
)
install(
  FILES
  ${CMAKE_CURRENT_BINARY_DIR}/hip-config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/hip-config-version.cmake
  DESTINATION
  ${CONFIG_PACKAGE_INSTALL_DIR}
)
# NOTE: hip-targets is exported once above (see INSTALL(EXPORT hip-targets ...))
# to ${CONFIG_PACKAGE_INSTALL_DIR} in the default component. Do not add a second
# install(EXPORT hip-targets ...) with a different component (e.g. COMPONENT
# binary): a component/partial install (ccmake, cpack, --component) would then
# ship hip-targets.cmake without hip-config.cmake, breaking find_package(hip).

# Install hip-lang-config.cmake for CMake's native HIP language support
install(FILES ${CMAKE_SOURCE_DIR}/cmake/hip-lang/hip-lang-config.cmake
  DESTINATION ${CONFIG_LANG_PACKAGE_INSTALL_DIR})

# Generate hip_version.h
set(_pchStatus 0)
set(_versionInfoHeader
"// Auto-generated by cmake\n
#ifndef HIP_VERSION_H
#define HIP_VERSION_H\n
#define HIP_VERSION_MAJOR ${HIP_VERSION_MAJOR}
#define HIP_VERSION_MINOR ${HIP_VERSION_MINOR}
#define HIP_VERSION_PATCH ${HIP_VERSION_PATCH}
#define HIP_VERSION_GITHASH \"\"
#define HIP_VERSION_BUILD_ID ${HIP_VERSION_BUILD_ID}
#define HIP_VERSION_BUILD_NAME \"${HIP_VERSION_BUILD_NAME}\"
#define HIP_VERSION    (HIP_VERSION_MAJOR * 10000000 + HIP_VERSION_MINOR * 100000 + HIP_VERSION_PATCH)\n
#define __HIP_HAS_GET_PCH ${_pchStatus}\n
#endif\n
")
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/include/hip/hip_version.h" CONTENT "${_versionInfoHeader}" @ONLY)
install(FILES "${PROJECT_BINARY_DIR}/include/hip/hip_version.h"
  DESTINATION ${INCLUDE_INSTALL_DIR}/hip)

# Generate rocm_version.h.
#
# chipStar is not ROCm, but applications routinely probe ROCM_VERSION_* to gate
# on HIP-implementation capabilities (Trilinos STK does this in
# stk_ngp_test/GlobalReporter.hpp). Without this header they fail to compile and
# need a source patch. Report the same level chipStar already claims through
# HIP_VERSION_*, so the two cannot drift.
#
# Installed under both rocm-core/ (the modern rocm-core layout) and the include
# root, because apps commonly try <rocm-core/rocm_version.h> and fall back to
# <rocm_version.h>. Code that must distinguish chipStar from ROCm should test
# __HIP_PLATFORM_SPIRV__ rather than these macros.
set(_rocmVersionHeader
"// Auto-generated by cmake\n
#ifndef ROCM_VERSION_H
#define ROCM_VERSION_H\n
#define ROCM_VERSION_MAJOR ${HIP_VERSION_MAJOR}
#define ROCM_VERSION_MINOR ${HIP_VERSION_MINOR}
#define ROCM_VERSION_PATCH ${HIP_VERSION_PATCH}\n
#endif\n
")
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/include/rocm_version.h" CONTENT "${_rocmVersionHeader}" @ONLY)
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/include/rocm-core/rocm_version.h" CONTENT "${_rocmVersionHeader}" @ONLY)
install(FILES "${PROJECT_BINARY_DIR}/include/rocm_version.h"
  DESTINATION ${INCLUDE_INSTALL_DIR})
install(FILES "${PROJECT_BINARY_DIR}/include/rocm-core/rocm_version.h"
  DESTINATION ${INCLUDE_INSTALL_DIR}/rocm-core)

# Generate .hipInfo
string(REPLACE "$<INSTALL_PREFIX>" "@CHIP_INSTALL_PREFIX@" _hipInfo_install "${_hipInfo_install}")
file(WRITE "${PROJECT_BINARY_DIR}/share/.hipInfo_install.in" ${_hipInfo_install})
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/share/.hipInfo" CONTENT "@_hipInfo_build@" @ONLY)
# file(INSTALL) does not read CMAKE_INSTALL_MESSAGE, install(FILES) generates the option from it.
if(CMAKE_INSTALL_MESSAGE MATCHES "^(ALWAYS|LAZY|NEVER)$")
  set(_hipInfoMessage MESSAGE_${CMAKE_INSTALL_MESSAGE})
endif()
# Substitute the prefix given to `cmake --install`, not the configure-time one.
# hipcc pastes the .hipInfo flags into a shell command, so escape spaces.
# One generated file per prefix, so concurrent installs do not overwrite each other.
install(CODE "string(REPLACE \" \" \"\\\\ \" CHIP_INSTALL_PREFIX \"\${CMAKE_INSTALL_PREFIX}\")
  string(MD5 _prefix_hash \"\${CMAKE_INSTALL_PREFIX}\")
  set(_hipInfo \"${PROJECT_BINARY_DIR}/share/hipInfo_install/\${_prefix_hash}/.hipInfo\")
  configure_file(\"${PROJECT_BINARY_DIR}/share/.hipInfo_install.in\" \"\${_hipInfo}\" @ONLY)
  file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${SHARE_INSTALL_DIR}\" TYPE FILE ${_hipInfoMessage} FILES \"\${_hipInfo}\")")

# Copy hipconfig, hipvars, etc to bin
install(FILES ${CMAKE_BINARY_DIR}/bin/hipcc.bin DESTINATION ${BIN_INSTALL_DIR} RENAME hipcc PERMISSIONS OWNER_EXECUTE OWNER_WRITE OWNER_READ GROUP_EXECUTE GROUP_READ WORLD_EXECUTE WORLD_READ)
install(FILES ${CMAKE_BINARY_DIR}/bin/hipconfig.bin DESTINATION ${BIN_INSTALL_DIR} RENAME hipconfig PERMISSIONS OWNER_EXECUTE OWNER_WRITE OWNER_READ GROUP_EXECUTE GROUP_READ WORLD_EXECUTE WORLD_READ)

set(CHIP_CMAKE_INSTALL_LIBDIR ${CMAKE_INSTALL_LIBDIR})
set(CHIP_CMAKE_INSTALL_INCLUDEDIR ${CMAKE_INSTALL_INCLUDEDIR})

install(TARGETS CHIP
  EXPORT CHIPTargets
  LIBRARY DESTINATION ${CHIP_CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CHIP_CMAKE_INSTALL_INCLUDEDIR}
)

# libcuda, libcudart and libcudart_static.a symlink to libCHIP; libcudadevrt.so
# is an empty placeholder for find_package(CUDAToolkit).
file(REMOVE "${CMAKE_BINARY_DIR}/libcudart_static.a")
if(CHIP_BUILD_SHARED_LIBS)
  set(CHIP_SO "${CMAKE_SHARED_LIBRARY_PREFIX}CHIP${CMAKE_SHARED_LIBRARY_SUFFIX}")
  foreach(cuda_lib cuda cudart)
    set(cuda_link "${CMAKE_BINARY_DIR}/lib${cuda_lib}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    file(REMOVE "${cuda_link}")
    file(CREATE_LINK "${CHIP_SO}" "${cuda_link}" SYMBOLIC)
    install(FILES "${cuda_link}" DESTINATION ${CHIP_CMAKE_INSTALL_LIBDIR})
  endforeach()
  # FindCUDA links this archive by full path; ld accepts a shared object under any name.
  file(CREATE_LINK "${CHIP_SO}" "${CMAKE_BINARY_DIR}/libcudart_static.a" SYMBOLIC)
else()
  file(WRITE "${CMAKE_BINARY_DIR}/libcudart_static.a" "")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/libcudadevrt.so" "")

install(FILES
  "${CMAKE_BINARY_DIR}/libcudadevrt.so"
  "${CMAKE_BINARY_DIR}/libcudart_static.a"
  DESTINATION ${CHIP_CMAKE_INSTALL_LIBDIR})

# CMake insists on finding an nvvm/libdevice directory under the toolkit root.
file(WRITE "${CMAKE_BINARY_DIR}/nvvm/libdevice/.keep" "")
install(FILES "${CMAKE_BINARY_DIR}/nvvm/libdevice/.keep"
  DESTINATION nvvm/libdevice)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/cmake/chipstar/cuda-toolchain.cmake
  DESTINATION share/cmake/chipstar)

install(FILES ${CMAKE_BINARY_DIR}/include/chipStarConfig.hh DESTINATION ${INCLUDE_INSTALL_DIR})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/HIP/include DESTINATION . USE_SOURCE_PERMISSIONS)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include DESTINATION . USE_SOURCE_PERMISSIONS
        PATTERN "spdlog" EXCLUDE)

install(EXPORT CHIPTargets
  FILE CHIPTargets.cmake
  NAMESPACE CHIP::
  DESTINATION cmake/CHIP)

# chipStar INSTALLATION AND PACKAGING
# =============================================================================
#
# enable the build_tests target
SET(HIP_PATH ${CMAKE_BINARY_DIR}) # pick up build sources, not install sources


set(SAVED_WARN_DEPRECATED ${CMAKE_WARN_DEPRECATED})
set(CMAKE_WARN_DEPRECATED OFF)
if(CHIP_BUILD_TESTS)
  # Catch2 installs its own SIGSEGV/SIGABRT handler to name the running test
  # before re-raising. On Level Zero, managed memory is shared USM and the
  # driver resolves page migration through its own SIGSEGV handler; Catch2's
  # handler does not chain, so it would turn a migration fault into a fatal
  # test failure. ctest already reports which test died, because
  # catch_discover_tests registers one process per TEST_CASE, so the only
  # thing given up is the SECTION context inside a crashing test.
  #
  # A subdirectory inherits a copy of this directory's COMPILE_DEFINITIONS when
  # it is added, so set the definition, add the catch tree, then restore. Left
  # set, it would land on every target in this directory, libCHIP included.
  get_directory_property(CHIP_SAVED_COMPILE_DEFS COMPILE_DEFINITIONS)
  get_directory_property(CHIP_SAVED_COMPILE_OPTS COMPILE_OPTIONS)
  add_compile_definitions(CATCH_CONFIG_NO_POSIX_SIGNALS)
  add_compile_options(-Xclang=-fdepfile-entry=${HIP_DEVICE_TOOLCHAIN_STAMP})
  if(CHIP_VOLATILE_LOWERING_ATOMIC)
    add_compile_definitions(CHIP_VOLATILE_LOWERING_ATOMIC)
  endif()
  if(CHIP_USE_EXTERNAL_HIP_TESTS)
    if(CHIP_FETCH_BOOST)
      # Headers only; offline builds set FETCHCONTENT_SOURCE_DIR_BOOST to an unpacked copy.
      include(FetchContent)
      FetchContent_Declare(boost
        URL https://github.com/boostorg/boost/releases/download/boost-1.92.0/boost-1.92.0-b2-nodocs.tar.xz
        URL_HASH SHA256=ea7b982002cc9dfbe59b0b217b206f470dc75f3de0bb2973d844118934d82411)
      FetchContent_MakeAvailable(boost)
      set(Boost_INCLUDE_DIR ${boost_SOURCE_DIR})
      set(Boost_NO_BOOST_CMAKE ON)
    endif()
    add_subdirectory(hip-tests/catch catch)
    # hip-tests drops MathsTest with only a STATUS line when it finds no Boost.
    if(NOT TARGET MathsTest)
      message(FATAL_ERROR "hip-tests found no Boost, so MathsTest would not be built; enable CHIP_FETCH_BOOST")
    endif()
    # Register MathsTest's cases from the top level, labelled MATH (CHIP-SPV/chipStar#2005).
    set_property(DIRECTORY hip-tests/catch/unit/math PROPERTY TEST_INCLUDE_FILES "")
    if(NOT CHIP_SKIP_TESTS_WITH_DOUBLES)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/mathstest_cases.txt)
      file(STRINGS ${CMAKE_SOURCE_DIR}/tests/mathstest_cases.txt _mathstest_cases REGEX "^Unit_")
      foreach(_case IN LISTS _mathstest_cases)
        add_test(NAME "${_case}_MathsTest" COMMAND MathsTest "${_case}" -M 1 -A 1048576 -w NoTests)
        set_tests_properties("${_case}_MathsTest" PROPERTIES LABELS MATH)
      endforeach()
    endif()
  else()
    add_subdirectory(HIP/tests/catch catch)
  endif()
  set_directory_properties(PROPERTIES
    COMPILE_DEFINITIONS "${CHIP_SAVED_COMPILE_DEFS}"
    COMPILE_OPTIONS "${CHIP_SAVED_COMPILE_OPTS}")
  # A Vulkan kernel running past the xe preemption timeout is reset when
  # another process uses the GPU (#1734); this test's delay kernel runs alone.
  if(CHIP_USE_NATIVE_VULKAN_SPIRV AND CHIP_USE_EXTERNAL_HIP_TESTS)
    set(CHIP_VK_SERIAL_TESTS ${CMAKE_BINARY_DIR}/catch-vulkan-serial.cmake)
    file(WRITE ${CHIP_VK_SERIAL_TESTS} "set_tests_properties(\
Unit_hipEventQuery_DifferentDevice_EventTest PROPERTIES RUN_SERIAL TRUE)\n")
    set_property(DIRECTORY hip-tests/catch/unit/event APPEND PROPERTY
      TEST_INCLUDE_FILES ${CHIP_VK_SERIAL_TESTS})
  endif()
  # The catch tree sets hipcc.bin as its compiler and never links CHIP, so
  # it inherits none of the ordering that CHIP carries. Every catch
  # executable is built on these object libraries, and the Ninja generator
  # orders an executable's objects after those of the object libraries it
  # consumes, so this reaches all of them.
  foreach(CATCH_OBJECT_LIB KERNELS Main_Object Main_Object_Standalone)
    if(TARGET ${CATCH_OBJECT_LIB})
      add_dependencies(${CATCH_OBJECT_LIB} hip_device_toolchain)
    endif()
  endforeach()
  # These run hipcc from custom commands outside the object libraries above; libLazyLoad.so also links CHIP.
  foreach(_t build_libLazyLoad build_bit_extract_kernel)
    if(TARGET ${_t})
      add_dependencies(${_t} hip_device_toolchain CHIP)
    endif()
  endforeach()
  # hipcc links -lCHIP into every catch executable, so each must link after CHIP; relink when libCHIP.so or the test discovery script changes.
  function(chip_catch_depend_on_chip dir)
    get_property(_targets DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target IN LISTS _targets)
      get_target_property(_type ${_target} TYPE)
      if(_type STREQUAL "EXECUTABLE")
        set_property(TARGET ${_target} APPEND PROPERTY LINK_DEPENDS $<TARGET_FILE:CHIP>)
        add_dependencies(${_target} CHIP)
        set_property(TARGET ${_target} APPEND PROPERTY LINK_DEPENDS ${_CATCH_DISCOVER_TESTS_SCRIPT})
      endif()
    endforeach()
    get_property(_subdirs DIRECTORY ${dir} PROPERTY SUBDIRECTORIES)
    foreach(_subdir IN LISTS _subdirs)
      chip_catch_depend_on_chip(${_subdir})
    endforeach()
  endfunction()
  chip_catch_depend_on_chip(${CMAKE_CURRENT_BINARY_DIR}/catch)
  add_subdirectory(tests)
endif()

if(CHIP_BUILD_SAMPLES)
  add_subdirectory(./samples samples)
  add_dependencies(samples CHIP devicelib_bc LLVMHipPasses)
endif()

if(CHIP_BUILD_DOCS)
  find_package(Doxygen REQUIRED)
  set(DOXYGEN_GENERATE_HTML YES)
  set(DOXYGEN_GENERATE_MAN NO)
  set(DOXYGEN_OUTPUT_DIRECTORY doxygen)
  set(DOXYGEN_USE_MDFILE_AS_MAINPAGE README.md)
  doxygen_add_docs(gendocs README.md src llvm_passes
    COMMENT "generate documentation for source")
endif()

# Short Summary 
# print if Level Zero or OpenCL are enabbled
if(OpenCL_LIBRARY)
  message(STATUS "OpenCL is enabled: ${OpenCL_LIBRARY}")
endif()

if(LevelZero_LIBRARY)
  message(STATUS "Level Zero is enabled: ${LevelZero_LIBRARY}")
endif()

# Include docker targets
include(cmake/docker.cmake)

add_subdirectory(host_math_funcs)
# Consumers resolve __ocml_* through libCHIP instead of through a published archive.
target_sources(CHIP PRIVATE $<TARGET_OBJECTS:ocml_host_math_objects>)
add_dependencies(CHIP ocml_host_math_funcs)
