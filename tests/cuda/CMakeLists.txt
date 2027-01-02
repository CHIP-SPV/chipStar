
function(add_legacy_compile_test)
  set(options)
  set(args NAME COMPILE_OPTIONS)
  set(list_args SOURCES)
  cmake_parse_arguments(
    PARSE_ARGV 0
    "TEST" # variable prefix
    "${options}"
    "${args}"
    "${list_args}")

  add_test(NAME ${TEST_NAME}
    COMMAND bash -c "${CMAKE_BINARY_DIR}/bin/cucc ${TEST_COMPILE_OPTIONS} ${TEST_SOURCES} 2>&1"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

function(add_compile_test)
  set(options)
  set(args NAME COMPILE_OPTIONS)
  set(list_args SOURCES)
  cmake_parse_arguments(
    PARSE_ARGV 0
    "TEST" # variable prefix
    "${options}"
    "${args}"
    "${list_args}")

  add_test(NAME ${TEST_NAME}
    COMMAND bash -c "${CMAKE_BINARY_DIR}/bin/cucc ${TEST_COMPILE_OPTIONS} ${TEST_SOURCES} 2>&1"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

endfunction()

add_legacy_compile_test(NAME activemask SOURCES activemask.cu
  # '-c' option is a kludge fix for C++ based hipcc. This test worked
  # without the option with the previous perl-based hipcc.
  COMPILE_OPTIONS "-fsyntax-only -c")
set_tests_properties(activemask PROPERTIES
  PASS_REGULAR_EXPRESSION "error: '__activemask' is unavailable: unsupported in chipStar")

add_compile_test(NAME cucc-hello COMPILE_OPTIONS "hello.cu -o /dev/null")

# CUDA lacks float/double atomicMin/atomicMax; users may define their own.
add_compile_test(NAME cucc-user-atomic-minmax
  COMPILE_OPTIONS "user-atomic-minmax.cu -c -o /dev/null")

# CUDA toolkit headers that CUDA sources include directly.
add_compile_test(NAME cucc-device-headers
  COMPILE_OPTIONS "-c device-headers.cu -o /dev/null")

# nvcc's -prec-div/-prec-sqrt and -Xptxas/--ptxas-options must be accepted.
add_compile_test(NAME TestFix2962CuccPrecDiv
  COMPILE_OPTIONS
  "-prec-div=false -prec-sqrt=false --prec-div=true --prec-sqrt true \
  hello.cu -c -o /dev/null")

add_compile_test(NAME TestFix2962CuccXptxas
  COMPILE_OPTIONS
  "-Xptxas -v --ptxas-options=-O3 -Xptxas=-dlcm=ca hello.cu -c -o /dev/null")
# A leaked '-v' would make cucc verbose.
set_tests_properties(TestFix2962CuccXptxas PROPERTIES
  FAIL_REGULAR_EXPRESSION "#\\$ TOP=")

# nvcc allows and ignores '-std=c++##' for C inputs.
add_compile_test(NAME cucc-std-plus-c-input
  COMPILE_OPTIONS "-std=c++17 some.c -E -o /dev/null")

# Other nvcc specific options - check thay aren't passed to hipcc (as is).
add_compile_test(NAME cucc-nvcc-specific-options
  COMPILE_OPTIONS
  "-default-stream null -extended-lambda -use_fast_math \
  -fmad true -maxrregcount=32 --generate-code arch=compute_50,code=sm_50 \
  -expt-relaxed-constexpr --keep some.cu --keep-dir some-dir -c -o /dev/null")

# cub/ headers forward to hipCUB (a stand-in header replaces the library).
add_compile_test(NAME TestFix2687CubHeaders
  COMPILE_OPTIONS "-I cub-standin -c cub-forward.cu -o /dev/null")

add_compile_test(NAME cucc-cucc-debug-env
  COMPILE_OPTIONS "some.cu -E -o /dev/null")
set_tests_properties(cucc-cucc-debug-env PROPERTIES
  ENVIRONMENT CHIP_CUCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "Executing: .*hipcc .*")

# The cudaFuncCache values and the cudaFuncSetCacheConfig overload for
# functions must be available.
add_compile_test(NAME TestFix2685FuncCacheConfig
  COMPILE_OPTIONS "-fsyntax-only func-cache-config.cu")

# Check -Xcompiler passes options to the driven compiler.
add_compile_test(NAME cucc-xcompiler-opt
  COMPILE_OPTIONS
  "-Xcompiler -DFOO=123 -Xcompiler=-DBAR=321 check-macros.cu -E -o /dev/null")

# The cudaError* macros must be usable.
add_compile_test(NAME TestFix2679ErrorMacros
  COMPILE_OPTIONS "-fsyntax-only -c error-macros.cu")

# Check --version response can be user defined. A use case is for
# masquerading as another compiler (see docs/Usage.md: Configuring
# CMake-based CUDA Projects).
add_compile_test(NAME cucc-alt-version-string
  COMPILE_OPTIONS "--version")
set_tests_properties(cucc-alt-version-string PROPERTIES
  ENVIRONMENT CUCC_VERSION_STRING="My custom version string"
  PASS_REGULAR_EXPRESSION "My custom version string")

# CMake's legacy FindCUDA parses "release X.Y" from the --version output.
add_compile_test(NAME TestFix2785CuccNvccReleaseLine
  COMPILE_OPTIONS "--version")
set_tests_properties(TestFix2785CuccNvccReleaseLine PROPERTIES
  PASS_REGULAR_EXPRESSION "release [0-9]+\\.[0-9]+, V[0-9]+\\.[0-9]+\\.[0-9]+")

# -g must reach the compiler and not be taken as an abbreviation of -gencode.
add_compile_test(NAME TestFix2677CuccDebug
  COMPILE_OPTIONS "-Xcompiler -g -Xcompiler=-Wall hello.cu -c -o /dev/null")
set_tests_properties(TestFix2677CuccDebug PROPERTIES
  ENVIRONMENT CHIP_CUCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "Executing: .* --debug .*-Wall .*hello.cu")

# cudaMemoryType*, cudaErrorDevicesUnavailable (also as a case label) and the
# cudaMallocHost overloads must compile.
add_compile_test(NAME TestFix2680HostAllocNames
  COMPILE_OPTIONS "-fsyntax-only -Werror=switch host-alloc-names.cu")

# cudaDevAttr* names must be spelled as in CUDA.
add_compile_test(NAME cucc-devattr-names
  COMPILE_OPTIONS "-c TestFix3150DevAttrNames.cu -o /dev/null")

# Test accidental inclusion of NVidia's cuda_runtime.h which is simulated by
# defining its include guard macro.
add_compile_test(NAME cucc-accidental-nvidia-header-inclusion
  COMPILE_OPTIONS "-D__CUDA_RUNTIME_H__ -E some.cu -o /dev/null")
set_tests_properties(cucc-accidental-nvidia-header-inclusion PROPERTIES
  PASS_REGULAR_EXPRESSION
  "NVidia's cuda_runtime.h appears to be included .unsupported by chipStar.")

# Check the macro mechanism for detecting and preventing NVidia's
# <cuda-runtime> header inclusion does not cause troubles.
add_compile_test(NAME cucc-include-cuda-runtime-twice
  COMPILE_OPTIONS "-E include-twice.cu -o /dev/null")

# Host code calls modf(float, float *) without including a math header.
add_compile_test(NAME cucc-host-modf
  COMPILE_OPTIONS "host-modf.cu -c -o /dev/null")

# Deprecated cudaThread* runtime calls must still be declared.
add_compile_test(NAME cucc-cuda-thread-apis
  COMPILE_OPTIONS "-c cuda-thread-apis.cu -o /dev/null")

# Match nvcc's -x behavior. It applies globally unlike in other compilers.
# DISABLED: hipcc does not currently process '-x hip cuda-inside.cpp
#           cuda-inside.c' line correctly.
#add_compile_test(NAME cucc-x-behavior
#  COMPILE_OPTIONS "cuda-inside.cpp cuda-inside.c -x cu")

# Test that cucc translates --relocatable-device-code=true to -fgpu-rdc
add_compile_test(NAME cucc-relocatable-device-code-true
  COMPILE_OPTIONS "--relocatable-device-code=true hello.cu -c -o /dev/null")
set_tests_properties(cucc-relocatable-device-code-true PROPERTIES
  ENVIRONMENT CHIP_CUCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "Executing: .*hipcc .*-fgpu-rdc.*")

# Test that cucc translates --device-c to -fgpu-rdc -c
add_compile_test(NAME cucc-device-c
  COMPILE_OPTIONS "--device-c hello.cu -o /dev/null")
set_tests_properties(cucc-device-c PROPERTIES
  ENVIRONMENT CHIP_CUCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "Executing: .*hipcc .*-fgpu-rdc.*-c.*")

# Test that cucc translates -dc to -fgpu-rdc -c
add_compile_test(NAME cucc-dc
  COMPILE_OPTIONS "-dc hello.cu -o /dev/null")
set_tests_properties(cucc-dc PROPERTIES
  ENVIRONMENT CHIP_CUCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "Executing: .*hipcc .*-fgpu-rdc.*-c.*")

# Test that cucc translates --relocatable-device-code=true --compile to -fgpu-rdc -c
add_compile_test(NAME cucc-relocatable-device-code-true-compile
  COMPILE_OPTIONS "--relocatable-device-code=true --compile hello.cu -o /dev/null")
set_tests_properties(cucc-relocatable-device-code-true-compile PROPERTIES
  ENVIRONMENT CHIP_CUCC_VERBOSE=1
  PASS_REGULAR_EXPRESSION "Executing: .*hipcc .*-fgpu-rdc.*-c.*")

# cucc objects must link into a PIE executable.
if(UNIX AND NOT APPLE)
  add_test(NAME TestFix2045CuccPie
    COMMAND bash -c "${CMAKE_BINARY_DIR}/bin/cucc -c hello.cu -o ${CMAKE_CURRENT_BINARY_DIR}/pie.o && ${CMAKE_BINARY_DIR}/bin/cucc -pie ${CMAKE_CURRENT_BINARY_DIR}/pie.o -o ${CMAKE_CURRENT_BINARY_DIR}/pie"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

add_compile_test(NAME TestFix2800FuncSetAttribute
  COMPILE_OPTIONS "-c TestFix2800FuncSetAttribute.cu -o /dev/null")

# nvcc device-links -dc objects implicitly on a plain link.
if(UNIX AND NOT APPLE)
  add_test(NAME cucc-implicit-dlink
    COMMAND bash -c "${CMAKE_BINARY_DIR}/bin/cucc -dc dlink-implicit.cu -o ${CMAKE_CURRENT_BINARY_DIR}/dlink-implicit.o && ${CMAKE_BINARY_DIR}/bin/cucc ${CMAKE_CURRENT_BINARY_DIR}/dlink-implicit.o -o ${CMAKE_CURRENT_BINARY_DIR}/dlink-implicit && ${CMAKE_CURRENT_BINARY_DIR}/dlink-implicit"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(cucc-implicit-dlink PROPERTIES PASS_REGULAR_EXPRESSION "PASS")
endif()

# chipStar's <cuda_profiler_api.h> must be found, not NVIDIA's.
add_compile_test(NAME TestFix2681ProfilerApi
  COMPILE_OPTIONS "-fsyntax-only -c profiler-api.cu")
