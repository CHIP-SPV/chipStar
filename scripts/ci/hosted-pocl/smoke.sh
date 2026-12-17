#!/usr/bin/env bash
# Run against the re-extracted tree with the same environment as the matrix.
set -euo pipefail
test "$(llvm-config --version)" = 23.1.2
test "$(llvm-config --obj-root)" = "$LLVM_DIR"
llvm-config --targets-built | grep -w SPIRV
grep -Fx 'pocl/pocl#2361 c62a9efdb8e14d1ce02cd0077e8f039a288359f8' /opt/chipstar-pocl/sources.txt
/opt/chipstar-pocl/llvm21/bin/llvm-spirv --version
for file in lib/cmake/llvm/LLVMConfig.cmake include/llvm/IR/Module.h \
            bin/clang-offload-bundler bin/llvm-link bin/opt bin/llvm-spirv; do
    test -f "$LLVM_DIR/$file"
done
test -f /usr/include/level_zero/ze_api.h
python3 -c 'import yaml'
ninja --version
echo 'cmake_minimum_required(VERSION 3.28)' > "$RUNNER_TEMP/version.cmake"
cmake -P "$RUNNER_TEMP/version.cmake"
clinfo > "$RUNNER_TEMP/clinfo"
grep -iE 'Platform Version.*PoCL 7\.2([^0-9]|$).*LLVM 21\.' "$RUNNER_TEMP/clinfo"
grep -iE 'IL version.*SPIR-V_1\.' "$RUNNER_TEMP/clinfo"

clang++ -std=c++17 -fopenmp "$(dirname "$0")/smoke.cpp" -lOpenCL -lze_loader -o "$RUNNER_TEMP/probe"
cd "$RUNNER_TEMP"
echo 'kernel void write_value(global int *out) { *out = 42; }' > probe.cl
clang -target spir64-unknown-unknown -cl-std=CL1.2 -emit-llvm -c probe.cl -o probe.bc
llc -mtriple=spirv64v1.3-unknown-unknown -filetype=obj probe.bc -o native.spv
llvm-spirv --spirv-max-version=1.3 probe.bc -o translator.spv
for producer in native translator; do
    echo "Testing $producer SPIR-V on PoCL"
    ./probe "$producer.spv"
done
