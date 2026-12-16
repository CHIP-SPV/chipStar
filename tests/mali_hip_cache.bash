#!/bin/bash
# Offline. Requires clang++ with AArch64 and SPIRV, CMake and Ninja.
set -euo pipefail
here=$(cd "$(dirname "$0")/../scripts/cross-aarch64" && pwd)
if [[ -z ${CXX:-} && -x /opt/homebrew/opt/llvm/bin/clang-offload-packager ]]; then
  # Apple's clang++ lacks the offload packager.
  CXX=/opt/homebrew/opt/llvm/bin/clang++
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir src
cat > src/CMakeLists.txt <<'EOF'
cmake_minimum_required(VERSION 3.22)
project(probe LANGUAGES CXX)
set(CMAKE_CXX_COMPILER "${CMAKE_BINARY_DIR}/bin/hipcc")
configure_file(config.in config.h @ONLY)
add_library(probe OBJECT probe.cc)
target_include_directories(probe PRIVATE ${CMAKE_BINARY_DIR})
target_compile_options(probe PRIVATE -nogpuinc -nogpulib --offload=spirv64v1.3-unknown-chipstar
  --offload-new-driver -fgpu-rdc -gdwarf-4 -Xclang=-fdepfile-entry=stamp)
EOF
echo '#define CHIP_INSTALL_DIR "@CMAKE_INSTALL_PREFIX@"' > src/config.in
cat > src/probe.cc <<'EOF'
#include "config.h"
#ifdef __HIP_DEVICE_COMPILE__
#include "device.h"
__attribute__((device)) int device() { return VALUE; }
#else
int host() { return 7; }
const char *source = __FILE__;
#endif
EOF
echo '#define VALUE 11' > src/device.h

# Exercise the command shape of Catch2 (hipcc, no explicit -xhip). Keep a
# compiler-only dependency to catch overwriting -MD output on misses.
cat > hipcc <<'EOF'
#!/bin/bash
set -e
"$PROBE_CLANG" -xhip "$@"
if [[ ${EXTRA_DEP:-} && " $* " != *' -E '* ]]; then
  echo 'CMakeFiles/probe.dir/probe.cc.o: compiler-input' >> CMakeFiles/probe.dir/probe.cc.o.d
fi
EOF
chmod +x hipcc
export PROBE_CLANG=${CXX:-clang++}
mkdir -p tools/bin tools/lib/hip-device-lib tools/share
cp hipcc tools/bin/hipcc
cp hipcc tools/bin/hipcc.bin
cp hipcc tools/bin/hipconfig.bin
echo plugin > tools/lib/libLLVMHipSpvPasses.so
echo device > tools/lib/hip-device-lib/hipspv.bc
echo "HIP_PATH=$work/cross" > tools/share/.hipInfo
# Run the lane's own stamp and post-swap fingerprint, including image and flags.
HERE=$here SRC=$here/../.. CROSS=$work/cross CROSS_IMAGE=sha256:abc INTEGRATED_SPIRV=ON
sed -n '/^STAMP=/,/^  git .*sha256sum)/p; /^export HIPCC_.*FLAGS_APPEND=/p; /^  tools=$(cd /,/^  export MALI_CACHE_KEY=/p' \
  "$here/cross-chipstar.sh" > key.sh
export CMAKE_CXX_COMPILER_LAUNCHER="python3;$here/hip-object-cache.py;$work"
obj=cross/CMakeFiles/probe.dir/probe.cc.o
source_dir=src
build() {
  # Fresh hosted workspace, same container paths, new salami prefix.
  rm -rf cross previous
  : > hits
  if [[ -d objects ]]; then mv objects previous; fi
  mkdir objects
  cp -R tools cross
  echo "HIP_VERSION_GITHASH=$1" > cross/bin/.hipVersion
  source key.sh
  : "${MALI_CACHE_KEY:?missing tool fingerprint}"
  cmake -G Ninja -S "$source_dir" -B cross -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_CXX_COMPILER="$PROBE_CLANG" -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY -DCMAKE_INSTALL_PREFIX="/stage/$1" >/dev/null
  touch cross/stamp cross/compiler-input
  ninja -C cross
  test -s "$obj"
  ninja -C cross -t deps > deps
  grep -q 'stamp' deps
}

EXTRA_DEP=1 build compiler-only
grep -q 'compiler-input' deps
test -z "$(find objects -type f)"
build cold
grep -q 'device.h' deps
cp "$obj" original
build warm
cmp original "$obj"
test -s hits
grep -q 'device.h' deps
for entry in objects/*; do echo corrupt > "$entry"; done
build corrupt
test ! -s hits
cmp original "$obj"
echo '#define VALUE 12' > src/device.h
build device-change
test ! -s hits
if cmp -s original "$obj"; then echo 'stale device object'; exit 1; fi
export CXXFLAGS=-DNEW_FLAG
build flags
test ! -s hits
echo changed >> tools/lib/libLLVMHipSpvPasses.so
build plugin
test ! -s hits
echo changed >> tools/bin/hipcc.bin
build driver
test ! -s hits
echo changed >> tools/lib/hip-device-lib/hipspv.bc
build bitcode
test ! -s hits
echo 'HIP_ARCH=spirv' >> tools/share/.hipInfo
build hipinfo
test ! -s hits
CROSS_IMAGE=sha256:def
build image
test ! -s hits
INTEGRATED_SPIRV=OFF
build variant
test ! -s hits
mv src other
source_dir=other
build new-path
test ! -s hits
grep -aq "$work/other/probe.cc" "$obj"
mv other src
source_dir=src
echo 'const char *path = CHIP_INSTALL_DIR;' >> src/probe.cc
build first
build second
test ! -s hits
grep -aq /stage/second "$obj"
echo '#error must not reuse' >> src/device.h
touch cross/stamp
if ninja -C cross > log 2>&1; then echo 'ignored compile failure'; exit 1; fi
grep -q 'must not reuse' log
echo PASSED
