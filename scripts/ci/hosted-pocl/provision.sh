#!/usr/bin/env bash
# Run only on a fresh ubuntu-24.04 x64 runner.
set -euo pipefail
[[ ${RUNNER_ENVIRONMENT:-} == github-hosted && ${RUNNER_ARCH:-} == X64 ]] || {
    echo "Requires a disposable GitHub-hosted x64 runner" >&2
    exit 1
}
export LC_ALL=C SOURCE_DATE_EPOCH=0
prefix=/opt/chipstar-pocl
llvm=$prefix/llvm
root=$PWD
work=$RUNNER_TEMP/pocl-build
jobs=$(nproc)
sudo install -d -o "$(id -u)" -g "$(id -g)" "$prefix"
mkdir "$llvm" "$prefix/debs" "$work"
cp scripts/ci/hosted-pocl/{env,install}.sh "$prefix/"
cd "$work"

fetch() {
    local repo=$1 dir=$2 rev=$3
    git init -q "$dir"
    git -C "$dir" fetch --no-tags --depth=1 "https://github.com/$repo.git" "$rev"
    git -C "$dir" checkout -q --detach "$rev"
    test "$(git -C "$dir" rev-parse HEAD)" = "$(git -C "$dir" rev-parse "$rev^{commit}")"
    echo "$repo $rev" >> "$prefix/sources.txt"
}

if [[ $MALI_RESULT == success ]]; then
    bash "$root/scripts/ci/hosted-pocl/extract-llvm.sh" "$RUNNER_TEMP/mali/image.tar.zst" "$llvm"
    (cd "$RUNNER_TEMP/mali" && sha256sum image.tar.zst) >> "$prefix/sources.txt"
else
    # Match image-llvm.sh, including the HIPSPV driver backport missing from stock 23.
    # Pin the translator too. configure_llvm.sh normally follows llvm_release_230.
    # Free space for the monorepo and LLVM build tree on this disposable VM.
    sudo rm -rf -- /usr/local/lib/android
    fetch llvm/llvm-project llvm-project 85ac560262434c9ccfc0c183ec22d4138ed647fb
    git -C llvm-project apply "$root"/llvm-patches/llvm-23/llvm/*.patch
    fetch KhronosGroup/SPIRV-LLVM-Translator llvm-project/llvm/projects/SPIRV-LLVM-Translator \
        75fe29c7b6157648660d3e3b8b2eb4b9ea19fd39
    cmake -S llvm-project/llvm -B llvm-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$llvm" -DLLVM_ENABLE_PROJECTS=clang \
        '-DLLVM_TARGETS_TO_BUILD=X86;SPIRV' -DLLVM_ENABLE_ASSERTIONS=ON \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF \
        -DLLVM_LINK_LLVM_DYLIB=ON -DLLVM_BUILD_LLVM_DYLIB=ON \
        -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_PARALLEL_LINK_JOBS=1
    ninja -C llvm-build -j"$jobs" install
fi
test "$("$llvm/bin/llvm-config" --version)" = 23.1.2
"$llvm/bin/llvm-config" --targets-built | grep -w SPIRV
"$llvm/bin/llvm-spirv" --version

# Remember the clean runner package set so build dependencies cannot hide
# missing runtime dependencies during the archive test.
installed() {
    dpkg-query -W -f='${db:Status-Status} ${binary:Package}\n' | awk '$1=="installed" {print $2}' | sort
}
installed > before

# Authenticate apt.llvm.org independently of the runner's installed toolchains.
curl -fsSL --retry 4 https://apt.llvm.org/llvm-snapshot.gpg.key -o llvm.asc
test "$(gpg --show-keys --with-colons llvm.asc | awk -F: '$1=="fpr" {print $10; exit}')" \
    = 6084F3CF814B57C1CF12EFD515CF4D18AF4F7421
sudo install -m644 llvm.asc /usr/share/keyrings/chipstar-llvm.asc
echo 'deb [arch=amd64 signed-by=/usr/share/keyrings/chipstar-llvm.asc] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main' \
    | sudo tee /etc/apt/sources.list.d/chipstar-llvm.list
sudo apt-get update -o Acquire::Retries=3 -o APT::Update::Error-Mode=any
version='1:21.1.8~++20251221032922+2078da43e25a-1~exp1~20251221153059.70'
sudo apt-get install -y --no-install-recommends \
    "clang-21=$version" "llvm-21-dev=$version" "libclang-21-dev=$version" "libclang-cpp21-dev=$version" \
    libltdl-dev libhwloc-dev ocl-icd-opencl-dev opencl-headers \
    libncurses-dev zlib1g-dev libzstd-dev libxml2-dev libedit-dev libffi-dev \
    pkg-config cmake ninja-build
test "$(llvm-config-21 --version)" = 21.1.8

# Carry the signed repository's exact binary packages in the archive. Consumers
# need only Ubuntu mirrors, even when the LLVM repository changes or disappears.
runtime=(clang-21 llvm-21 llvm-21-linker-tools llvm-21-runtime libllvm21
         libclang1-21 libclang-cpp21 libclang-common-21-dev)
(cd "$prefix/debs" && apt-get download "${runtime[@]/%/=$version}")
echo "apt.llvm.org/noble llvm-toolchain-noble-21 $version" >> "$prefix/sources.txt"
apt-get download "libomp-21-dev=$version" "libomp5=$version"
for deb in libomp*.deb; do dpkg-deb -x "$deb" omp; done
sudo mv /etc/apt/sources.list.d/chipstar-llvm.list "$work/"

# image-llvm.sh builds Clang without OpenMP. Supply the header and matching CPU
# runtime in the relocated SDK, where clang++ -fopenmp searches by default.
cp "$(find omp -type f -name omp.h)" "$llvm/lib/clang/23/include/"
cp "$(find omp -type f -name 'libomp*.so.5*' -print -quit)" "$llvm/lib/libomp.so.5"
ln -s libomp.so.5 "$llvm/lib/libomp.so"

# PoCL needs a reverse translator built against its own LLVM, independent of
# chipStar's LLVM 23. Use the header revision selected by the pinned translator.
reader=$prefix/llvm21
fetch KhronosGroup/SPIRV-LLVM-Translator translator21 e5c9ade75506df87a8a283dda1e136ad81355e75
cmake -S translator21 -B translator-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$reader" -DLLVM_DIR="$(llvm-config-21 --cmakedir)" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DLLVM_SPIRV_INCLUDE_TESTS=OFF -DLLVM_LINK_LLVM_DYLIB=ON -DBUILD_SHARED_LIBS=OFF
ninja -C translator-build -j"$jobs" install
export PATH="$reader/bin:/usr/lib/llvm-21/bin:$PATH"
"$reader/bin/llvm-spirv" --version
# Ship the linker without exposing Ubuntu's SPIRV-Tools CMake package to chipStar.
apt-get download spirv-tools
sha256sum spirv-tools_*.deb >> "$prefix/sources.txt"
dpkg-deb -x spirv-tools_*.deb spirv-tools
cp spirv-tools/usr/bin/spirv-link "$reader/bin/"
"$reader/bin/spirv-link" --version

fetch pocl/pocl pocl 888c9774b94590fff1afef003154ca2c0ea66605
# #2361 fixes use-after-free of USM shadows. Include the parent for the diff.
fix=c62a9efdb8e14d1ce02cd0077e8f039a288359f8
git -C pocl fetch --no-tags --depth=2 https://github.com/pocl/pocl.git "$fix"
git -C pocl cherry-pick --no-commit "$fix"
echo "pocl/pocl#2361 $fix" >> "$prefix/sources.txt"

# Keep GNUInstallDirs from redirecting /opt configuration into /etc/opt.
cmake -S pocl -B pocl-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix/pocl" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_SYSCONFDIR="$prefix/pocl/etc" \
    -DPOCL_INSTALL_ICD_VENDORDIR="$prefix/pocl/etc/OpenCL/vendors" \
    -DWITH_LLVM_CONFIG=/usr/bin/llvm-config-21 -DCMAKE_PREFIX_PATH="$reader" \
    -DHOST_LLVM_SPIRV:FILEPATH="$reader/bin/llvm-spirv" -DHOST_SPIRV_LINK:FILEPATH="$reader/bin/spirv-link" \
    -DLLVM_SPIRV_LIB:FILEPATH="$reader/lib/libLLVMSPIRVLib.a" -DLLVM_SPIRV_INCLUDEDIR:PATH="$reader/include/LLVMSPIRVLib" \
    -DENABLE_HOST_CPU_DEVICES=ON -DKERNELLIB_HOST_CPU_VARIANTS=distro \
    -DENABLE_ICD=ON -DENABLE_SPIRV=ON -DSTATIC_LLVM=OFF \
    -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_CUDA=OFF -DENABLE_LEVEL0=OFF \
    | tee pocl-configure.log
grep -Fx -- "-- POCL_INSTALL_ICD_VENDORDIR: $prefix/pocl/etc/OpenCL/vendors" pocl-configure.log
grep -Ex -- '-- HOST_CPU_ENABLE_SPIRV: (ON|1|TRUE)' pocl-configure.log
ninja -C pocl-build -j"$jobs" install
test -s "$prefix/pocl/etc/OpenCL/vendors/pocl.icd"
cat "$prefix/sources.txt"

# Remove only packages added by this recipe. The next step reinstalls from
# the tarball and Ubuntu with apt.llvm.org disabled, just like the CPU jobs.
installed > after
comm -13 before after | xargs -r sudo apt-get -y purge
