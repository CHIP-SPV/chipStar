#!/bin/bash
# Kernels only in a -fgpu-rdc static library must run when main has no device code (#3109).
set -eu

OUT_DIR="@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.d"
HIPCC="@CMAKE_BINARY_DIR@/bin/hipcc"
mkdir -p "${OUT_DIR}"
cd "${OUT_DIR}"

cat > lib.hip <<'SRC'
#include <hip/hip_runtime.h>
__global__ void set(int *P) { *P = 42; }
int run() {
  int *P = nullptr, R = 0;
  (void)hipMalloc(&P, 4);
  (void)hipMemset(P, 0, 4);
  set<<<1, 1>>>(P);
  (void)hipMemcpy(&R, P, 4, hipMemcpyDeviceToHost);
  return R;
}
SRC
cat > main.cpp <<'SRC'
int run();
int main() { return run() == 42 ? 0 : 1; }
SRC

@CMAKE_CXX_COMPILER@ -c main.cpp -o main.o
${HIPCC} -fgpu-rdc -c lib.hip -o lib.o
ar rcs lib.a lib.o
${HIPCC} -fgpu-rdc main.o lib.a -o app
./app
