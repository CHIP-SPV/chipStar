#!/bin/bash
# HIPCC_LINK_FLAGS_APPEND must reach the link command
set -eu

OUT_DIR=@CMAKE_CURRENT_BINARY_DIR@/@TEST_NAME@.d
HIPCC=@CMAKE_BINARY_DIR@/bin/hipcc

mkdir -p ${OUT_DIR}
cd ${OUT_DIR}
echo 'int f(void) { return 1; }' > f.c

HIPCC_LINK_FLAGS_APPEND="-Wl,-rpath,/hipcc-link-flags-append" ${HIPCC} -shared -fPIC f.c -o libappend.so
grep -aq /hipcc-link-flags-append libappend.so
