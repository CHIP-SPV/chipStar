#!/usr/bin/env bash
# https://github.com/CHIP-SPV/chipStar/issues/2621: a texture call left in a
# noinline function must fail the compile; an unused external helper (deleted
# before the check) must not. Calling it from the kernel would hit #2580.
set -u
out=/tmp/TestFix2621NoinlineTexture.$$.out
trap 'rm -f "$out"' EXIT
hipcc=@CMAKE_BINARY_DIR@/bin/hipcc
src=@CMAKE_CURRENT_SOURCE_DIR@/TestFix2621NoinlineTexture.hip

"$hipcc" -O2 -c -DHELPER_ATTR=__noinline__ "$src" -o /dev/null > "$out" 2>&1
rc=$?
cat "$out"
test $rc -ne 0 || { echo "FAIL: noinline compile succeeded"; exit 1; }
if grep -Eq "UNREACHABLE|Assertion .* failed|PLEASE submit a bug report" "$out"; then
  echo "FAIL: crash signature"; exit 1
fi
grep -q "unsupported HIP texture function call in .*fetchHelper" "$out" ||
  { echo "FAIL: diagnostic missing"; exit 1; }

"$hipcc" -O2 -c -DHELPER_ATTR= -DNO_CALL "$src" -o /dev/null || { echo "FAIL: unused helper rejected"; exit 1; }
echo "PASSED"
