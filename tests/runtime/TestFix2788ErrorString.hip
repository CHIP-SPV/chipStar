// https://github.com/CHIP-SPV/chipStar/issues/2788: hipGetErrorString must
// return a description ("invalid argument"), not the enum name.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

int main() {
  int Fail = 0;
  const hipError_t Codes[] = {hipSuccess, hipErrorInvalidValue,
                              hipErrorOutOfMemory, hipErrorNotSupported};
  for (hipError_t E : Codes)
    if (!strcmp(hipGetErrorString(E), hipGetErrorName(E))) {
      printf("FAIL: string equals name for %s\n", hipGetErrorName(E));
      Fail = 1;
    }
  if (strcmp(hipGetErrorString(hipErrorInvalidValue), "invalid argument")) {
    printf("FAIL: got '%s'\n", hipGetErrorString(hipErrorInvalidValue));
    Fail = 1;
  }
  // 998 is an unassigned code inside the enum's range.
  if (strcmp(hipGetErrorString(static_cast<hipError_t>(998)), "unknown error")) {
    printf("FAIL: unassigned code\n");
    Fail = 1;
  }
  if (strcmp(hipGetErrorString(hipErrorStreamCaptureInvalidated),
             "operation failed due to a previous error during capture")) {
    printf("FAIL: got '%s'\n",
           hipGetErrorString(hipErrorStreamCaptureInvalidated));
    Fail = 1;
  }
  if (!Fail)
    printf("PASS\n");
  return Fail;
}
