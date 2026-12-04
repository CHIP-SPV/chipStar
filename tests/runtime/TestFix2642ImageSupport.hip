// hipDeviceAttributeImageSupport must agree with whether texture creation works.
// https://github.com/CHIP-SPV/chipStar/issues/2642
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

int main() {
  int Supported = -1;
  if (hipDeviceGetAttribute(&Supported, hipDeviceAttributeImageSupport, 0) !=
      hipSuccess) {
    printf("FAIL: hipDeviceGetAttribute\n");
    return 1;
  }
  float *Dev;
  if (hipMalloc(&Dev, 16 * sizeof(float)) != hipSuccess) {
    printf("FAIL: hipMalloc\n");
    return 1;
  }
  hipResourceDesc Res;
  memset(&Res, 0, sizeof(Res));
  Res.resType = hipResourceTypeLinear;
  Res.res.linear.devPtr = Dev;
  Res.res.linear.desc =
      hipCreateChannelDesc(32, 0, 0, 0, hipChannelFormatKindFloat);
  Res.res.linear.sizeInBytes = 16 * sizeof(float);
  hipTextureDesc Tex;
  memset(&Tex, 0, sizeof(Tex));
  Tex.readMode = hipReadModeElementType;
  hipTextureObject_t Obj = 0;
  bool Created = hipCreateTextureObject(&Obj, &Res, &Tex, nullptr) == hipSuccess;
  if (Created)
    (void)hipDestroyTextureObject(Obj);
  (void)hipFree(Dev);
  if ((Supported == 1) != Created) {
    printf("FAIL: ImageSupport=%d but texture creation %s\n", Supported,
           Created ? "succeeded" : "failed");
    return 1;
  }
  printf("PASS\n");
  return 0;
}
