// hipStreamIsCapturing returned hipErrorNotSupported (chipStar#2861).
#include <hip/hip_runtime.h>
#include <iostream>

static int expect(hipStream_t Stream, hipError_t WantErr,
                  hipStreamCaptureStatus Want, const char *When) {
  hipStreamCaptureStatus Status = hipStreamCaptureStatusInvalidated;
  hipError_t Err = hipStreamIsCapturing(Stream, &Status);
  if (Err == WantErr && (Err != hipSuccess || Status == Want))
    return 0;
  std::cout << "FAIL: " << When << ": " << hipGetErrorString(Err) << ", status "
            << Status << "\n";
  return 1;
}

int main() {
  hipStream_t Stream;
  if (hipStreamCreate(&Stream) != hipSuccess)
    return 1;

  int Failed = expect(Stream, hipSuccess, hipStreamCaptureStatusNone, "before");
  Failed |= expect(nullptr, hipSuccess, hipStreamCaptureStatusNone, "null");

  if (hipStreamBeginCapture(Stream, hipStreamCaptureModeGlobal) != hipSuccess)
    return 1;
  Failed |= expect(Stream, hipSuccess, hipStreamCaptureStatusActive, "during");
  Failed |= expect(nullptr, hipErrorStreamCaptureImplicit,
                   hipStreamCaptureStatusNone, "null during");

  hipGraph_t Graph;
  if (hipStreamEndCapture(Stream, &Graph) != hipSuccess)
    return 1;
  Failed |= expect(Stream, hipSuccess, hipStreamCaptureStatusNone, "after");

  if (hipGraphDestroy(Graph) != hipSuccess ||
      hipStreamDestroy(Stream) != hipSuccess)
    return 1;
  if (!Failed)
    std::cout << "PASSED\n";
  return Failed;
}
