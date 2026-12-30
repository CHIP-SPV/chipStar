#include <cuda_runtime.h>

// Each added name must have its CUDA 12.0 number.
static_assert(cudaErrorCudartUnloading == 4, "");
static_assert(cudaErrorInvalidHostPointer == 16, "");
static_assert(cudaErrorInvalidTexture == 18, "");
static_assert(cudaErrorInvalidTextureBinding == 19, "");
static_assert(cudaErrorInvalidChannelDescriptor == 20, "");
static_assert(cudaErrorAddressOfConstant == 22, "");
static_assert(cudaErrorTextureFetchFailed == 23, "");
static_assert(cudaErrorTextureNotBound == 24, "");
static_assert(cudaErrorSynchronizationError == 25, "");
static_assert(cudaErrorInvalidFilterSetting == 26, "");
static_assert(cudaErrorInvalidNormSetting == 27, "");
static_assert(cudaErrorMixedDeviceExecution == 28, "");
static_assert(cudaErrorNotYetImplemented == 31, "");
static_assert(cudaErrorMemoryValueTooLarge == 32, "");
static_assert(cudaErrorStubLibrary == 34, "");
static_assert(cudaErrorCallRequiresNewerDriver == 36, "");
static_assert(cudaErrorInvalidSurface == 37, "");
static_assert(cudaErrorDuplicateVariableName == 43, "");
static_assert(cudaErrorDuplicateTextureName == 44, "");
static_assert(cudaErrorDuplicateSurfaceName == 45, "");
static_assert(cudaErrorIncompatibleDriverContext == 49, "");
static_assert(cudaErrorLaunchMaxDepthExceeded == 65, "");
static_assert(cudaErrorLaunchFileScopedTex == 66, "");
static_assert(cudaErrorLaunchFileScopedSurf == 67, "");
static_assert(cudaErrorSyncDepthExceeded == 68, "");
static_assert(cudaErrorLaunchPendingCountExceeded == 69, "");
static_assert(cudaErrorDeviceNotLicensed == 102, "");
static_assert(cudaErrorSoftwareValidityNotEstablished == 103, "");
static_assert(cudaErrorStartupFailure == 127, "");
static_assert(cudaErrorInvalidKernelImage == 200, "");
static_assert(cudaErrorDeviceUninitialized == 201, "");
static_assert(cudaErrorUnmapBufferObjectFailed == 206, "");
static_assert(cudaErrorNoKernelImageForDevice == 209, "");
static_assert(cudaErrorECCUncorrectable == 214, "");
static_assert(cudaErrorDeviceAlreadyInUse == 216, "");
static_assert(cudaErrorInvalidPtx == 218, "");
static_assert(cudaErrorNvlinkUncorrectable == 220, "");
static_assert(cudaErrorJitCompilerNotFound == 221, "");
static_assert(cudaErrorUnsupportedPtxVersion == 222, "");
static_assert(cudaErrorJitCompilationDisabled == 223, "");
static_assert(cudaErrorUnsupportedExecAffinity == 224, "");
static_assert(cudaErrorSymbolNotFound == 500, "");
static_assert(cudaErrorLaunchTimeout == 702, "");
static_assert(cudaErrorLaunchIncompatibleTexturing == 703, "");
static_assert(cudaErrorTooManyPeers == 711, "");
static_assert(cudaErrorHardwareStackError == 714, "");
static_assert(cudaErrorIllegalInstruction == 715, "");
static_assert(cudaErrorMisalignedAddress == 716, "");
static_assert(cudaErrorInvalidAddressSpace == 717, "");
static_assert(cudaErrorInvalidPc == 718, "");
static_assert(cudaErrorNotPermitted == 800, "");
static_assert(cudaErrorSystemNotReady == 802, "");
static_assert(cudaErrorSystemDriverMismatch == 803, "");
static_assert(cudaErrorCompatNotSupportedOnDevice == 804, "");
static_assert(cudaErrorMpsConnectionFailed == 805, "");
static_assert(cudaErrorMpsRpcFailure == 806, "");
static_assert(cudaErrorMpsServerNotReady == 807, "");
static_assert(cudaErrorMpsMaxClientsReached == 808, "");
static_assert(cudaErrorMpsMaxConnectionsReached == 809, "");
static_assert(cudaErrorMpsClientTerminated == 810, "");
static_assert(cudaErrorCdpNotSupported == 811, "");
static_assert(cudaErrorCdpVersionMismatch == 812, "");
static_assert(cudaErrorTimeout == 909, "");
static_assert(cudaErrorExternalDevice == 911, "");
static_assert(cudaErrorInvalidClusterSize == 912, "");
static_assert(cudaErrorApiFailureBase == 10000, "");

// A switch over HIP-mapped and added codes must not warn (-Werror=switch).
int f(cudaError_t E) {
  switch (E) {
  case cudaErrorLaunchTimeout:
  case cudaErrorInvalidHostPointer:
  case cudaErrorTimeout:
    return 1;
  default:
    return 0;
  }
}
