#include <cuda_runtime.h>

static_assert(cudaErrorPeerAccessAlreadyEnabled == 704, "");
static_assert(cudaErrorHostMemoryAlreadyRegistered == 712, "");
static_assert(cudaErrorHostMemoryNotRegistered == 713, "");
static_assert(cudaErrorCooperativeLaunchTooLarge == 720, "");
