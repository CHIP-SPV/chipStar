#include <cuda_runtime.h>

// Same spelling as CUDA 12.0's cudaDeviceAttr enum.
#define SAME(CUDA, HIP) static_assert((int)(CUDA) == (int)(HIP), "")

SAME(cudaDevAttrPciDomainId, hipDeviceAttributePciDomainId);
SAME(cudaDevAttrGlobalMemoryBusWidth, hipDeviceAttributeMemoryBusWidth);
SAME(cudaDevAttrMaxBlocksPerMultiprocessor,
     hipDeviceAttributeMaxBlocksPerMultiProcessor);
SAME(cudaDevAttrMaxPersistingL2CacheSize,
     hipDeviceAttributePersistingL2CacheMaxSize);
SAME(cudaDevAttrMaxSurface2DLayeredWidth,
     hipDeviceAttributeMaxSurface2DLayered);
SAME(cudaDevAttrMaxTexture2DLinearWidth, hipDeviceAttributeMaxTexture2DLinear);
SAME(cudaDevAttrMaxTexture1DMipmappedWidth,
     hipDeviceAttributeMaxTexture1DMipmap);
SAME(cudaDevAttrMaxTexture3DWidthAlt, hipDeviceAttributeMaxTexture3DAlt);
SAME(cudaDevAttrHostRegisterSupported, hipDeviceAttributeHostRegisterSupported);
SAME(cudaDevAttrMemoryPoolsSupported, hipDeviceAttributeMemoryPoolsSupported);
SAME(cudaDevAttrMemoryPoolSupportedHandleTypes,
     hipDeviceAttributeMemoryPoolSupportedHandleTypes);
