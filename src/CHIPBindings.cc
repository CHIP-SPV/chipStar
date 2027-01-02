/*
 * Copyright (c) 2021-22 chipStar developers
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/**
 * @file CHIPBindings.hh
 * @author Paulius Velesko (pvelesko@pglc.io)
 * @brief Implementations of the HIP API functions using the CHIP interface
 * providing basic functionality such hipMemcpy, host and device function
 * registration, hipLaunchByPtr, etc.
 * These functions operate on base CHIP class pointers allowing for backend
 * selection at runtime and backend-specific implementations are done by
 * inheriting from base CHIP classes and overriding virtual member functions.
 * @version 0.1
 * @date 2021-08-19
 *
 * @copyright Copyright (c) 2021
 *
 */
#ifndef CHIP_BINDINGS_H
#define CHIP_BINDINGS_H
#include <unordered_set>
#include <cstddef> // for size_t
#include <errno.h>
#include <fstream>
#include <sys/mman.h>

#include "CHIPBackend.hh"
#include "CHIPBindingsInternal.hh"
#include "CHIPDriver.hh"
#include "CHIPException.hh"
#include "SPVRegister.hh"
#include "Utils.hh"
#include "common.hh"
#include "hip/hip_interop.h"
#include "hip/spirv_hip_runtime.h"
#include "hip/spirv_spt.h"
#include "hipCtx.hh"
#include "hip_conversions.hh"
#include "macros.hh"

#include "spirv-extractor.hh"

#define SVM_ALIGNMENT 128 // TODO Pass as CMAKE Define?

#define GRAPH(x) static_cast<CHIPGraph *>(x)

#define NODE(x) static_cast<CHIPGraphNode *>(x)

#define EXEC(x) static_cast<CHIPGraphExec *>(x)

#define NODES(x) reinterpret_cast<CHIPGraphNode **>(x)

#define DECONST_NODE(x)                                                        \
  static_cast<CHIPGraphNode *>(const_cast<hipGraphNode_t>(x))

#define DECONST_NODES(x)                                                       \
  reinterpret_cast<CHIPGraphNode **>(const_cast<hipGraphNode_t *>(x))

/// True if Graph is non-null and every entry is a distinct node of it.
static bool validDependencies(hipGraph_t Graph, const hipGraphNode_t *Deps,
                              size_t Num) {
  if (!Graph || (Num && !Deps) || Num > GRAPH(Graph)->getNodes().size())
    return false;
  for (size_t i = 0; i < Num; i++)
    if (!GRAPH(Graph)->findNode(NODE(Deps[i])) ||
        std::find(Deps, Deps + i, Deps[i]) != Deps + i)
      return false;
  return true;
}

/// Check 'Kind' is valid for the target device. Throw an exception if not.
static void checkMemcpyKind(chipstar::Device &Dev, hipMemcpyKind Kind) {
  if (static_cast<unsigned>(Kind) > hipMemcpyDefault &&
      Kind != hipMemcpyDeviceToDeviceNoCU)
    CHIPERR_LOG_AND_THROW("Invalid memcpy direction.",
                          hipErrorInvalidMemcpyDirection);
  if (Kind == hipMemcpyDefault && !Dev.canInferMemcpyDirection())
    CHIPERR_LOG_AND_THROW(
        "Can't determine copy direction without unified virtual addressing.",
        hipErrorInvalidMemcpyDirection);
}

hipError_t hipModuleGetTexRef(textureReference **texRef, hipModule_t hmod,
                              const char *name) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipFreeArray(hipArray *Array);

hipError_t hipFuncSetSharedMemConfig(const void *func,
                                     hipSharedMemConfig config) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipStreamAttachMemAsync(hipStream_t stream, void *dev_ptr,
                                   size_t length, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMallocMipmappedArray(hipMipmappedArray_t *mipmappedArray,
                                   const struct hipChannelFormatDesc *desc,
                                   struct hipExtent extent,
                                   unsigned int numLevels, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDeviceGetGraphMemAttribute(int device,
                                         hipGraphMemAttributeType attr,
                                         void *value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDeviceGraphMemTrim(int device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDeviceSetGraphMemAttribute(int device,
                                         hipGraphMemAttributeType attr,
                                         void *value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

// hipGetErrorName answers "hipErrorUnknown" for codes it does not recognize.
static bool isKnownError(hipError_t Err) {
  return Err == hipErrorUnknown ||
         strcmp(hipGetErrorName(Err), "hipErrorUnknown") != 0;
}

hipError_t hipDrvGetErrorName(hipError_t hipError, const char **errorString) {
  if (!errorString)
    RETURN(hipErrorInvalidValue);
  bool Known = isKnownError(hipError);
  *errorString = Known ? hipGetErrorName(hipError) : nullptr;
  RETURN(Known ? hipSuccess : hipErrorInvalidValue);
}

hipError_t hipDrvGetErrorString(hipError_t hipError, const char **errorString) {
  if (!errorString)
    RETURN(hipErrorInvalidValue);
  bool Known = isKnownError(hipError);
  *errorString = Known ? hipGetErrorString(hipError) : nullptr;
  RETURN(Known ? hipSuccess : hipErrorInvalidValue);
}

hipError_t hipFreeMipmappedArray(hipMipmappedArray_t mipmappedArray) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipFuncSetAttribute(const void *func, hipFuncAttribute attr,
                               int value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGetMipmappedArrayLevel(hipArray_t *levelArray,
                                     hipMipmappedArray_const_t mipmappedArray,
                                     unsigned int level) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGraphAddMemAllocNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                   const hipGraphNode_t *pDependencies,
                                   size_t numDependencies,
                                   hipMemAllocNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);
  if (!graph)
    RETURN(hipErrorInvalidValue);
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGraphAddMemFreeNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                  const hipGraphNode_t *pDependencies,
                                  size_t numDependencies, void *dptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);
  if (!graph)
    RETURN(hipErrorInvalidValue);
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGraphDebugDotPrint(hipGraph_t graph, const char *path,
                                 unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!graph || !path)
    RETURN(hipErrorInvalidValue);
  std::ofstream Out(path);
  if (!Out)
    RETURN(hipErrorOperatingSystem);
  GRAPH(graph)->writeDot(Out, flags);
  Out.close();
  RETURN(Out.good() ? hipSuccess : hipErrorOperatingSystem);
  CHIP_CATCH
}

static CHIPGraphNodeKernel *asKernelNode(hipGraphNode_t hNode) {
  if (!hNode || NODE(hNode)->getType() != hipGraphNodeTypeKernel)
    CHIPERR_LOG_AND_THROW("Not a kernel node", hipErrorInvalidValue);
  return static_cast<CHIPGraphNodeKernel *>(NODE(hNode));
}

hipError_t hipGraphKernelNodeCopyAttributes(hipGraphNode_t hSrc,
                                            hipGraphNode_t hDst) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  asKernelNode(hDst)->Attrs = asKernelNode(hSrc)->Attrs;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphKernelNodeGetAttribute(hipGraphNode_t hNode,
                                          hipKernelNodeAttrID attr,
                                          hipKernelNodeAttrValue *value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(value);
  const auto &Attrs = asKernelNode(hNode)->Attrs;
  switch (attr) {
  case hipKernelNodeAttributeAccessPolicyWindow:
    value->accessPolicyWindow = Attrs.AccessPolicyWindow;
    break;
  case hipKernelNodeAttributeCooperative:
    value->cooperative = Attrs.Cooperative;
    break;
  case hipKernelNodeAttributePriority:
    value->priority = Attrs.Priority;
    break;
  default:
    RETURN(hipErrorInvalidValue);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphKernelNodeSetAttribute(hipGraphNode_t hNode,
                                          hipKernelNodeAttrID attr,
                                          const hipKernelNodeAttrValue *value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(value);
  auto &Attrs = asKernelNode(hNode)->Attrs;
  switch (attr) {
  case hipKernelNodeAttributeAccessPolicyWindow: {
    const auto &W = value->accessPolicyWindow;
    const size_t MaxBytes = Backend->getActiveDevice()->getAttr(
        hipDeviceAttributeAccessPolicyMaxWindowSize);
    if (W.num_bytes > MaxBytes || !(W.hitRatio >= 0 && W.hitRatio <= 1) ||
        (W.missProp != hipAccessPropertyNormal &&
         W.missProp != hipAccessPropertyStreaming))
      RETURN(hipErrorInvalidValue);
    Attrs.AccessPolicyWindow = W;
    break;
  }
  case hipKernelNodeAttributeCooperative:
    Attrs.Cooperative = value->cooperative;
    break;
  case hipKernelNodeAttributePriority:
    Attrs.Priority = value->priority;
    break;
  default:
    RETURN(hipErrorInvalidValue);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemAllocNodeGetParams(hipGraphNode_t node,
                                         hipMemAllocNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGraphMemFreeNodeGetParams(hipGraphNode_t node, void *dptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

/// Resolve hNode to its copy in hGraphExec for hipGraphNodeGetEnabled and
/// hipGraphNodeSetEnabled. The enabled switch is defined for kernel, memcpy
/// and memset nodes only; any other type, and a node that was not part of the
/// graph when hGraphExec was instantiated, is hipErrorInvalidValue.
static CHIPGraphNode *findEnableableExecNode(hipGraphExec_t hGraphExec,
                                             hipGraphNode_t hNode) {
  if (!hGraphExec || !hNode)
    CHIPERR_LOG_AND_THROW("Null hipGraphExec_t or hipGraphNode_t",
                          hipErrorInvalidValue);

  auto *ExecNode = EXEC(hGraphExec)->getExecNode(NODE(hNode));
  if (!ExecNode)
    CHIPERR_LOG_AND_THROW("Node is not part of the instantiated graph",
                          hipErrorInvalidValue);

  switch (ExecNode->getType()) {
  case hipGraphNodeTypeKernel:
  case hipGraphNodeTypeMemcpy:
  case hipGraphNodeTypeMemset:
    break;
  default:
    CHIPERR_LOG_AND_THROW(
        "Only kernel, memcpy and memset nodes can be enabled or disabled",
        hipErrorInvalidValue);
  }
  return ExecNode;
}

/// Validate a graph symbol memcpy node; Ptr is the side that is not Symbol.
static void checkSymbolNodeArgs(const void *Symbol, const void *Ptr,
                                size_t Size, size_t Offset, hipMemcpyKind Kind,
                                hipMemcpyKind HostKind) {
  if (!Symbol)
    CHIPERR_LOG_AND_THROW("Invalid symbol", hipErrorInvalidSymbol);
  if (!Ptr || !Size)
    CHIPERR_LOG_AND_THROW("Null pointer or zero size", hipErrorInvalidValue);
  if (Kind != HostKind && Kind != hipMemcpyDeviceToDevice &&
      Kind != hipMemcpyDefault)
    CHIPERR_LOG_AND_THROW("Invalid memcpy direction",
                          hipErrorInvalidMemcpyDirection);

  // The registered size; asking the device would build the module.
  const SPVModule *Mod = getSPVRegister().getSource(HostPtr(Symbol));
  const SPVVariable *Var = nullptr;
  if (Mod)
    for (const auto &V : Mod->Variables)
      if (V.Ptr == Symbol)
        Var = &V;
  if (!Var)
    CHIPERR_LOG_AND_THROW("Invalid symbol", hipErrorInvalidSymbol);
  if (Offset > Var->Size || Size > Var->Size - Offset)
    CHIPERR_LOG_AND_THROW("Copy has out-of-bounds accesses",
                          hipErrorInvalidValue);

  // DeviceToDevice needs an allocation, not plain host memory or a symbol.
  if (Kind == hipMemcpyDeviceToDevice) {
    for (auto *Dev : Backend->getDevices())
      if (Dev->AllocTracker->getAllocInfo(Ptr))
        return;
    CHIPERR_LOG_AND_THROW("Not a device allocation", hipErrorInvalidValue);
  }
}

/// Resolve hNode to its copy of type Type in hGraphExec for the
/// hipGraphExec*NodeSetParams family. Those update the instantiated graph
/// only, so the copy is what they must touch; the original node is left as it
/// is. A node that was not part of the graph when hGraphExec was instantiated,
/// or one of another type, is hipErrorInvalidValue.
static CHIPGraphNode *findExecNode(hipGraphExec_t hGraphExec,
                                   hipGraphNode_t hNode,
                                   hipGraphNodeType Type) {
  if (!hGraphExec || !hNode)
    CHIPERR_LOG_AND_THROW("Null hipGraphExec_t or hipGraphNode_t",
                          hipErrorInvalidValue);

  auto *ExecNode = EXEC(hGraphExec)->getExecNode(NODE(hNode));
  if (!ExecNode)
    CHIPERR_LOG_AND_THROW("Node is not part of the instantiated graph",
                          hipErrorInvalidValue);

  if (ExecNode->getType() != Type)
    CHIPERR_LOG_AND_THROW("Node is not of the type this API updates",
                          hipErrorInvalidValue);
  return ExecNode;
}

hipError_t hipGraphNodeGetEnabled(hipGraphExec_t hGraphExec,
                                  hipGraphNode_t hNode,
                                  unsigned int *isEnabled) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!isEnabled)
    RETURN(hipErrorInvalidValue);

  *isEnabled = findEnableableExecNode(hGraphExec, hNode)->isEnabled() ? 1 : 0;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphNodeSetEnabled(hipGraphExec_t hGraphExec,
                                  hipGraphNode_t hNode,
                                  unsigned int isEnabled) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  findEnableableExecNode(hGraphExec, hNode)->setEnabled(isEnabled != 0);
  RETURN(hipSuccess);
  CHIP_CATCH
}

// Executable graphs not yet destroyed; guarded by ApiMtx.
static std::set<hipGraphExec_t> LiveGraphExecs;

hipError_t hipGraphUpload(hipGraphExec_t graphExec, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!LiveGraphExecs.count(graphExec))
    RETURN(hipErrorInvalidValue);
  // Upload only pre-stages a launch, and there is nothing to pre-stage.
  Backend->findQueue(static_cast<chipstar::Queue *>(stream));
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipMallocMipmappedArray(hipMipmappedArray_t mipmappedArray,
                                   const struct hipChannelFormatDesc desc,
                                   struct hipExtent extent,
                                   unsigned int numLevels, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemAddressFree(void *devPtr, size_t size) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemAddressReserve(void **ptr, size_t size, size_t alignment,
                                void *addr, unsigned long long flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemCreate(hipMemGenericAllocationHandle_t *handle, size_t size,
                        const hipMemAllocationProp *prop,
                        unsigned long long flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t
hipMemGetAllocationGranularity(size_t *granularity,
                               const hipMemAllocationProp *prop,
                               hipMemAllocationGranularity_flags option) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemMap(void *ptr, size_t size, size_t offset,
                     hipMemGenericAllocationHandle_t handle,
                     unsigned long long flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemPoolExportPointer(hipMemPoolPtrExportData *shareData,
                                   void *ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t
hipMemPoolExportToShareableHandle(void *shareableHandle, hipMemPool_t memPool,
                                  hipMemAllocationHandleType handleType,
                                  unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemPoolImportFromShareableHandle(
    hipMemPool_t *memPool, void *shareableHandle,
    hipMemAllocationHandleType handleType, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemPoolImportPointer(void **ptr, hipMemPool_t memPool,
                                   hipMemPoolPtrExportData *shareData) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemRetainAllocationHandle(hipMemGenericAllocationHandle_t *handle,
                                        void *addr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemUnmap(void *ptr, size_t size) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipSignalExternalSemaphoresAsync(
    const hipExternalSemaphore_t *extSemArray,
    const hipExternalSemaphoreSignalParams *paramsArray,
    unsigned int numExtSems, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(extSemArray, paramsArray);
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t *device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(device);
  chipstar::Device *Device =
      Backend->findQueue(static_cast<chipstar::Queue *>(stream))->getDevice();
  *device = static_cast<hipDevice_t>(Device->getDeviceId());
  return hipSuccess;
  CHIP_CATCH
}

hipError_t hipStreamUpdateCaptureDependencies(hipStream_t stream,
                                              hipGraphNode_t *dependencies,
                                              size_t numDependencies,
                                              unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(stream));
  if (ChipQueue->getCaptureStatus() == hipStreamCaptureStatusNone)
    RETURN(hipErrorIllegalState);

  CHIPGraph *Graph = ChipQueue->getCaptureGraph();
  if ((flags != hipStreamAddCaptureDependencies &&
       flags != hipStreamSetCaptureDependencies) ||
      (numDependencies && !dependencies) ||
      numDependencies > Graph->getNodes().size())
    RETURN(hipErrorInvalidValue);

  std::vector<CHIPGraphNode *> Nodes;
  for (size_t i = 0; i < numDependencies; i++) {
    auto *Node = Graph->findNode(static_cast<CHIPGraphNode *>(dependencies[i]));
    if (!Node)
      RETURN(hipErrorInvalidValue);
    Nodes.push_back(Node);
  }

  if (flags == hipStreamSetCaptureDependencies)
    ChipQueue->removeCaptureDependencies();
  for (auto *Node : Nodes)
    Node->MustJoin = true;
  ChipQueue->addCaptureDependencies(Nodes);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipStreamWaitValue32(hipStream_t stream, void *ptr, uint32_t value,
                                unsigned int flags, uint32_t mask) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipStreamWaitValue64(hipStream_t stream, void *ptr, uint64_t value,
                                unsigned int flags, uint64_t mask) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipStreamWriteValue32(hipStream_t stream, void *ptr, uint32_t value,
                                 unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipStreamWriteValue64(hipStream_t stream, void *ptr, uint64_t value,
                                 unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode *mode) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipWaitExternalSemaphoresAsync(
    const hipExternalSemaphore_t *extSemArray,
    const hipExternalSemaphoreWaitParams *paramsArray, unsigned int numExtSems,
    hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(extSemArray, paramsArray);
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDeviceGetP2PAttribute(int *value, hipDeviceP2PAttr attr,
                                    int srcDevice, int dstDevice) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGetChannelDesc(hipChannelFormatDesc *desc,
                             hipArray_const_t array) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDeviceGetUuid(hipUUID *uuid, hipDevice_t device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!uuid)
    RETURN(hipErrorInvalidValue);

  if (device < 0 || device >= Backend->getNumDevices())
    RETURN(hipErrorInvalidDevice);

  UNIMPLEMENTED(hipErrorNotSupported);

  CHIP_CATCH
}
hipError_t hipDeviceSetLimit(enum hipLimit_t limit, size_t value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (limit != hipLimitStackSize && limit != hipLimitPrintfFifoSize &&
      limit != hipLimitMallocHeapSize)
    RETURN(hipErrorUnsupportedLimit);
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDrvMemcpy3D(const HIP_MEMCPY3D *pCopy) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

static chipstar::AllocationInfo *findAllocInfo(const void *Ptr) {
  for (auto *Dev : Backend->getDevices())
    if (auto *AllocInfo = Dev->AllocTracker->getAllocInfo(Ptr))
      return AllocInfo;
  return nullptr;
}

/// Live array handles, which are not device memory. Guarded by ApiMtx.
static std::unordered_set<const void *> LiveArrays;

static hipError_t hostGetDevicePointer(void **DevPtr, void *HostPtr);

static hipError_t
getPointerAttribute(void *Data, hipPointer_attribute Attribute, void *Ptr) {
  if (Attribute == HIP_POINTER_ATTRIBUTE_MEMORY_TYPE && LiveArrays.count(Ptr)) {
    *static_cast<unsigned *>(Data) = hipMemoryTypeArray;
    return hipSuccess;
  }

  const auto *AllocInfo = findAllocInfo(Ptr);
  if (!AllocInfo)
    return hipErrorInvalidValue;
  const auto &Info = *AllocInfo;
  const char *CharPtr = static_cast<const char *>(Ptr);
  char *HostBase = static_cast<char *>(Info.HostPtr);
  char *DevBase = static_cast<char *>(Info.DevPtr);
  // hipHostRegister'ed memory has separate host and device ranges.
  bool InHost =
      HostBase && CharPtr >= HostBase && CharPtr < HostBase + Info.Size;
  char *Base = InHost ? HostBase : DevBase;
  size_t Offset = CharPtr - Base;

  switch (Attribute) {
  case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE:
    *static_cast<unsigned *>(Data) =
        Info.IsHostRegistered ? hipMemoryTypeHost : Info.MemoryType;
    break;
  case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER:
    // Registered memory gets its device side on the first query.
    if (Info.IsHostRegistered)
      return hostGetDevicePointer(static_cast<void **>(Data), Ptr);
    if (!DevBase)
      return hipErrorInvalidValue;
    *static_cast<void **>(Data) = DevBase + Offset;
    break;
  case HIP_POINTER_ATTRIBUTE_HOST_POINTER:
    if (!HostBase)
      return hipErrorInvalidValue;
    *static_cast<void **>(Data) = HostBase + Offset;
    break;
  case HIP_POINTER_ATTRIBUTE_BUFFER_ID:
    *static_cast<unsigned *>(Data) = Info.BufferId;
    break;
  case HIP_POINTER_ATTRIBUTE_IS_MANAGED:
    *static_cast<bool *>(Data) =
        !Info.IsHostRegistered && (Info.MemoryType == hipMemoryTypeManaged ||
                                   Info.MemoryType == hipMemoryTypeUnified);
    break;
  case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
    *static_cast<int *>(Data) = Info.Device;
    break;
  case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR:
    *static_cast<void **>(Data) = Base;
    break;
  case HIP_POINTER_ATTRIBUTE_RANGE_SIZE:
    *static_cast<unsigned *>(Data) = Info.Size;
    break;
  case HIP_POINTER_ATTRIBUTE_MAPPED:
    *static_cast<bool *>(Data) = DevBase || Info.IsHostRegistered;
    break;
  case HIP_POINTER_ATTRIBUTE_CONTEXT:
  case HIP_POINTER_ATTRIBUTE_P2P_TOKENS:
  case HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS:
  case HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE:
  case HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES:
  case HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE:
  case HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS:
  case HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE:
    return hipErrorNotSupported;
  default:
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

hipError_t hipDrvPointerGetAttributes(unsigned int numAttributes,
                                      hipPointer_attribute *attributes,
                                      void **data, hipDeviceptr_t ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!attributes)
    RETURN(hipErrorInvalidValue);

  if (!data)
    RETURN(hipErrorInvalidValue);

  if (ptr == 0)
    RETURN(hipErrorInvalidValue);

  for (unsigned i = 0; i < numAttributes; i++) {
    if (!data[i])
      RETURN(hipErrorInvalidValue);
    hipError_t Err = getPointerAttribute(data[i], attributes[i], ptr);
    // Unlike the single query, no host pointer is reported as null here.
    if (attributes[i] == HIP_POINTER_ATTRIBUTE_HOST_POINTER &&
        Err != hipSuccess && findAllocInfo(ptr))
      *static_cast<void **>(data[i]) = nullptr;
    else if (Err != hipSuccess)
      RETURN(Err);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

/// Coherency mode of an allocation, following the ROCm answer for the same
/// allocation kinds: device memory is coarse grained, host memory is fine
/// grained unless allocated with hipHostMallocNonCoherent, managed memory
/// (hipMallocManaged, hipHostRegister) is fine grained unless
/// hipMemAdviseSetCoarseGrain is in effect.
static hipMemRangeCoherencyMode
getCoherencyMode(const chipstar::AllocationInfo &AllocInfo) {
  switch (AllocInfo.MemoryType) {
  case hipMemoryTypeHost:
    return AllocInfo.Flags.isNonCoherent() ? hipMemRangeCoherencyModeCoarseGrain
                                           : hipMemRangeCoherencyModeFineGrain;
  case hipMemoryTypeManaged:
  case hipMemoryTypeUnified:
    return AllocInfo.CoarseGrain ? hipMemRangeCoherencyModeCoarseGrain
                                 : hipMemRangeCoherencyModeFineGrain;
  default:
    return hipMemRangeCoherencyModeCoarseGrain;
  }
}

/// True for the attributes that only managed or unified allocations carry.
/// hipMemRangeAttributeCoherencyMode is answered for every tracked allocation.
static bool isManagedOnlyMemRangeAttribute(hipMemRangeAttribute Attribute) {
  return Attribute != hipMemRangeAttributeCoherencyMode;
}

hipError_t hipMemRangeGetAttributes(void **data, size_t *data_sizes,
                                    hipMemRangeAttribute *attributes,
                                    size_t num_attributes, const void *dev_ptr,
                                    size_t count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(data, data_sizes, attributes, dev_ptr);

  // num_attributes of 0 is an error
  if (num_attributes == 0) {
    RETURN(hipErrorInvalidValue);
  }

  // count of 0 is an error
  if (count == 0) {
    RETURN(hipErrorInvalidValue);
  }

  // Find the allocation info - check all devices
  chipstar::AllocationInfo *AllocInfo = nullptr;
  for (auto *Dev : Backend->getDevices()) {
    AllocInfo = Dev->AllocTracker->getAllocInfo(dev_ptr);
    if (AllocInfo)
      break;
  }

  if (!AllocInfo) {
    RETURN(hipErrorInvalidValue);
  }

  bool IsManaged = AllocInfo->MemoryType == hipMemoryTypeManaged ||
                   AllocInfo->MemoryType == hipMemoryTypeUnified;

  // Process each attribute
  for (size_t i = 0; i < num_attributes; ++i) {
    void *AttrData = data[i];
    size_t AttrDataSize = data_sizes[i];
    hipMemRangeAttribute Attr = attributes[i];

    // Validate data size for each attribute
    if (AttrDataSize == 0) {
      RETURN(hipErrorInvalidValue);
    }

    if (!IsManaged && isManagedOnlyMemRangeAttribute(Attr)) {
      RETURN(hipErrorInvalidValue);
    }

    switch (Attr) {
    case hipMemRangeAttributeLastPrefetchLocation: {
      if (AttrDataSize != sizeof(int)) {
        RETURN(hipErrorInvalidValue);
      }
      int *PrefetchLoc = static_cast<int *>(AttrData);
      *PrefetchLoc = AllocInfo->LastPrefetchLocation;
      break;
    }
    case hipMemRangeAttributeReadMostly: {
      if (AttrDataSize != sizeof(int)) {
        RETURN(hipErrorInvalidValue);
      }
      int *ReadMostly = static_cast<int *>(AttrData);
      *ReadMostly = AllocInfo->ReadMostly ? 1 : 0;
      break;
    }
    case hipMemRangeAttributePreferredLocation: {
      if (AttrDataSize != sizeof(int)) {
        RETURN(hipErrorInvalidValue);
      }
      int *PrefLoc = static_cast<int *>(AttrData);
      *PrefLoc = AllocInfo->PreferredLocation;
      break;
    }
    case hipMemRangeAttributeAccessedBy: {
      if ((AttrDataSize % sizeof(int)) != 0) {
        RETURN(hipErrorInvalidValue);
      }
      int *AccessedBy = static_cast<int *>(AttrData);
      size_t MaxDevices = AttrDataSize / sizeof(int);
      size_t NumDevices = std::min(MaxDevices, AllocInfo->AccessedBy.size());
      for (size_t j = 0; j < NumDevices; ++j) {
        AccessedBy[j] = AllocInfo->AccessedBy[j];
      }
      // Fill remaining with hipInvalidDeviceId (-2)
      for (size_t j = NumDevices; j < MaxDevices; ++j) {
        AccessedBy[j] = hipInvalidDeviceId;
      }
      break;
    }
    case hipMemRangeAttributeCoherencyMode: {
      if (AttrDataSize != sizeof(hipMemRangeCoherencyMode)) {
        RETURN(hipErrorInvalidValue);
      }
      hipMemRangeCoherencyMode *Mode =
          static_cast<hipMemRangeCoherencyMode *>(AttrData);
      *Mode = getCoherencyMode(*AllocInfo);
      break;
    }
    default:
      RETURN(hipErrorInvalidValue);
    }
  }

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipPointerGetAttribute(void *data, hipPointer_attribute attribute,
                                  hipDeviceptr_t ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!data)
    RETURN(hipErrorInvalidValue);

  if (!ptr)
    RETURN(hipErrorInvalidValue);

  RETURN(getPointerAttribute(data, attribute, ptr));
  CHIP_CATCH
}

hipError_t hipDrvMemcpy3DAsync(const HIP_MEMCPY3D *pCopy, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t *mem_pool, int device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!mem_pool)
    RETURN(hipErrorInvalidValue);

  if (device < 0 || device >= Backend->getNumDevices())
    RETURN(hipErrorInvalidDevice);

  // Since memory pools are not implemented, return hipErrorNotSupported
  UNIMPLEMENTED(hipErrorNotSupported);

  CHIP_CATCH
}

hipError_t hipArrayDestroy(hipArray *Array) { return hipFreeArray(Array); }

hipError_t hipArray3DCreate(hipArray **array,
                            const HIP_ARRAY3D_DESCRIPTOR *pAllocateArray) {
  CHIP_TRY
  CHIPInitialize();
  NULLCHECK(array, pAllocateArray);
  // Only 1D and 2D arrays: at most one slice and no flags.
  if (pAllocateArray->Depth > 1 || pAllocateArray->Flags != 0)
    UNIMPLEMENTED(hipErrorNotSupported);
  if (pAllocateArray->Height == 0 && pAllocateArray->Depth != 0)
    RETURN(hipErrorInvalidValue); // a slice needs a height
  const HIP_ARRAY_DESCRIPTOR Desc2D = {
      pAllocateArray->Width, pAllocateArray->Height, pAllocateArray->Format,
      pAllocateArray->NumChannels};
  RETURN(hipArrayCreate(array, &Desc2D));
  CHIP_CATCH
}

static inline hipError_t hipMallocPitch3DInternal(void **Ptr, size_t *Pitch,
                                                  size_t Width, size_t Height,
                                                  size_t Depth);

hipError_t hipMemAllocPitch(hipDeviceptr_t *dptr, size_t *pitch,
                            size_t widthInBytes, size_t height,
                            unsigned int elementSizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!dptr)
    RETURN(hipErrorInvalidValue);

  if (!pitch)
    RETURN(hipErrorInvalidValue);

  if (height == std::numeric_limits<size_t>::max())
    RETURN(hipErrorOutOfMemory);

  RETURN(hipMallocPitch3DInternal(dptr, pitch, widthInBytes, height, 0));
  CHIP_CATCH
}
hipError_t hipDeviceSetMemPool(int device, hipMemPool_t mem_pool) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipDeviceGetMemPool(hipMemPool_t *mem_pool, int device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!mem_pool)
    RETURN(hipErrorInvalidValue);

  if (device < 0 || device >= Backend->getNumDevices())
    RETURN(hipErrorInvalidValue);

  // Since mempools are not implemented, return hipErrorNotSupported
  UNIMPLEMENTED(hipErrorNotSupported);

  CHIP_CATCH
}
// Forward declarations for internal helpers defined later in this file.
static inline hipError_t hipMallocInternal(void **Ptr, size_t Size);
static inline hipError_t hipFreeInternal(void *Ptr);

hipError_t hipMallocAsync(void **dev_ptr, size_t size, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!dev_ptr)
    RETURN(hipErrorInvalidValue);

  RETURN(hipMallocInternal(dev_ptr, size));
  CHIP_CATCH
}
hipError_t hipFreeAsync(void *dev_ptr, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipFreeInternal(dev_ptr));
  CHIP_CATCH
}
hipError_t hipMemPoolSetAttribute(hipMemPool_t mem_pool, hipMemPoolAttr attr,
                                  void *value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipMemPoolTrimTo(hipMemPool_t mem_pool, size_t min_bytes_to_hold) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipMemPoolGetAttribute(hipMemPool_t mem_pool, hipMemPoolAttr attr,
                                  void *value) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipMemPoolSetAccess(hipMemPool_t mem_pool,
                               const hipMemAccessDesc *desc_list,
                               size_t count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipMemPoolGetAccess(hipMemAccessFlags *flags, hipMemPool_t mem_pool,
                               hipMemLocation *location) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipMemPoolCreate(hipMemPool_t *mem_pool,
                            const hipMemPoolProps *pool_props) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipMallocFromPoolAsync(void **dev_ptr, size_t size,
                                  hipMemPool_t mem_pool, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!dev_ptr)
    RETURN(hipErrorInvalidValue);

  // Ignore mem_pool — allocate from the default device allocator.
  RETURN(hipMallocInternal(dev_ptr, size));
  CHIP_CATCH
}
hipError_t hipMemPoolDestroy(hipMemPool_t mem_pool) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t fn,
                             void *userData) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!fn)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(stream));

  // On a capturing stream the call is recorded as a host node, which runs
  // the function in dependency order when the graph is launched.
  hipHostNodeParams Params = {};
  Params.fn = fn;
  Params.userData = userData;
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeHost>(&Params))
    RETURN(hipSuccess);

  ChipQueue->launchHostFunc(fn, userData);
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipStreamIsCapturing(hipStream_t stream,
                                hipStreamCaptureStatus *pCaptureStatus) {

  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!stream)
    RETURN(hipErrorInvalidValue);

  if (!pCaptureStatus)
    RETURN(hipErrorInvalidValue);

  UNIMPLEMENTED(hipErrorNotSupported);

  CHIP_CATCH
}
hipError_t hipStreamGetCaptureInfo(hipStream_t stream,
                                   hipStreamCaptureStatus *pCaptureStatus,
                                   unsigned long long *pId) {
  return hipStreamGetCaptureInfo_v2(stream, pCaptureStatus, pId, nullptr,
                                    nullptr, nullptr);
}
hipError_t hipStreamGetCaptureInfo_v2(hipStream_t stream,
                                      hipStreamCaptureStatus *captureStatus_out,
                                      unsigned long long *id_out,
                                      hipGraph_t *graph_out,
                                      const hipGraphNode_t **dependencies_out,
                                      size_t *numDependencies_out) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!captureStatus_out)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(stream));

  // As in ROCm clr, the legacy stream cannot be queried while a blocking
  // stream is capturing.
  if (ChipQueue->isDefaultLegacyQueue()) {
    auto Blocks = [](chipstar::Queue *Q) {
      return Q && Q->getQueueFlags().isBlocking() &&
             Q->getCaptureStatus() == hipStreamCaptureStatusActive;
    };
    if (Blocks(chipstar::Device::getLivePerThreadQueue()))
      RETURN(hipErrorStreamCaptureImplicit);
    for (auto *Dev : Backend->getDevices()) {
      LOCK(Dev->QueueAddRemoveMtx);
      for (auto *Q : Dev->getQueuesNoLock())
        if (Blocks(Q))
          RETURN(hipErrorStreamCaptureImplicit);
    }
  }

  *captureStatus_out = ChipQueue->getCaptureStatus();
  // The other outputs are left untouched outside an active capture.
  if (*captureStatus_out != hipStreamCaptureStatusActive)
    RETURN(hipSuccess);

  const auto &Deps = ChipQueue->getCaptureDependencies();
  if (id_out)
    *id_out = ChipQueue->getCaptureID();
  if (graph_out)
    *graph_out = ChipQueue->getCaptureGraph();
  if (dependencies_out)
    *dependencies_out = reinterpret_cast<const hipGraphNode_t *>(Deps.data());
  if (numDependencies_out)
    *numDependencies_out = Deps.size();
  RETURN(hipSuccess);

  CHIP_CATCH
}
hipError_t hipUserObjectCreate(hipUserObject_t *object_out, void *ptr,
                               hipHostFn_t destroy,
                               unsigned int initialRefcount,
                               unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!object_out)
    RETURN(hipErrorInvalidValue);

  if (!destroy)
    RETURN(hipErrorInvalidValue);

  if (initialRefcount == 0)
    RETURN(hipErrorInvalidValue);

  if (flags != hipUserObjectNoDestructorSync)
    RETURN(hipErrorInvalidValue);

  *object_out = CHIPUserObject::create(ptr, destroy, initialRefcount);
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipUserObjectRelease(hipUserObject_t object, unsigned int count) {
  CHIP_TRY
  CHIPUserObjectReaper Reaper;
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!object)
    RETURN(hipErrorInvalidValue);

  if (count == 0)
    RETURN(hipErrorInvalidValue);

  // Releasing references the caller does not own is a no-op.
  if (auto *Object = CHIPUserObject::find(object)) {
    Object->UserRefs -= std::min<size_t>(count, Object->UserRefs);
    CHIPUserObject::reap(object);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipUserObjectRetain(hipUserObject_t object, unsigned int count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!object)
    RETURN(hipErrorInvalidValue);

  if (count == 0)
    RETURN(hipErrorInvalidValue);

  if (auto *Object = CHIPUserObject::find(object))
    Object->UserRefs += count;
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipGraphRetainUserObject(hipGraph_t graph, hipUserObject_t object,
                                    unsigned int count, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!object)
    RETURN(hipErrorInvalidValue);

  if (count == 0)
    RETURN(hipErrorInvalidValue);

  if (flags != 0 && flags != hipGraphUserObjectMove)
    RETURN(hipErrorInvalidValue);

  GRAPH(graph)->retainUserObject(object, count,
                                 flags == hipGraphUserObjectMove);
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipGraphReleaseUserObject(hipGraph_t graph, hipUserObject_t object,
                                     unsigned int count) {
  CHIP_TRY
  CHIPUserObjectReaper Reaper;
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!object)
    RETURN(hipErrorInvalidValue);

  if (count == 0)
    RETURN(hipErrorInvalidValue);

  GRAPH(graph)->releaseUserObject(object, count);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipInit(unsigned int flags) {
  CHIP_TRY
  if (flags)
    RETURN(hipErrorInvalidValue);
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipSuccess);
  CHIP_CATCH
};

// Handles device side abort() call by checking the abort flag global
// variable used for signaling the request.
static void handleAbortRequest(chipstar::Queue &Q, chipstar::Module &M) {
  logTrace("handleAbortRequest()");
  chipstar::DeviceVar *Var = M.getGlobalVar("__chipspv_abort_called");

  if (!Var)
    // If the flag is not found, we have removed it in HipAbort pass
    // to denote abort is not called by any kernel in the module. This
    // is used for avoiding kernel launches to read the value to
    // minimize overheads when abort is not used.
    return;

  int32_t AbortFlag = 0;
  hipError_t Err = Q.memCopy(&AbortFlag, Var->getDevAddr(), sizeof(int32_t),
                             hipMemcpyDeviceToHost);
  if (Err != hipSuccess)
    // We know the abort flag exist so what went wrong on the copy?
    CHIPERR_LOG_AND_THROW("Unexpected mem copy failure.", hipErrorTbd);

  if (!AbortFlag)
    return; // Abort was not called.

  // A failed device-side assertion records its message in a device variable
  // (device printf only reaches stdout). Report it on stderr, where ROCm
  // reports it and where gtest death tests look for it. The variable is absent
  // when HipAbort pass found no assertion in the module.
  chipstar::DeviceVar *MsgVar = M.getGlobalVar(ChipDeviceAbortMsgName);
  std::vector<char> Msg;
  if (MsgVar) {
    Msg.resize(MsgVar->getSize() + 1, 0); // +1: always NUL-terminated.
    Err = Q.memCopy(Msg.data(), MsgVar->getDevAddr(), MsgVar->getSize(),
                    hipMemcpyDeviceToHost);
    if (Err != hipSuccess)
      CHIPERR_LOG_AND_THROW("Unexpected mem copy failure.", hipErrorTbd);
    const char *Text = Msg.data() + ChipDeviceAbortMsgTextOffset;
    if (*Text) {
      fprintf(stderr, "%s\n", Text);
      fflush(stderr);
    }
  }

  // Disable host-side abort behavior for making the unit testing of abort
  // cases easier.
  if (!getenv("CHIP_HOST_IGNORES_DEVICE_ABORT")) {
    // Intel CPU OpenCL doesn't seem flush after the kernel completion.
    std::cout << std::flush;
    abort();
  }

  // Just act like nothing happened. Reset the flag and the message so we let
  // there be more aborts.
  AbortFlag = 0;
  Err = Q.memCopy(Var->getDevAddr(), &AbortFlag, sizeof(int32_t),
                  hipMemcpyHostToDevice);
  if (Err != hipSuccess)
    // Device->host copy succeeded. What went wrong with host->device copy?
    CHIPERR_LOG_AND_THROW("Unexpected mem copy failure.", hipErrorTbd);
  if (MsgVar) {
    std::fill(Msg.begin(), Msg.end(), 0);
    Err = Q.memCopy(MsgVar->getDevAddr(), Msg.data(), MsgVar->getSize(),
                    hipMemcpyHostToDevice);
    if (Err != hipSuccess)
      CHIPERR_LOG_AND_THROW("Unexpected mem copy failure.", hipErrorTbd);
  }

  printf("[ABORT IGNORED]\n");
}

hipError_t hipGraphCreate(hipGraph_t *pGraph, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!pGraph || flags != 0)
    RETURN(hipErrorInvalidValue);
  CHIPGraph *Graph = new CHIPGraph();
  *pGraph = Graph;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphDestroy(hipGraph_t graph) {
  CHIP_TRY
  CHIPUserObjectReaper Reaper;
  LOCK(ApiMtx);
  CHIPInitialize();
  if (graph)
    GRAPH(graph)->releaseUserObjects();
  delete graph;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddDependencies(hipGraph_t graph, const hipGraphNode_t *from,
                                   const hipGraphNode_t *to,
                                   size_t numDependencies) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!graph)
    RETURN(hipErrorInvalidValue);
  if (numDependencies && (!from || !to))
    RETURN(hipErrorInvalidValue);
  for (size_t i = 0; i < numDependencies; i++) {
    CHIPGraphNode *ToNode = GRAPH(graph)->findNode(NODE(to[i]));
    if (!ToNode)
      RETURN(hipErrorInvalidValue);
    CHIPGraphNode *FromNode = GRAPH(graph)->findNode(NODE(from[i]));
    if (!FromNode)
      RETURN(hipErrorInvalidValue);
    auto Deps = ToNode->getDependencies();
    if (FromNode == ToNode ||
        std::find(Deps.begin(), Deps.end(), FromNode) != Deps.end())
      RETURN(hipErrorInvalidValue);
    ToNode->addDependency(FromNode);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphRemoveDependencies(hipGraph_t graph,
                                      const hipGraphNode_t *from,
                                      const hipGraphNode_t *to,
                                      size_t numDependencies) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!from)
    RETURN(hipErrorInvalidValue);

  if (!to)
    RETURN(hipErrorInvalidValue);

  for (size_t i = 0; i < numDependencies; i++) {
    CHIPGraphNode *ToNode = GRAPH(graph)->findNode(NODE(to[i]));
    if (!ToNode)
      RETURN(hipErrorInvalidValue);
    CHIPGraphNode *FromNode = GRAPH(graph)->findNode(NODE(from[i]));
    if (!FromNode)
      RETURN(hipErrorInvalidValue);
    ToNode->removeDependency(FromNode);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphGetEdges(hipGraph_t graph, hipGraphNode_t *from,
                            hipGraphNode_t *to, size_t *numEdges) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!numEdges)
    RETURN(hipErrorInvalidValue);

  auto Edges = GRAPH(graph)->getEdges();
  if (!to && !from) {
    *numEdges = Edges.size();
    RETURN(hipSuccess);
  }
  if (!to || !from)
    RETURN(hipErrorInvalidValue);

  // On entry *numEdges is the capacity of from/to. Fill at most that many
  // entries, null the surplus ones and report how many were written.
  size_t Capacity = *numEdges;
  size_t NumWritten = std::min(Capacity, Edges.size());
  for (size_t i = 0; i < NumWritten; i++) {
    from[i] = Edges[i].first;
    to[i] = Edges[i].second;
  }
  for (size_t i = NumWritten; i < Capacity; i++) {
    from[i] = nullptr;
    to[i] = nullptr;
  }
  *numEdges = NumWritten;
  RETURN(hipSuccess);
  CHIP_CATCH
}

/// Shared body of the node list getters. A null Out array asks for the count
/// only; otherwise *Count is the array's capacity on entry and the number of
/// nodes written on return, and the surplus entries are nulled.
static hipError_t copyGraphNodes(const std::vector<CHIPGraphNode *> &Nodes,
                                 hipGraphNode_t *Out, size_t *Count) {
  if (!Count)
    return hipErrorInvalidValue;
  if (!Out) {
    *Count = Nodes.size();
    return hipSuccess;
  }
  size_t NumToCopy = std::min(*Count, Nodes.size());
  for (size_t i = 0; i < NumToCopy; i++)
    Out[i] = Nodes[i];
  std::fill(Out + NumToCopy, Out + *Count, nullptr);
  *Count = NumToCopy;
  return hipSuccess;
}

hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t *nodes,
                            size_t *numNodes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!graph)
    RETURN(hipErrorInvalidValue);
  RETURN(copyGraphNodes(GRAPH(graph)->getNodes(), nodes, numNodes));
  CHIP_CATCH
}

hipError_t hipGraphGetRootNodes(hipGraph_t graph, hipGraphNode_t *pRootNodes,
                                size_t *pNumRootNodes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!graph)
    RETURN(hipErrorInvalidValue);
  RETURN(copyGraphNodes(GRAPH(graph)->getRootNodes(), pRootNodes,
                        pNumRootNodes));
  CHIP_CATCH
}

hipError_t hipGraphNodeGetDependencies(hipGraphNode_t node,
                                       hipGraphNode_t *pDependencies,
                                       size_t *pNumDependencies) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!node)
    RETURN(hipErrorInvalidValue);
  RETURN(copyGraphNodes(NODE(node)->getDependencies(), pDependencies,
                        pNumDependencies));
  CHIP_CATCH
}

hipError_t hipGraphNodeGetDependentNodes(hipGraphNode_t node,
                                         hipGraphNode_t *pDependentNodes,
                                         size_t *pNumDependentNodes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!node)
    RETURN(hipErrorInvalidValue);
  RETURN(copyGraphNodes(NODE(node)->getDependants(), pDependentNodes,
                        pNumDependentNodes));
  CHIP_CATCH
}

hipError_t hipGraphNodeGetType(hipGraphNode_t node, hipGraphNodeType *pType) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pType)
    RETURN(hipErrorInvalidValue);

  *pType = NODE(node)->getType();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphDestroyNode(hipGraphNode_t node) {
  CHIP_TRY
  CHIPUserObjectReaper Reaper;
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (auto *G = NODE(node)->getGraph())
    G->removeNode(NODE(node));

  /**
   * have to resort to these shenanigans to call the proper derived destructor
   */
  auto NodeType = NODE(node)->getType();
  switch (NodeType) {
  case hipGraphNodeTypeKernel:
    delete static_cast<CHIPGraphNodeKernel *>(node);
    break;
  case hipGraphNodeTypeMemcpy:
    delete static_cast<CHIPGraphNodeMemcpy *>(node);
    break;
  case hipGraphNodeTypeMemset:
    delete static_cast<CHIPGraphNodeMemset *>(node);
    break;
  case hipGraphNodeTypeHost:
    delete static_cast<CHIPGraphNodeHost *>(node);
    break;
  case hipGraphNodeTypeGraph:
    delete static_cast<CHIPGraphNodeGraph *>(node);
    break;
  case hipGraphNodeTypeEmpty:
    delete static_cast<CHIPGraphNodeEmpty *>(node);
    break;
  case hipGraphNodeTypeWaitEvent:
    delete static_cast<CHIPGraphNodeWaitEvent *>(node);
    break;
  case hipGraphNodeTypeEventRecord:
    delete static_cast<CHIPGraphNodeEventRecord *>(node);
    break;
  case hipGraphNodeTypeMemcpyFromSymbol:
    delete static_cast<CHIPGraphNodeMemcpyFromSymbol *>(node);
    break;
  case hipGraphNodeTypeMemcpyToSymbol:
    delete static_cast<CHIPGraphNodeMemcpyToSymbol *>(node);
    break;
  default:
    CHIPERR_LOG_AND_THROW("Unknown graph node type", hipErrorTbd);
    break;
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphClone(hipGraph_t *pGraphClone, hipGraph_t originalGraph) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!originalGraph)
    RETURN(hipErrorInvalidValue);

  if (!pGraphClone)
    RETURN(hipErrorInvalidValue);

  CHIPGraph *CloneGraph = new CHIPGraph(*GRAPH(originalGraph));
  *pGraphClone = CloneGraph;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphNodeFindInClone(hipGraphNode_t *pNode,
                                   hipGraphNode_t originalNode,
                                   hipGraph_t clonedGraph) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!pNode)
    RETURN(hipErrorInvalidValue);
  if (!originalNode)
    RETURN(hipErrorInvalidValue);
  if (!clonedGraph)
    RETURN(hipErrorInvalidValue);
  auto Node = GRAPH(clonedGraph)->getClonedNodeFromOriginal(NODE(originalNode));
  *pNode = Node;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphInstantiate(hipGraphExec_t *pGraphExec, hipGraph_t graph,
                               hipGraphNode_t *pErrorNode, char *pLogBuffer,
                               size_t bufferSize) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  CHIPGraphExec *GraphExec = new CHIPGraphExec(GRAPH(graph));
  // Build the schedule now so that a graph no launch could ever schedule is
  // rejected here instead of at hipGraphLaunch.
  try {
    GraphExec->compile();
  } catch (...) {
    delete GraphExec;
    throw;
  }
  LiveGraphExecs.insert(GraphExec);
  *pGraphExec = GraphExec;

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t *pGraphExec,
                                        hipGraph_t graph,
                                        unsigned long long flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  // flags not yet defined in HIP API.
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!graphExec)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(stream));

  EXEC(graphExec)->launch(ChipQueue);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecDestroy(hipGraphExec_t graphExec) {
  CHIP_TRY
  CHIPUserObjectReaper Reaper;
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!graphExec)
    RETURN(hipErrorInvalidValue);
  EXEC(graphExec)->releaseUserObjects();
  LiveGraphExecs.erase(graphExec);
  delete graphExec;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecUpdate(hipGraphExec_t hGraphExec, hipGraph_t hGraph,
                              hipGraphNode_t *hErrorNode_out,
                              hipGraphExecUpdateResult *updateResult_out) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  // TODO Graphs - hipGraphExecUpdate
  /**
   * cudaGraphExecUpdate sets updateResult_out to
   cudaGraphExecUpdateErrorTopologyChanged under the following conditions:
    1. The count of nodes directly in hGraphExec and hGraph differ, in which
   case hErrorNode_out is NULL.
    2. A node is deleted in hGraph but not not its pair from hGraphExec, in
   which case hErrorNode_out is NULL.
    3. A node is deleted in hGraphExec but not its pair from hGraph, in which
   case hErrorNode_out is the pairless node from hGraph.
    4. The dependent nodes of a pair differ, in which case hErrorNode_out is the
   node from hGraph.
   */
  auto ExecGraph = EXEC(hGraphExec)->getOriginalGraphPtr();
  // 1.
  if (ExecGraph->getNodes().size() != GRAPH(hGraph)->getNodes().size()) {
    *updateResult_out = hipGraphExecUpdateErrorTopologyChanged;
    *hErrorNode_out = nullptr;
    RETURN(hipErrorGraphExecUpdateFailure);
  }
  // 2.
  if (ExecGraph->getNodes().size() > GRAPH(hGraph)->getNodes().size()) {
    *updateResult_out = hipGraphExecUpdateErrorTopologyChanged;
    *hErrorNode_out = nullptr;
    RETURN(hipErrorGraphExecUpdateFailure);
  }
  // 3.
  for (auto Node : GRAPH(hGraph)->getNodes()) {
    auto NodeFound = ExecGraph->nodeLookup(Node);
    if (!NodeFound) {
      *updateResult_out = hipGraphExecUpdateErrorTopologyChanged;
      *hErrorNode_out = Node;
      RETURN(hipErrorGraphExecUpdateFailure);
    }
  }

  /**
   Update Limitations:
    a) chipstar::Kernel nodes:
        1. The owning context of the function cannot change.
        2. A node whose function originally did not use CUDA dynamic parallelism
   cannot be updated to a function which uses CDP.
        3. A cooperative node cannot be updated to a non-cooperative node, and
   vice-versa.
        4. If the graph was instantiated with
   cudaGraphInstantiateFlagUseNodePriority, the priority attribute cannot
   change. Equality is checked on the originally requested priority values,
   before they are clamped to the device's supported range.

    b) Memset and memcpy nodes:
        1. The CUDA device(s) to which the operand(s) was allocated/mapped
   cannot change.
        2. The source/destination memory must be allocated from the same
   contexts as the original source/destination memory.
        3. Only 1D memsets can be changed.

    c) Additional memcpy node restrictions:
        1. Changing either the source or destination memory type(i.e.
   CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_ARRAY, etc.) is not supported.
   **/

  /**
   * cudaGraphExecUpdate sets updateResult_out to:
      1. cudaGraphExecUpdateError if passed an invalid value.
      2. cudaGraphExecUpdateErrorTopologyChanged if the graph topology changed
      3. cudaGraphExecUpdateErrorNodeTypeChanged if the type of a node changed,
   in which case hErrorNode_out is set to the node from hGraph.
      4. cudaGraphExecUpdateErrorFunctionChanged if the function of a kernel
   node changed (CUDA driver < 11.2)
      5. cudaGraphExecUpdateErrorUnsupportedFunctionChange if the func field of
   a kernel changed in an unsupported way(see note above), in which case
   hErrorNode_out is set to the node from hGraph
      cudaGraphExecUpdateErrorParametersChanged if any parameters to a node
   changed in a way that is not supported, in which case hErrorNode_out is set
   to the node from hGraph cudaGraphExecUpdateErrorAttributesChanged if any
   attributes of a node changed in a way that is not supported, in which case
   hErrorNode_out is set to the node from hGraph
      cudaGraphExecUpdateErrorNotSupported if something about a node is
   unsupported, like the node's type or configuration, in which case
   hErrorNode_out is set to the node from hGraph
   **/
  for (auto Node : GRAPH(hGraph)->getNodes()) {
    auto NodeFound = ExecGraph->nodeLookup(Node);
    // 3.
    if (Node->getType() != NodeFound->getType()) {
      *updateResult_out = hipGraphExecUpdateErrorNodeTypeChanged;
      *hErrorNode_out = Node;
      RETURN(hipErrorGraphExecUpdateFailure);
    }

    // 4.
    if (Node->getType() == hipGraphNodeType::hipGraphNodeTypeKernel &&
        NodeFound->getType() == hipGraphNodeType::hipGraphNodeTypeKernel) {
      auto NodeCast = static_cast<CHIPGraphNodeKernel *>(Node);
      auto NodeFoundCast = static_cast<CHIPGraphNodeKernel *>(NodeFound);
      if (NodeCast->getParams().func != NodeFoundCast->getParams().func) {
        *updateResult_out = hipGraphExecUpdateErrorFunctionChanged;
        *hErrorNode_out = Node;
        RETURN(hipErrorGraphExecUpdateFailure);
      }
    }
  }

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddKernelNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                 const hipGraphNode_t *pDependencies,
                                 size_t numDependencies,
                                 const hipKernelNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->func)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->kernelParams)
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeKernel *Node = new CHIPGraphNodeKernel{pNodeParams};
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  *pGraphNode = Node;
  GRAPH(graph)->addNode(Node);
  Node->Msg += "Kernel";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node,
                                       hipKernelNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  *pNodeParams = ((CHIPGraphNodeKernel *)node)->getParams();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node,
                                       const hipKernelNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  ((CHIPGraphNodeKernel *)node)->setParams(*pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t
hipGraphExecKernelNodeSetParams(hipGraphExec_t hGraphExec, hipGraphNode_t node,
                                const hipKernelNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!hGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->func)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->kernelParams)
    RETURN(hipErrorInvalidValue);

  static_cast<CHIPGraphNodeKernel *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeKernel))
      ->setParams(*pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddMemcpyNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                 const hipGraphNode_t *pDependencies,
                                 size_t numDependencies,
                                 const hipMemcpy3DParms *pCopyParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  // graphs test seems wrong - normally we expect hipErrorInvalidHandle
  // NULLCHECK(graph, pGraphNode, pCopyParams);
  if (!graph || !pGraphNode || !pCopyParams)
    RETURN(hipErrorInvalidValue);
  if (!pDependencies && numDependencies > 0)
    CHIPERR_LOG_AND_THROW(
        "numDependencies is not 0 while pDependencies is null",
        hipErrorInvalidValue);

  if (!pCopyParams->srcArray && !pCopyParams->srcPtr.ptr)
    CHIPERR_LOG_AND_THROW("all src are null", hipErrorInvalidValue);

  if (!pCopyParams->dstArray && !pCopyParams->dstPtr.ptr)
    CHIPERR_LOG_AND_THROW("all dst are null", hipErrorInvalidValue);

  if ((pCopyParams->dstArray && pCopyParams->srcArray) &&
      ((pCopyParams->dstArray->depth != pCopyParams->srcArray->depth) ||
       (pCopyParams->dstArray->height != pCopyParams->srcArray->height) ||
       (pCopyParams->dstArray->width != pCopyParams->srcArray->width)))
    CHIPERR_LOG_AND_THROW(
        "Passing different element size for hipMemcpy3DParms::srcArray and "
        "hipMemcpy3DParms::dstArray",
        hipErrorInvalidValue);
  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeMemcpy *Node = new CHIPGraphNodeMemcpy(pCopyParams);
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  *pGraphNode = Node;
  GRAPH(graph)->addNode(Node);
  Node->Msg += "Memcpy";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemcpyNodeGetParams(hipGraphNode_t node,
                                       hipMemcpy3DParms *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  hipMemcpy3DParms Params =
      static_cast<CHIPGraphNodeMemcpy *>(node)->getParams();
  pNodeParams = &Params;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemcpyNodeSetParams(hipGraphNode_t node,
                                       const hipMemcpy3DParms *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  static_cast<CHIPGraphNodeMemcpy *>(node)->setParams(pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecMemcpyNodeSetParams(hipGraphExec_t hGraphExec,
                                           hipGraphNode_t node,
                                           hipMemcpy3DParms *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  static_cast<CHIPGraphNodeMemcpy *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeMemcpy))
      ->setParams(pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

// True if Ptr is in a tracked allocation that Count bytes would overrun.
static bool overrunsAllocation(const void *Ptr, size_t Count) {
  for (auto *Dev : Backend->getDevices())
    if (auto *Info = Dev->AllocTracker->getAllocInfo(Ptr)) {
      auto P = reinterpret_cast<uintptr_t>(Ptr);
      for (void *Base : {Info->DevPtr, Info->HostPtr}) {
        auto B = reinterpret_cast<uintptr_t>(Base);
        if (B && P >= B && P - B < Info->Size)
          return Count > Info->Size - (P - B);
      }
      return false;
    }
  return false;
}

hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                   const hipGraphNode_t *pDependencies,
                                   size_t numDependencies, void *dst,
                                   const void *src, size_t count,
                                   hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!dst)
    RETURN(hipErrorInvalidValue);

  if (!src)
    RETURN(hipErrorInvalidValue);

  if (overrunsAllocation(dst, count) || overrunsAllocation(src, count))
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeMemcpy *Node = new CHIPGraphNodeMemcpy(dst, src, count, kind);
  *pGraphNode = Node;
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  Node->Msg += "Memcpy1D";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemcpyNodeSetParams1D(hipGraphNode_t node, void *dst,
                                         const void *src, size_t count,
                                         hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto CastNode = static_cast<CHIPGraphNodeMemcpy *>(node);
  if (!CastNode)
    CHIPERR_LOG_AND_THROW("Node provided failed to cast to CHIPGraphNodeMemcpy",
                          hipErrorInvalidValue);

  CastNode->setParams(dst, src, count, kind);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t hGraphExec,
                                             hipGraphNode_t node, void *dst,
                                             const void *src, size_t count,
                                             hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!hGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!dst)
    RETURN(hipErrorInvalidValue);

  if (!src)
    RETURN(hipErrorInvalidValue);

  if (count == 0)
    RETURN(hipErrorInvalidValue);

  if (overrunsAllocation(dst, count) || overrunsAllocation(src, count))
    RETURN(hipErrorInvalidValue);

  if (kind != hipMemcpyHostToHost && kind != hipMemcpyHostToDevice &&
      kind != hipMemcpyDeviceToHost && kind != hipMemcpyDeviceToDevice)
    RETURN(hipErrorInvalidValue);

  // Check for overlap
  if (dst == src)
    RETURN(hipErrorInvalidValue);

  if (dst > src &&
      (static_cast<char *>(dst) < static_cast<const char *>(src) + count))
    RETURN(hipErrorInvalidValue);

  if (src > dst &&
      (static_cast<const char *>(src) < static_cast<char *>(dst) + count))
    RETURN(hipErrorInvalidValue);

  static_cast<CHIPGraphNodeMemcpy *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeMemcpy))
      ->setParams(dst, src, count, kind);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddMemcpyNodeFromSymbol(hipGraphNode_t *pGraphNode,
                                           hipGraph_t graph,
                                           const hipGraphNode_t *pDependencies,
                                           size_t numDependencies, void *dst,
                                           const void *symbol, size_t count,
                                           size_t offset, hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  checkSymbolNodeArgs(symbol, dst, count, offset, kind, hipMemcpyDeviceToHost);
  CHIPGraphNodeMemcpyFromSymbol *Node =
      new CHIPGraphNodeMemcpyFromSymbol(dst, symbol, count, offset, kind);
  *pGraphNode = Node;
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  Node->Msg += "MemcpyNodeFromSymbol";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemcpyNodeSetParamsFromSymbol(hipGraphNode_t node, void *dst,
                                                 const void *symbol,
                                                 size_t count, size_t offset,
                                                 hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(node);
  checkSymbolNodeArgs(symbol, dst, count, offset, kind, hipMemcpyDeviceToHost);
  static_cast<CHIPGraphNodeMemcpyFromSymbol *>(node)->setParams(
      dst, symbol, count, offset, kind);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecMemcpyNodeSetParamsFromSymbol(
    hipGraphExec_t hGraphExec, hipGraphNode_t node, void *dst,
    const void *symbol, size_t count, size_t offset, hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto *Node = static_cast<CHIPGraphNodeMemcpyFromSymbol *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeMemcpyFromSymbol));
  if (kind != Node->getKind())
    RETURN(hipErrorInvalidValue);
  checkSymbolNodeArgs(symbol, dst, count, offset, kind, hipMemcpyDeviceToHost);
  Node->setParams(dst, symbol, count, offset, kind);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddMemcpyNodeToSymbol(hipGraphNode_t *pGraphNode,
                                         hipGraph_t graph,
                                         const hipGraphNode_t *pDependencies,
                                         size_t numDependencies,
                                         const void *symbol, const void *src,
                                         size_t count, size_t offset,
                                         hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  checkSymbolNodeArgs(symbol, src, count, offset, kind, hipMemcpyHostToDevice);
  CHIPGraphNodeMemcpyToSymbol *Node = new CHIPGraphNodeMemcpyToSymbol(
      const_cast<void *>(src), symbol, count, offset, kind);
  *pGraphNode = Node;
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  Node->Msg += "MemcpyNodeToSymbol";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemcpyNodeSetParamsToSymbol(hipGraphNode_t node,
                                               const void *symbol,
                                               const void *src, size_t count,
                                               size_t offset,
                                               hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(node);
  checkSymbolNodeArgs(symbol, src, count, offset, kind, hipMemcpyHostToDevice);
  static_cast<CHIPGraphNodeMemcpyToSymbol *>(node)->setParams(
      const_cast<void *>(src), symbol, count, offset, kind);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecMemcpyNodeSetParamsToSymbol(
    hipGraphExec_t hGraphExec, hipGraphNode_t node, const void *symbol,
    const void *src, size_t count, size_t offset, hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto *Node = static_cast<CHIPGraphNodeMemcpyToSymbol *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeMemcpyToSymbol));
  if (kind != Node->getKind())
    RETURN(hipErrorInvalidValue);
  checkSymbolNodeArgs(symbol, src, count, offset, kind, hipMemcpyHostToDevice);
  Node->setParams(const_cast<void *>(src), symbol, count, offset, kind);
  RETURN(hipSuccess);
  CHIP_CATCH
}

static bool isValidMemsetElementSize(unsigned int Size) {
  return Size == 1 || Size == 2 || Size == 4;
}

hipError_t hipGraphAddMemsetNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                 const hipGraphNode_t *pDependencies,
                                 size_t numDependencies,
                                 const hipMemsetParams *pMemsetParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!pMemsetParams || !pMemsetParams->dst)
    RETURN(hipErrorInvalidValue);

  if (!isValidMemsetElementSize(pMemsetParams->elementSize))
    RETURN(hipErrorInvalidValue);

  if (pMemsetParams->height <= 0)
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeMemset *Node = new CHIPGraphNodeMemset(pMemsetParams);
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  *pGraphNode = Node;
  Node->Msg += "Memset";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemsetNodeGetParams(hipGraphNode_t node,
                                       hipMemsetParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  hipMemsetParams Params =
      static_cast<CHIPGraphNodeMemset *>(node)->getParams();
  *pNodeParams = Params;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphMemsetNodeSetParams(hipGraphNode_t node,
                                       const hipMemsetParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!isValidMemsetElementSize(pNodeParams->elementSize))
    RETURN(hipErrorInvalidValue);
  static_cast<CHIPGraphNodeMemset *>(node)->setParams(pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t hGraphExec,
                                           hipGraphNode_t node,
                                           const hipMemsetParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!isValidMemsetElementSize(pNodeParams->elementSize))
    RETURN(hipErrorInvalidValue);
  static_cast<CHIPGraphNodeMemset *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeMemset))
      ->setParams(pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddHostNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                               const hipGraphNode_t *pDependencies,
                               size_t numDependencies,
                               const hipHostNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->fn)
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeHost *Node = new CHIPGraphNodeHost(pNodeParams);
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  *pGraphNode = Node;
  Node->Msg += "Host";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphHostNodeGetParams(hipGraphNode_t node,
                                     hipHostNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  hipHostNodeParams Params =
      static_cast<CHIPGraphNodeHost *>(node)->getParams();
  *pNodeParams = Params;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphHostNodeSetParams(hipGraphNode_t node,
                                     const hipHostNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->fn)
    RETURN(hipErrorInvalidValue);

  static_cast<CHIPGraphNodeHost *>(node)->setParams(pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecHostNodeSetParams(hipGraphExec_t hGraphExec,
                                         hipGraphNode_t node,
                                         const hipHostNodeParams *pNodeParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pNodeParams)
    RETURN(hipErrorInvalidValue);

  if (!pNodeParams->fn)
    RETURN(hipErrorInvalidValue);

  static_cast<CHIPGraphNodeHost *>(
      findExecNode(hGraphExec, node, hipGraphNodeTypeHost))
      ->setParams(pNodeParams);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddChildGraphNode(hipGraphNode_t *pGraphNode,
                                     hipGraph_t graph,
                                     const hipGraphNode_t *pDependencies,
                                     size_t numDependencies,
                                     hipGraph_t childGraph) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!childGraph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeGraph *Node = new CHIPGraphNodeGraph(GRAPH(childGraph));

  if (!Node)
    RETURN(hipErrorInvalidValue);

  *pGraphNode = Node;
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  Node->Msg += "ChildGraph";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphChildGraphNodeGetGraph(hipGraphNode_t node,
                                          hipGraph_t *pGraph) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!pGraph)
    RETURN(hipErrorInvalidValue);

  *pGraph = static_cast<CHIPGraphNodeGraph *>(node)->getGraph();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecChildGraphNodeSetParams(hipGraphExec_t hGraphExec,
                                               hipGraphNode_t node,
                                               hipGraph_t childGraph) {
  CHIP_TRY
  CHIPUserObjectReaper Reaper;
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!hGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!childGraph)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(node)->getType();
  if (NodeType != hipGraphNodeTypeGraph)
    RETURN(hipErrorInvalidValue);

  auto CastNode = static_cast<CHIPGraphNodeGraph *>(node);

  // The node holds its own clone, so compare topology rather than identity:
  // the replacement must have the same number of nodes as the embedded graph.
  if (CastNode->getGraph()->getNodes().size() !=
      GRAPH(childGraph)->getNodes().size())
    RETURN(hipErrorInvalidValue);

  CastNode->setGraph(GRAPH(childGraph));
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddEmptyNode(hipGraphNode_t *pGraphNode, hipGraph_t graph,
                                const hipGraphNode_t *pDependencies,
                                size_t numDependencies) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);
  if (!graph)
    RETURN(hipErrorInvalidValue);
  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeEmpty *Node = new CHIPGraphNodeEmpty();
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  *pGraphNode = Node;
  GRAPH(graph)->addNode(Node);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddEventRecordNode(hipGraphNode_t *pGraphNode,
                                      hipGraph_t graph,
                                      const hipGraphNode_t *pDependencies,
                                      size_t numDependencies,
                                      hipEvent_t event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!event)
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeEventRecord *Node =
      new CHIPGraphNodeEventRecord(static_cast<chipstar::Event *>(event));
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  *pGraphNode = Node;
  GRAPH(graph)->addNode(Node);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphEventRecordNodeGetEvent(hipGraphNode_t node,
                                           hipEvent_t *event_out) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!event_out)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(node)->getType();
  if (NodeType != hipGraphNodeTypeEventRecord)
    RETURN(hipErrorInvalidValue);

  auto CastNode = static_cast<CHIPGraphNodeEventRecord *>(node);
  if (!CastNode)
    CHIPERR_LOG_AND_THROW("Failed to cast CHIPGraphNodeEventRecord",
                          hipErrorInvalidValue);
  *event_out = CastNode->getEvent();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphEventRecordNodeSetEvent(hipGraphNode_t node,
                                           hipEvent_t event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!event)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(node)->getType();
  if (NodeType != hipGraphNodeTypeEventRecord)
    RETURN(hipErrorInvalidValue);

  auto CastNode = static_cast<CHIPGraphNodeEventRecord *>(node);
  if (!CastNode)
    CHIPERR_LOG_AND_THROW("Failed to cast CHIPGraphNodeEventRecord",
                          hipErrorInvalidValue);
  CastNode->setEvent(static_cast<chipstar::Event *>(event));
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecEventRecordNodeSetEvent(hipGraphExec_t hGraphExec,
                                               hipGraphNode_t hNode,
                                               hipEvent_t event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!hGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!hNode)
    RETURN(hipErrorInvalidValue);

  if (!event)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(hNode)->getType();
  if (NodeType != hipGraphNodeTypeEventRecord)
    RETURN(hipErrorInvalidValue);

  static_cast<CHIPGraphNodeEventRecord *>(
      findExecNode(hGraphExec, hNode, hipGraphNodeTypeEventRecord))
      ->setEvent(static_cast<chipstar::Event *>(event));
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphAddEventWaitNode(hipGraphNode_t *pGraphNode,
                                    hipGraph_t graph,
                                    const hipGraphNode_t *pDependencies,
                                    size_t numDependencies, hipEvent_t event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraphNode)
    RETURN(hipErrorInvalidValue);

  if (!graph)
    RETURN(hipErrorInvalidValue);

  if (!pDependencies && numDependencies != 0)
    RETURN(hipErrorInvalidValue);

  if (!event)
    RETURN(hipErrorInvalidValue);

  if (!validDependencies(graph, pDependencies, numDependencies))
    RETURN(hipErrorInvalidValue);
  CHIPGraphNodeWaitEvent *Node =
      new CHIPGraphNodeWaitEvent(static_cast<chipstar::Event *>(event));
  *pGraphNode = Node;
  Node->addDependencies(DECONST_NODES(pDependencies), numDependencies);
  GRAPH(graph)->addNode(Node);
  Node->Msg += "WaitEvent";
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphEventWaitNodeGetEvent(hipGraphNode_t node,
                                         hipEvent_t *event_out) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!event_out)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(node)->getType();
  if (NodeType != hipGraphNodeTypeWaitEvent)
    RETURN(hipErrorInvalidValue);

  auto CastNode = static_cast<CHIPGraphNodeWaitEvent *>(node);
  if (!CastNode)
    CHIPERR_LOG_AND_THROW(
        "Node provided failed to cast to CHIPGraphNodeWaitEvent",
        hipErrorInvalidValue);

  *event_out = CastNode->getEvent();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphEventWaitNodeSetEvent(hipGraphNode_t node,
                                         hipEvent_t event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!node)
    RETURN(hipErrorInvalidValue);

  if (!event)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(node)->getType();
  if (NodeType != hipGraphNodeTypeWaitEvent)
    RETURN(hipErrorInvalidValue);

  auto CastNode = static_cast<CHIPGraphNodeWaitEvent *>(node);
  if (!CastNode)
    CHIPERR_LOG_AND_THROW(
        "Node provided failed to cast to CHIPGraphNodeWaitEvent",
        hipErrorInvalidValue);

  CastNode->setEvent(static_cast<chipstar::Event *>(event));
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGraphExecEventWaitNodeSetEvent(hipGraphExec_t hGraphExec,
                                             hipGraphNode_t hNode,
                                             hipEvent_t event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!hGraphExec)
    RETURN(hipErrorInvalidValue);

  if (!hNode)
    RETURN(hipErrorInvalidValue);

  if (!event)
    RETURN(hipErrorInvalidValue);

  // Check for the correct node type
  auto NodeType = NODE(hNode)->getType();
  if (NodeType != hipGraphNodeTypeWaitEvent)
    RETURN(hipErrorInvalidValue);

  static_cast<CHIPGraphNodeWaitEvent *>(
      findExecNode(hGraphExec, hNode, hipGraphNodeTypeWaitEvent))
      ->setEvent(static_cast<chipstar::Event *>(event));
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipStreamBeginCapture(hipStream_t stream,
                                 hipStreamCaptureMode mode) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!stream)
    RETURN(hipErrorStreamCaptureUnsupported);

  if (mode != hipStreamCaptureModeGlobal &&
      mode != hipStreamCaptureModeThreadLocal &&
      mode != hipStreamCaptureModeRelaxed)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = static_cast<chipstar::Queue *>(stream);

  if (ChipQueue == Backend->getActiveDevice()->getLegacyDefaultQueue())
    RETURN(hipErrorInvalidValue);

  // Check if the stream is already capturing
  if (ChipQueue->getCaptureStatus() ==
      hipStreamCaptureStatus::hipStreamCaptureStatusActive)
    RETURN(hipErrorIllegalState);

  ChipQueue->beginCapture(mode);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t *pGraph) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!pGraph)
    RETURN(hipErrorInvalidValue);

  if (!stream)
    RETURN(hipErrorIllegalState);

  auto ChipQueue = static_cast<chipstar::Queue *>(stream);

  if (!ChipQueue)
    RETURN(hipErrorInvalidValue);

  if (ChipQueue->getCaptureStatus() !=
      hipStreamCaptureStatus::hipStreamCaptureStatusActive)
    RETURN(hipErrorIllegalState);

  if (ChipQueue == Backend->getActiveDevice()->getLegacyDefaultQueue())
    RETURN(hipErrorInvalidValue);

  if (ChipQueue->getCaptureStatus() !=
      hipStreamCaptureStatus::hipStreamCaptureStatusActive)
    RETURN(hipErrorInvalidValue);

  // A stream that entered the capture through hipStreamWaitEvent cannot end
  // it; only the stream hipStreamBeginCapture was called on can.
  if (!ChipQueue->isCaptureOrigin())
    RETURN(hipErrorStreamCaptureUnmatched);

  CHIPGraph *Graph = ChipQueue->getCaptureGraph();
  if (!Graph)
    RETURN(hipErrorContextIsDestroyed);

  // Every captured leaf must be something the origin stream waits for: a
  // captured leaf outside the origin's dependency set is work on a forked
  // stream that was never joined back.
  const auto &Deps = ChipQueue->getCaptureDependencies();
  for (auto *Leaf : Graph->getLeafNodes()) {
    if (Leaf->MustJoin &&
        std::find(Deps.begin(), Deps.end(), Leaf) == Deps.end()) {
      ChipQueue->endCapture();
      delete Graph;
      *pGraph = nullptr;
      RETURN(hipErrorStreamCaptureUnjoined);
    }
  }

  ChipQueue->endCapture();
  *pGraph = Graph;
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipPointerGetAttributes(hipPointerAttribute_t *attributes,
                                   const void *ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  for (auto Dev : Backend->getDevices()) {
    auto AllocTracker = Dev->AllocTracker;
    auto AllocInfo = AllocTracker->getAllocInfo(ptr);
    if (AllocInfo) {
      attributes->allocationFlags = AllocInfo->Flags.getRaw();
      attributes->device = AllocInfo->Device;
      attributes->devicePointer = const_cast<void *>(ptr);
      attributes->isManaged = AllocInfo->Managed;
      attributes->type = AllocInfo->MemoryType;

      // Seems strange but the expected behavior is that if
      // hipPointerGetAttributes gets called with an offset host pointer, the
      // returned attributes should display the offset pointer as the host
      // pointer (as opposed to the base pointer of the allocation)
      attributes->hostPointer =
          AllocInfo->HostPtr ? const_cast<void *>(ptr) : nullptr;
      RETURN(hipSuccess);
    }
  }

  RETURN(hipErrorInvalidValue);
  CHIP_CATCH
}

hipError_t hipIpcOpenMemHandle(void **DevPtr, hipIpcMemHandle_t Handle,
                               unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipIpcCloseMemHandle(void *DevPtr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}
hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t *Handle, void *DevPtr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Handle)
    RETURN(hipErrorInvalidValue);

  if (!DevPtr)
    RETURN(hipErrorInvalidValue);

  // Check if the pointer is allocated
  auto Device = Backend->getActiveDevice();
  auto AllocTracker = Device->AllocTracker;
  auto AllocInfo = AllocTracker->getAllocInfo(DevPtr);
  if (!AllocInfo)
    CHIPERR_LOG_AND_THROW("Device pointer is not allocated!",
                          hipErrorInvalidValue);

  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipMemcpyWithStream(void *Dst, const void *Src, size_t SizeBytes,
                               hipMemcpyKind Kind, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);

  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone) {
    ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
    RETURN(hipErrorStreamCaptureInvalidated);
  }

  auto Status = ChipQueue->memCopy(Dst, Src, SizeBytes, Kind);
  RETURN(Status);
  CHIP_CATCH
};

hipError_t hipMemcpyPeer(void *Dst, int DstDeviceId, const void *Src,
                         int SrcDeviceId, size_t SizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
};
hipError_t hipMemRangeGetAttribute(void *Data, size_t DataSize,
                                   hipMemRangeAttribute Attribute,
                                   const void *DevPtr, size_t Count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Data, DevPtr);

  // Count of 0 is an error
  if (Count == 0) {
    RETURN(hipErrorInvalidValue);
  }

  // DataSize of 0 is an error
  if (DataSize == 0) {
    RETURN(hipErrorInvalidValue);
  }

  // Find the allocation info - check all devices
  chipstar::AllocationInfo *AllocInfo = nullptr;
  for (auto *Dev : Backend->getDevices()) {
    AllocInfo = Dev->AllocTracker->getAllocInfo(DevPtr);
    if (AllocInfo)
      break;
  }

  if (!AllocInfo) {
    RETURN(hipErrorInvalidValue);
  }

  bool IsManaged = AllocInfo->MemoryType == hipMemoryTypeManaged ||
                   AllocInfo->MemoryType == hipMemoryTypeUnified;
  if (!IsManaged && isManagedOnlyMemRangeAttribute(Attribute)) {
    RETURN(hipErrorInvalidValue);
  }

  switch (Attribute) {
  case hipMemRangeAttributeLastPrefetchLocation: {
    // DataSize must be exactly sizeof(int)
    if (DataSize != sizeof(int)) {
      RETURN(hipErrorInvalidValue);
    }
    int *PrefetchLoc = static_cast<int *>(Data);
    *PrefetchLoc = AllocInfo->LastPrefetchLocation;
    break;
  }
  case hipMemRangeAttributeReadMostly: {
    // DataSize must be exactly sizeof(int)
    if (DataSize != sizeof(int)) {
      RETURN(hipErrorInvalidValue);
    }
    int *ReadMostly = static_cast<int *>(Data);
    *ReadMostly = AllocInfo->ReadMostly ? 1 : 0;
    break;
  }
  case hipMemRangeAttributePreferredLocation: {
    // DataSize must be exactly sizeof(int)
    if (DataSize != sizeof(int)) {
      RETURN(hipErrorInvalidValue);
    }
    int *PrefLoc = static_cast<int *>(Data);
    *PrefLoc = AllocInfo->PreferredLocation;
    break;
  }
  case hipMemRangeAttributeAccessedBy: {
    // DataSize must be a multiple of sizeof(int)
    if (DataSize == 0 || (DataSize % sizeof(int)) != 0) {
      RETURN(hipErrorInvalidValue);
    }
    int *AccessedBy = static_cast<int *>(Data);
    size_t MaxDevices = DataSize / sizeof(int);
    size_t NumDevices = std::min(MaxDevices, AllocInfo->AccessedBy.size());
    for (size_t i = 0; i < NumDevices; ++i) {
      AccessedBy[i] = AllocInfo->AccessedBy[i];
    }
    // Fill remaining with hipInvalidDeviceId (-2)
    for (size_t i = NumDevices; i < MaxDevices; ++i) {
      AccessedBy[i] = hipInvalidDeviceId;
    }
    break;
  }
  case hipMemRangeAttributeCoherencyMode: {
    if (DataSize != sizeof(hipMemRangeCoherencyMode)) {
      RETURN(hipErrorInvalidValue);
    }
    hipMemRangeCoherencyMode *Mode = static_cast<hipMemRangeCoherencyMode *>(Data);
    *Mode = getCoherencyMode(*AllocInfo);
    break;
  }
  default:
    RETURN(hipErrorInvalidValue);
  }

  RETURN(hipSuccess);
  CHIP_CATCH
};

hipError_t hipMemcpyPeerAsync(void *Dst, int DstDeviceId, const void *Src,
                              int SrcDevice, size_t SizeBytes,
                              hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
};

// Host memory is skipped: a registered range may be part of a larger buffer.
static void checkCopyBounds(const void *Ptr, size_t Size) {
  auto *Info = Backend->getActiveDevice()->AllocTracker->getAllocInfo(Ptr);
  if (Info && !Info->IsHostRegistered &&
      Info->MemoryType != hipMemoryTypeHost &&
      Size > Info->Size - (static_cast<const char *>(Ptr) -
                           static_cast<const char *>(Info->DevPtr)))
    CHIPERR_LOG_AND_THROW("Copy exceeds the allocation.", hipErrorInvalidValue);
}

static inline hipError_t hipMemcpyAsyncInternal(void *Dst, const void *Src,
                                                size_t SizeBytes,
                                                hipMemcpyKind Kind,
                                                hipStream_t Stream) {
  if (SizeBytes == 0)
    return hipSuccess;
  NULLCHECK(Dst, Src);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);
  checkCopyBounds(Dst, SizeBytes);
  checkCopyBounds(Src, SizeBytes);
  LOCK(ChipQueue->QueueMtx);

  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpy>(Dst, Src, SizeBytes,
                                                       Kind)) {
    return hipSuccess;
  }

  if (Kind == hipMemcpyHostToHost) {
    // Host-to-Host is always synchronous via memcpy
    memcpy(Dst, Src, SizeBytes);
    return hipSuccess;
  } else if (Kind == hipMemcpyDeviceToDevice) {
    // Device-to-Device is always asynchronous
    ChipQueue->memCopyAsync(Dst, Src, SizeBytes, Kind);
    return hipSuccess;
  } else {
    // Host-to-Device or Device-to-Host: Check if host memory is pageable
    bool isPageable = false;
    const void *hostPtr = nullptr;

    if (Kind == hipMemcpyHostToDevice) {
      hostPtr = Src;
    } else { // hipMemcpyDeviceToHost
      hostPtr = Dst;
    }

    auto AllocTracker = Backend->getActiveDevice()->AllocTracker;
    auto AllocInfo = AllocTracker->getAllocInfo(hostPtr);

    if (!AllocInfo || (AllocInfo->MemoryType != hipMemoryTypeHost &&
                       !AllocInfo->IsHostRegistered)) {
      isPageable = true;
    }

    if (isPageable) {
      // Use synchronous copy for pageable host memory
      logDebug("Using synchronous memCopy for pageable host memory transfer.");
      return ChipQueue->memCopy(Dst, Src, SizeBytes, Kind);
    } else {
      // Use asynchronous copy for pinned host memory or device memory
      ChipQueue->memCopyAsync(Dst, Src, SizeBytes, Kind);
      return hipSuccess;
    }
  }
}

hipError_t hipMemcpyAsync(void *Dst, const void *Src, size_t SizeBytes,
                          hipMemcpyKind Kind, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyAsyncInternal(Dst, Src, SizeBytes, Kind, Stream));
  CHIP_CATCH
}

static inline hipError_t
hipMemcpy2DAsyncInternal(void *Dst, size_t DPitch, const void *Src,
                         size_t SPitch, size_t Width, size_t Height,
                         hipMemcpyKind Kind, hipStream_t Stream) {
  NULLCHECK(Dst, Src);

  if (DPitch < 1)
    CHIPERR_LOG_AND_THROW("DPitch <= 0", hipErrorInvalidValue);
  if (SPitch < 1)
    CHIPERR_LOG_AND_THROW("SPitch <= 0", hipErrorInvalidValue);
  if (Width > DPitch)
    CHIPERR_LOG_AND_THROW("Width > DPitch", hipErrorInvalidValue);
  if (Height * Width == 0)
    return hipSuccess;

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);
  LOCK(ChipQueue->QueueMtx); // prevent interruptions

  const hipMemcpy3DParms Params = {
      /* hipArray_t srcArray */ nullptr,
      /* struct hipPos srcPos */ make_hipPos(1, 1, 1),
      /* struct hipPitchedPtr srcPtr */
      make_hipPitchedPtr(const_cast<void *>(Src), SPitch, Width, Height),
      /* hipArray_t dstArray */ nullptr,
      /* struct hipPos dstPos */ make_hipPos(1, 1, 1),
      /* struct hipPitchedPtr dstPtr */
      make_hipPitchedPtr(Dst, DPitch, Width, Height),
      /* struct hipExtent extent */ make_hipExtent(Width, Height, 1),
      /* enum hipMemcpyKind kind */ Kind};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpy>(Params)) {
    return hipSuccess;
  }

  if (SPitch == 0)
    SPitch = Width;
  if (DPitch == 0)
    DPitch = Width;

  if (SPitch == 0 || DPitch == 0)
    return hipErrorInvalidValue;

  ChipQueue->memCopyAsync2D(Dst, DPitch, Src, SPitch, Width, Height, Kind);

  return hipSuccess;
}

hipError_t hipMemcpy2DAsync(void *Dst, size_t DPitch, const void *Src,
                            size_t SPitch, size_t Width, size_t Height,
                            hipMemcpyKind Kind, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpy2DAsyncInternal(Dst, DPitch, Src, SPitch, Width, Height, Kind,
                                  Stream));
  CHIP_CATCH
}

// First byte of one end of a 2D copy; for an array, Pitch becomes its row size.
static char *memcpy2DEnd(chipstar::Device &Dev, hipMemoryType Type,
                         const void *Host, const void *Device,
                         const hipArray *Array, size_t &Pitch, size_t X,
                         size_t Y, size_t Width, size_t Height) {
  const void *Base = Type == hipMemoryTypeHost ? Host : Device;
  if (Type != hipMemoryTypeHost && Type != hipMemoryTypeDevice &&
      Type != hipMemoryTypeManaged && Type != hipMemoryTypeArray &&
      Type != hipMemoryTypeUnified)
    CHIPERR_LOG_AND_THROW("Invalid memory type", hipErrorInvalidValue);
  if (Type == hipMemoryTypeArray) {
    auto *Info = Array ? Dev.AllocTracker->getAllocInfo(Array->data) : nullptr;
    size_t Rows = Array ? std::max<size_t>(Array->height, 1) : 0;
    if (!Info || Y > Rows || Height > Rows - Y)
      CHIPERR_LOG_AND_THROW("Copy outside of the array", hipErrorInvalidValue);
    Base = Array->data;
    // Only non-driver arrays have depth set.
    Pitch = Info->Size / Rows /
            (Array->isDrv ? 1 : std::max<size_t>(Array->depth, 1));
  }
  // hipDeviceAttributeMaxPitch is an int.
  if (!Base || Pitch > INT32_MAX || Width > Pitch || X > Pitch - Width)
    CHIPERR_LOG_AND_THROW("Invalid pointer or pitch", hipErrorInvalidValue);
  return static_cast<char *>(const_cast<void *>(Base)) + Y * Pitch + X;
}

static inline hipError_t
hipMemcpyParam2DAsyncInternal(const hip_Memcpy2D *PCopy, hipStream_t Stream) {
  size_t Width = PCopy->WidthInBytes, Height = PCopy->Height;
  // A zero pitch on a linear end copies nothing, as hip-tests expects.
  if (Width == 0 || Height == 0 ||
      (PCopy->srcMemoryType != hipMemoryTypeArray && PCopy->srcPitch == 0) ||
      (PCopy->dstMemoryType != hipMemoryTypeArray && PCopy->dstPitch == 0))
    return hipSuccess;

  auto &Dev =
      *Backend->findQueue(static_cast<chipstar::Queue *>(Stream))->getDevice();
  size_t SrcPitch = PCopy->srcPitch, DstPitch = PCopy->dstPitch;
  char *Src = memcpy2DEnd(Dev, PCopy->srcMemoryType, PCopy->srcHost,
                          PCopy->srcDevice, PCopy->srcArray, SrcPitch,
                          PCopy->srcXInBytes, PCopy->srcY, Width, Height);
  char *Dst = memcpy2DEnd(Dev, PCopy->dstMemoryType, PCopy->dstHost,
                          PCopy->dstDevice, PCopy->dstArray, DstPitch,
                          PCopy->dstXInBytes, PCopy->dstY, Width, Height);

  return hipMemcpy2DAsyncInternal(Dst, DstPitch, Src, SrcPitch, Width, Height,
                                  hipMemcpyDefault, Stream);
}

hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D *PCopy,
                                 hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(PCopy);
  RETURN(hipMemcpyParam2DAsyncInternal(PCopy, Stream));
  CHIP_CATCH
}

//*****************************************************************************
//*****************************************************************************
//*****************************************************************************

// In new HIP launch API, the compiler (clang) emits approximately
// the following (pseudo) code for a_kernel<<<G, B, M, S>>>(A, B, ...)
// call:
//
//   if (__hipPushCallConfiguration(G, B, M, S))
//     __device_stub_a_kernel(A, B, ...);
//
// And:
//
//   void __device_stub_a_kernel(T0 A, T1 B, ...) {
//     dim3 G, B;
//     size_t M;
//     hipStream_t S;
//     __popPopCallConfiguration(&G, &B, &M, &S);
//     void *Args[] = { &A, &B, ... };
//     hipLaunchKernel(__device_stub_a_kernel, G, B, Args, M, S);
//   }

struct CallConfig {
  dim3 GridDim;
  dim3 BlockDim;
  size_t SharedMem;
  hipStream_t Stream;
  CallConfig(dim3 TheGridDim, dim3 TheBlockDim, size_t TheSharedMem,
             hipStream_t TheStream)
      : GridDim(TheGridDim), BlockDim(TheBlockDim), SharedMem(TheSharedMem),
        Stream(TheStream) {}
};

static thread_local std::stack<CallConfig> CallConfigStack;

hipError_t __hipPushCallConfiguration(dim3 GridDim, dim3 BlockDim,
                                      size_t SharedMem,
                                      hipStream_t Stream) try {
  logDebug("__hipPushCallConfiguration()");

  CallConfigStack.emplace(GridDim, BlockDim, SharedMem, Stream);

  return hipSuccess;
} catch (...) {
  logError("Unexpected error in hipPushCallConfiguration()");
  return hipErrorUnknown;
}

hipError_t __hipPopCallConfiguration(dim3 *GridDim, dim3 *BlockDim,
                                     size_t *SharedMem,
                                     hipStream_t *Stream) try {

  logDebug("__hipPopCallConfiguration()");

  // __hipPopCallConfiguration() is called almost immediately after
  // __hipPushCallConfiguration() so this should never be empty.
  assert(CallConfigStack.size());

  *GridDim = CallConfigStack.top().GridDim;
  *BlockDim = CallConfigStack.top().BlockDim;
  *SharedMem = CallConfigStack.top().SharedMem;
  *Stream = CallConfigStack.top().Stream;
  CallConfigStack.pop();

  return hipSuccess;
} catch (...) {
  logError("Unexpected error in hipPopCallConfiguration()");
  return hipErrorUnknown;
}

hipError_t hipGetDevice(int *DeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!DeviceId)
    RETURN(hipErrorInvalidValue);

  chipstar::Device *ChipDev = Backend->getActiveDevice();
  *DeviceId = ChipDev->getDeviceId();

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGetDeviceCount(int *Count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Count);

  *Count = Backend->getNumDevices();

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipSetDevice(int DeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (DeviceId < 0 || DeviceId >= Backend->getNumDevices())
    RETURN(hipErrorInvalidDevice);

  chipstar::Device *SelectedDevice = Backend->getDevices()[DeviceId];
  Backend->setActiveDevice(SelectedDevice);

  RETURN(hipSuccess);
  CHIP_CATCH
}

static inline hipError_t hipDeviceSynchronizeInternal(void) {
  auto Dev = Backend->getActiveDevice();
  LOCK(Dev->QueueAddRemoveMtx); // prevents queues from being destryed while
                                // iterating
  for (auto Q : Dev->getQueuesNoLock())
    Q->finish();

  Backend->getActiveDevice()->getLegacyDefaultQueue()->finish();
  if (Backend->getActiveDevice()->isPerThreadStreamUsed()) {
    Backend->getActiveDevice()->getPerThreadDefaultQueue()->finish();
  }

  return hipSuccess;
}

hipError_t hipDeviceSynchronize(void) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipDeviceSynchronizeInternal());
  CHIP_CATCH
}

hipError_t hipDeviceReset(void) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  chipstar::Device *ChipDev = Backend->getActiveDevice();

  ChipDev->reset();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceGet(hipDevice_t *Device, int Ordinal) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Device);
  ERROR_CHECK_DEVNUM(Ordinal);

  /// Since the tests are written such that hipDevice_t is an int, this function
  /// is strange
  *Device = Ordinal;

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceComputeCapability(int *Major, int *Minor,
                                      hipDevice_t Device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Major, Minor);
  ERROR_CHECK_DEVNUM(Device);

  hipDeviceProp_t Props;
  Backend->getDevices()[Device]->copyDeviceProperties(&Props);

  if (Major)
    *Major = Props.major;
  if (Minor)
    *Minor = Props.minor;

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceGetAttribute(int *RetPtr, hipDeviceAttribute_t Attr,
                                 int DeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(RetPtr);
  ERROR_CHECK_DEVNUM(DeviceId);

  *RetPtr = Backend->getDevices()[DeviceId]->getAttr(Attr);
  if (*RetPtr == -1)
    RETURN(hipErrorInvalidValue);
  else
    RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipGetDeviceProperties(hipDeviceProp_t *Prop, int DeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Prop);
  ERROR_CHECK_DEVNUM(DeviceId);

  Backend->getDevices()[DeviceId]->copyDeviceProperties(Prop);

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceGetLimit(size_t *PValue, enum hipLimit_t Limit) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(PValue);

  auto Device = Backend->getActiveDevice();
  switch (Limit) {
  case hipLimitMallocHeapSize:
    *PValue = Device->getMaxMallocSize();
    break;
  case hipLimitPrintfFifoSize:
    UNIMPLEMENTED(hipErrorNotSupported);
    break;
  default:
    CHIPERR_LOG_AND_THROW("Unsupported limit", hipErrorUnsupportedLimit);
  }

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceGetName(char *Name, int Len, hipDevice_t Device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Name)
    RETURN(hipErrorInvalidValue);
  ERROR_CHECK_DEVNUM(Device);

  std::string DeviceName = (Backend->getDevices()[Device])->getName();

  size_t NameLen = DeviceName.size();
  NameLen = (NameLen < (size_t)Len ? NameLen : Len - 1);
  memcpy(Name, DeviceName.data(), NameLen);
  Name[NameLen] = 0;
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipDeviceTotalMem(size_t *Bytes, hipDevice_t Device) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Bytes)
    RETURN(hipErrorInvalidValue);

  if (Device < 0 || Device >= Backend->getNumDevices())
    RETURN(hipErrorInvalidDevice);

  if (Bytes)
    *Bytes = (Backend->getDevices()[Device])->getGlobalMemSize();
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipDeviceSetCacheConfig(hipFuncCache_t CacheCfg) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  Backend->getActiveDevice()->setCacheConfig(CacheCfg);

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceGetCacheConfig(hipFuncCache_t *CacheCfg) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!CacheCfg)
    RETURN(hipErrorInvalidValue);

  if (CacheCfg)
    *CacheCfg = Backend->getActiveDevice()->getCacheConfig();
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipDeviceGetSharedMemConfig(hipSharedMemConfig *Cfg) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Cfg)
    RETURN(hipErrorInvalidValue);

  if (Cfg)
    *Cfg = Backend->getActiveDevice()->getSharedMemConfig();
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipDeviceSetSharedMemConfig(hipSharedMemConfig Cfg) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  // Invalid Cfg check
  if (Cfg != hipSharedMemBankSizeDefault &&
      Cfg != hipSharedMemBankSizeFourByte &&
      Cfg != hipSharedMemBankSizeEightByte ) {
    RETURN(hipErrorInvalidValue);
  }
  
  Backend->getActiveDevice()->setSharedMemConfig(Cfg);
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipFuncSetCacheConfig(const void *Func, hipFuncCache_t Cfg) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Func)
    RETURN(hipErrorInvalidDeviceFunction);
  if (static_cast<unsigned>(Cfg) > hipFuncCachePreferEqual)
    RETURN(hipErrorInvalidValue);

  // 'Cfg' is ignored for now - API documentation allows it.
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipDeviceGetPCIBusId(char *PciBusId, int Len, int DeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(PciBusId);
  ERROR_CHECK_DEVNUM(DeviceId);

  if (!PciBusId)
    RETURN(hipErrorInvalidValue);

  if (DeviceId < 0 || DeviceId >= Backend->getNumDevices())
    RETURN(hipErrorInvalidDevice);

  const int requiredLen =
      13; // Format "%04x:%02x:%02x" => 12 characters + null terminator
  if (Len < requiredLen) {
    snprintf(PciBusId, Len, "%04x:%02x", 0, 0); // Partial filling
    PciBusId[Len - 1] = '\0';                   // Ensure null termination
    RETURN(hipErrorInvalidValue); // Return error if buffer is too small
  }

  chipstar::Device *Dev = Backend->getDevices()[DeviceId];

  hipDeviceProp_t Prop;
  Dev->copyDeviceProperties(&Prop);
  snprintf(PciBusId, Len, "%04x:%02x:%02x", Prop.pciDomainID, Prop.pciBusID,
           Prop.pciDeviceID);
  PciBusId[Len - 1] = '\0'; // Ensure null termination

  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipDeviceGetByPCIBusId(int *DeviceId, const char *PciBusId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(DeviceId, PciBusId);

  int PciDomainID, PciBusID, PciDeviceID;
  int Err =
      sscanf(PciBusId, "%4x:%4x:%4x", &PciDomainID, &PciBusID, &PciDeviceID);
  if (Err == EOF || Err < 3)
    RETURN(hipErrorInvalidValue);
  for (size_t DevIdx = 0; DevIdx < Backend->getNumDevices(); DevIdx++) {
    chipstar::Device *Dev = Backend->getDevices()[DevIdx];
    if (Dev->hasPCIBusId(PciDomainID, PciBusID, PciDeviceID)) {
      *DeviceId = DevIdx;
      RETURN(hipSuccess);
    }
  }

  RETURN(hipErrorInvalidDevice);
  CHIP_CATCH
}

hipError_t hipSetDeviceFlags(unsigned Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  // Invalid flag check
  if (Flags != hipDeviceScheduleAuto && Flags != hipDeviceScheduleSpin &&
      Flags != hipDeviceScheduleYield &&
      Flags != hipDeviceScheduleBlockingSync &&
      Flags != hipDeviceMapHost) {
    RETURN(hipErrorInvalidValue);
  }

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceCanAccessPeer(int *CanAccessPeer, int DeviceId,
                                  int PeerDeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(CanAccessPeer);
  ERROR_CHECK_DEVNUM(DeviceId);
  ERROR_CHECK_DEVNUM(PeerDeviceId);

  if (DeviceId == PeerDeviceId) {
    *CanAccessPeer = 0;
    RETURN(hipSuccess);
  }

  chipstar::Device *Dev = Backend->getDevices()[DeviceId];
  chipstar::Device *Peer = Backend->getDevices()[PeerDeviceId];

  *CanAccessPeer = Dev->getPeerAccess(Peer);

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceEnablePeerAccess(int PeerDeviceId, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  chipstar::Device *Dev = Backend->getActiveDevice();
  chipstar::Device *Peer = Backend->getDevices()[PeerDeviceId];

  RETURN(Dev->setPeerAccess(Peer, Flags, true));
  CHIP_CATCH
}

hipError_t hipDeviceDisablePeerAccess(int PeerDeviceId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  chipstar::Device *Dev = Backend->getActiveDevice();
  chipstar::Device *Peer = Backend->getDevices()[PeerDeviceId];

  RETURN(Dev->setPeerAccess(Peer, 0, false));
  CHIP_CATCH
}

hipError_t hipChooseDevice(int *DeviceId, const hipDeviceProp_t *Prop) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(DeviceId, Prop);

  chipstar::Device *Dev = Backend->findDeviceMatchingProps(Prop);
  if (!Dev)
    RETURN(hipErrorInvalidValue);

  *DeviceId = Dev->getDeviceId();

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDriverGetVersion(int *DriverVersion) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!DriverVersion)
    RETURN(hipErrorInvalidValue);

  *DriverVersion = 4;
  logWarn("Driver version is hardcoded to 4");
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipRuntimeGetVersion(int *RuntimeVersion) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(RuntimeVersion);

  if (RuntimeVersion) {
    *RuntimeVersion = CHIPSTAR_MAJOR_VERSION * 10000000 +
                      CHIPSTAR_MINOR_VERSION * 100000 + CHIPSTAR_PATCH_VERSION;
    RETURN(hipSuccess);
  } else
    RETURN(hipErrorInvalidValue);

  CHIP_CATCH
}

hipError_t hipGetLastError(void) {
  // No runtime initialization here as the function does not depend on the
  // driver nor the driver affects the answer.
  LOCK(ApiMtx);

  hipError_t Temp = CHIPTlsLastError;
  CHIPTlsLastError = hipSuccess;
  return Temp;
}

hipError_t hipPeekAtLastError(void) {
  // No runtime initialization here as the function does not depend on the
  // driver nor the driver affects the answer.
  return CHIPTlsLastError;
}

const char *hipGetErrorNameInternal(hipError_t HipError) {
  switch (HipError) {
  case hipSuccess:
    return "hipSuccess";
  case hipErrorOutOfMemory:
    return "hipErrorOutOfMemory";
  case hipErrorNotInitialized:
    return "hipErrorNotInitialized";
  case hipErrorDeinitialized:
    return "hipErrorDeinitialized";
  case hipErrorProfilerDisabled:
    return "hipErrorProfilerDisabled";
  case hipErrorProfilerNotInitialized:
    return "hipErrorProfilerNotInitialized";
  case hipErrorProfilerAlreadyStarted:
    return "hipErrorProfilerAlreadyStarted";
  case hipErrorProfilerAlreadyStopped:
    return "hipErrorProfilerAlreadyStopped";
  case hipErrorInvalidImage:
    return "hipErrorInvalidImage";
  case hipErrorInvalidContext:
    return "hipErrorInvalidContext";
  case hipErrorContextAlreadyCurrent:
    return "hipErrorContextAlreadyCurrent";
  case hipErrorMapFailed:
    return "hipErrorMapFailed";
  case hipErrorUnmapFailed:
    return "hipErrorUnmapFailed";
  case hipErrorArrayIsMapped:
    return "hipErrorArrayIsMapped";
  case hipErrorAlreadyMapped:
    return "hipErrorAlreadyMapped";
  case hipErrorNoBinaryForGpu:
    return "hipErrorNoBinaryForGpu";
  case hipErrorAlreadyAcquired:
    return "hipErrorAlreadyAcquired";
  case hipErrorNotMapped:
    return "hipErrorNotMapped";
  case hipErrorNotMappedAsArray:
    return "hipErrorNotMappedAsArray";
  case hipErrorNotMappedAsPointer:
    return "hipErrorNotMappedAsPointer";
  case hipErrorECCNotCorrectable:
    return "hipErrorECCNotCorrectable";
  case hipErrorUnsupportedLimit:
    return "hipErrorUnsupportedLimit";
  case hipErrorContextAlreadyInUse:
    return "hipErrorContextAlreadyInUse";
  case hipErrorPeerAccessUnsupported:
    return "hipErrorPeerAccessUnsupported";
  case hipErrorInvalidKernelFile:
    return "hipErrorInvalidKernelFile";
  case hipErrorInvalidGraphicsContext:
    return "hipErrorInvalidGraphicsContext";
  case hipErrorInvalidSource:
    return "hipErrorInvalidSource";
  case hipErrorFileNotFound:
    return "hipErrorFileNotFound";
  case hipErrorSharedObjectSymbolNotFound:
    return "hipErrorSharedObjectSymbolNotFound";
  case hipErrorSharedObjectInitFailed:
    return "hipErrorSharedObjectInitFailed";
  case hipErrorOperatingSystem:
    return "hipErrorOperatingSystem";
  case hipErrorSetOnActiveProcess:
    return "hipErrorSetOnActiveProcess";
  case hipErrorInvalidHandle:
    return "hipErrorInvalidHandle";
  case hipErrorNotFound:
    return "hipErrorNotFound";
  case hipErrorIllegalAddress:
    return "hipErrorIllegalAddress";
  case hipErrorInvalidSymbol:
    return "hipErrorInvalidSymbol";
  case hipErrorMissingConfiguration:
    return "hipErrorMissingConfiguration";
  case hipErrorLaunchFailure:
    return "hipErrorLaunchFailure";
  case hipErrorPriorLaunchFailure:
    return "hipErrorPriorLaunchFailure";
  case hipErrorLaunchTimeOut:
    return "hipErrorLaunchTimeOut";
  case hipErrorLaunchOutOfResources:
    return "hipErrorLaunchOutOfResources";
  case hipErrorInvalidDeviceFunction:
    return "hipErrorInvalidDeviceFunction";
  case hipErrorInvalidConfiguration:
    return "hipErrorInvalidConfiguration";
  case hipErrorInvalidDevice:
    return "hipErrorInvalidDevice";
  case hipErrorInvalidValue:
    return "hipErrorInvalidValue";
  case hipErrorInvalidDevicePointer:
    return "hipErrorInvalidDevicePointer";
  case hipErrorInvalidMemcpyDirection:
    return "hipErrorInvalidMemcpyDirection";
  case hipErrorUnknown:
    return "hipErrorUnknown";
  case hipErrorNotReady:
    return "hipErrorNotReady";
  case hipErrorNoDevice:
    return "hipErrorNoDevice";
  case hipErrorPeerAccessAlreadyEnabled:
    return "hipErrorPeerAccessAlreadyEnabled";
  case hipErrorNotSupported:
    return "hipErrorNotSupported";
  case hipErrorPeerAccessNotEnabled:
    return "hipErrorPeerAccessNotEnabled";
  case hipErrorRuntimeMemory:
    return "hipErrorRuntimeMemory";
  case hipErrorRuntimeOther:
    return "hipErrorRuntimeOther";
  case hipErrorHostMemoryAlreadyRegistered:
    return "hipErrorHostMemoryAlreadyRegistered";
  case hipErrorHostMemoryNotRegistered:
    return "hipErrorHostMemoryNotRegistered";
  case hipErrorIllegalState:
    return "hipErrorIllegalState";
  case hipErrorContextIsDestroyed:
    return "hipErrorContextIsDestroyed";
  case hipErrorAssert:
    return "hipErrorAssert";
  case hipErrorCooperativeLaunchTooLarge:
    return "hipErrorCooperativeLaunchTooLarge";
  case hipErrorInvalidPitchValue:
    return "hipErrorInvalidPitchValue";
  case hipErrorInsufficientDriver:
    return "hipErrorInsufficientDriver";
  case hipErrorStreamCaptureUnsupported:
    return "hipErrorStreamCaptureUnsupported";
  case hipErrorStreamCaptureInvalidated:
    return "hipErrorStreamCaptureInvalidated";
  case hipErrorStreamCaptureMerge:
    return "hipErrorStreamCaptureMerge";
  case hipErrorStreamCaptureUnmatched:
    return "hipErrorStreamCaptureUnmatched";
  case hipErrorStreamCaptureUnjoined:
    return "hipErrorStreamCaptureUnjoined";
  case hipErrorStreamCaptureIsolation:
    return "hipErrorStreamCaptureIsolation";
  case hipErrorStreamCaptureImplicit:
    return "hipErrorStreamCaptureImplicit";
  case hipErrorCapturedEvent:
    return "hipErrorCapturedEvent";
  case hipErrorStreamCaptureWrongThread:
    return "hipErrorStreamCaptureWrongThread";
  case hipErrorGraphExecUpdateFailure:
    return "hipErrorGraphExecUpdateFailure";
  case hipErrorInvalidChannelDescriptor:
    return "hipErrorInvalidChannelDescriptor";
  case hipErrorInvalidTexture:
    return "hipErrorInvalidTexture";
  case hipErrorTbd:
    return "hipErrorTbd";
  default:
    return "hipErrorUnknown";
  }
}

const char *hipGetErrorName(hipError_t HipError) {
  return hipGetErrorNameInternal(HipError);
}

// Descriptions match ROCm clr hipamd/src/hip_error.cpp ihipGetErrorString.
static const char *hipGetErrorStringInternal(hipError_t HipError) {
  switch (HipError) {
  case hipSuccess:
    return "no error";
  case hipErrorOutOfMemory:
    return "out of memory";
  case hipErrorNotInitialized:
    return "initialization error";
  case hipErrorDeinitialized:
    return "driver shutting down";
  case hipErrorProfilerDisabled:
    return "profiler disabled while using external profiling tool";
  case hipErrorProfilerNotInitialized:
    return "profiler is not initialized";
  case hipErrorProfilerAlreadyStarted:
    return "profiler already started";
  case hipErrorProfilerAlreadyStopped:
    return "profiler already stopped";
  case hipErrorInvalidImage:
    return "device kernel image is invalid";
  case hipErrorInvalidContext:
    return "invalid device context";
  case hipErrorContextAlreadyCurrent:
    return "context is already current context";
  case hipErrorMapFailed:
    return "mapping of buffer object failed";
  case hipErrorUnmapFailed:
    return "unmapping of buffer object failed";
  case hipErrorArrayIsMapped:
    return "array is mapped";
  case hipErrorAlreadyMapped:
    return "resource already mapped";
  case hipErrorNoBinaryForGpu:
    return "no kernel image is available for execution on the device";
  case hipErrorAlreadyAcquired:
    return "resource already acquired";
  case hipErrorNotMapped:
    return "resource not mapped";
  case hipErrorNotMappedAsArray:
    return "resource not mapped as array";
  case hipErrorNotMappedAsPointer:
    return "resource not mapped as pointer";
  case hipErrorECCNotCorrectable:
    return "uncorrectable ECC error encountered";
  case hipErrorUnsupportedLimit:
    return "limit is not supported on this architecture";
  case hipErrorContextAlreadyInUse:
    return "exclusive-thread device already in use by a different thread";
  case hipErrorPeerAccessUnsupported:
    return "peer access is not supported between these two devices";
  case hipErrorInvalidKernelFile:
    return "invalid kernel file";
  case hipErrorInvalidGraphicsContext:
    return "invalid OpenGL or DirectX context";
  case hipErrorInvalidSource:
    return "device kernel image is invalid";
  case hipErrorFileNotFound:
    return "file not found";
  case hipErrorSharedObjectSymbolNotFound:
    return "shared object symbol not found";
  case hipErrorSharedObjectInitFailed:
    return "shared object initialization failed";
  case hipErrorOperatingSystem:
    return "OS call failed or operation not supported on this OS";
  case hipErrorSetOnActiveProcess:
    return "cannot set while device is active in this process";
  case hipErrorInvalidHandle:
    return "invalid resource handle";
  case hipErrorNotFound:
    return "named symbol not found";
  case hipErrorIllegalAddress:
    return "an illegal memory access was encountered";
  case hipErrorInvalidSymbol:
    return "invalid device symbol";
  case hipErrorMissingConfiguration:
    return "__global__ function call is not configured";
  case hipErrorLaunchFailure:
    return "unspecified launch failure";
  case hipErrorPriorLaunchFailure:
    return "unspecified launch failure in prior launch";
  case hipErrorLaunchTimeOut:
    return "the launch timed out and was terminated";
  case hipErrorLaunchOutOfResources:
    return "too many resources requested for launch";
  case hipErrorInvalidDeviceFunction:
    return "invalid device function";
  case hipErrorInvalidConfiguration:
    return "invalid configuration argument";
  case hipErrorInvalidDevice:
    return "invalid device ordinal";
  case hipErrorInvalidValue:
    return "invalid argument";
  case hipErrorInvalidDevicePointer:
    return "invalid device pointer";
  case hipErrorInvalidMemcpyDirection:
    return "invalid copy direction for memcpy";
  case hipErrorNotReady:
    return "device not ready";
  case hipErrorNoDevice:
    return "no ROCm-capable device is detected";
  case hipErrorPeerAccessAlreadyEnabled:
    return "peer access is already enabled";
  case hipErrorNotSupported:
    return "operation not supported";
  case hipErrorPeerAccessNotEnabled:
    return "peer access has not been enabled";
  case hipErrorRuntimeMemory:
    return "runtime memory call returned error";
  case hipErrorRuntimeOther:
    return "runtime call other than memory returned error";
  case hipErrorHostMemoryAlreadyRegistered:
    return "part or all of the requested memory range is already mapped";
  case hipErrorHostMemoryNotRegistered:
    return "pointer does not correspond to a registered memory region";
  case hipErrorInvalidPitchValue:
    return "invalid pitch argument";
  case hipErrorInsufficientDriver:
    return "driver version is insufficient for runtime version";
  case hipErrorIllegalState:
    return "the operation cannot be performed in the present state";
  case hipErrorContextIsDestroyed:
    return "context is destroyed";
  case hipErrorAssert:
    return "device-side assert triggered";
  case hipErrorCooperativeLaunchTooLarge:
    return "too many blocks in cooperative launch";
  case hipErrorStreamCaptureUnsupported:
    return "operation not permitted when stream is capturing";
  case hipErrorStreamCaptureInvalidated:
    return "operation failed due to a previous error during capture";
  case hipErrorStreamCaptureMerge:
    return "operation would result in a merge of separate capture sequences";
  case hipErrorStreamCaptureUnmatched:
    return "capture was not ended in the same stream as it began";
  case hipErrorStreamCaptureUnjoined:
    return "capturing stream has unjoined work";
  case hipErrorStreamCaptureIsolation:
    return "dependency created on uncaptured work in another stream";
  case hipErrorStreamCaptureImplicit:
    return "operation would make the legacy stream depend on a capturing blocking stream";
  case hipErrorCapturedEvent:
    return "operation not permitted on an event last recorded in a capturing stream";
  case hipErrorStreamCaptureWrongThread:
    return "attempt to terminate a thread-local capture sequence from another thread";
  case hipErrorGraphExecUpdateFailure:
    return "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update";
  case hipErrorInvalidChannelDescriptor:
    return "invalid resource description of texture passed to the api";
  case hipErrorInvalidTexture:
    return "invalid texture object passed to the api";
  default:
    return "unknown error";
  }
}

const char *hipGetErrorString(hipError_t HipError) {
  return hipGetErrorStringInternal(HipError);
}

static inline hipError_t
hipStreamCreateWithPriorityInternal(hipStream_t *Stream, unsigned int Flags,
                                    int Priority) {
  if (!Stream)
    CHIPERR_LOG_AND_THROW("Stream pointer is null", hipErrorInvalidValue);

  chipstar::Device *Dev = Backend->getActiveDevice();

  chipstar::QueueFlags FlagsParsed{Flags};

  // Clamp priority between min and max
  auto MaxPriority = 0;
  auto MinPriority = Backend->getQueuePriorityRange();
  auto ClampedPriority = std::min(MinPriority, std::max(MaxPriority, Priority));
  chipstar::Queue *ChipQueue =
      Dev->createQueueAndRegister(FlagsParsed, ClampedPriority);
  *Stream = ChipQueue;
  return hipSuccess;
}

hipError_t hipStreamCreate(hipStream_t *Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipStreamCreateWithPriorityInternal(Stream, 0, 1));
  CHIP_CATCH
}

hipError_t hipStreamCreateWithFlags(hipStream_t *Stream, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipStreamCreateWithPriorityInternal(Stream, Flags, 1));
  CHIP_CATCH
}

hipError_t hipStreamCreateWithPriority(hipStream_t *Stream, unsigned int Flags,
                                       int Priority) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipStreamCreateWithPriorityInternal(Stream, Flags, Priority));
  CHIP_CATCH
}

// The 32-bit word at index Word of a mask that enables all NumCUs units.
static uint32_t fullCUMaskWord(int NumCUs, int Word) {
  int Bits = NumCUs - 32 * Word;
  return Bits >= 32 ? ~0u : (1u << Bits) - 1;
}

hipError_t hipExtStreamCreateWithCUMask(hipStream_t *stream,
                                        uint32_t cuMaskSize,
                                        const uint32_t *cuMask) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!stream)
    RETURN(hipErrorInvalidHandle);
  if (!cuMaskSize || !cuMask)
    RETURN(hipErrorInvalidValue);

  int NumCUs = Backend->getActiveDevice()->getDeviceProps().multiProcessorCount;
  bool Any = false, All = true;
  for (int I = 0; 32 * I < NumCUs; I++) {
    uint32_t Full = fullCUMaskWord(NumCUs, I);
    uint32_t Bits = static_cast<uint32_t>(I) < cuMaskSize ? cuMask[I] & Full : 0;
    Any |= Bits != 0;
    All &= Bits == Full;
  }
  // CUs can't be restricted: accept only all CUs, or none (the default mask).
  if (Any && !All)
    RETURN(hipErrorNotSupported);
  RETURN(hipStreamCreateWithPriorityInternal(stream, 0, 1));
  CHIP_CATCH
}

hipError_t hipExtStreamGetCUMask(hipStream_t stream, uint32_t cuMaskSize,
                                 uint32_t *cuMask) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  int NumCUs = Backend->getActiveDevice()->getDeviceProps().multiProcessorCount;
  if (!cuMask || cuMaskSize < static_cast<uint32_t>((NumCUs + 31) / 32))
    RETURN(hipErrorInvalidValue);
  Backend->findQueue(static_cast<chipstar::Queue *>(stream)); // validates stream

  // No stream can be restricted, so every stream uses all CUs.
  for (int I = 0; 32 * I < NumCUs; I++)
    cuMask[I] = fullCUMaskWord(NumCUs, I);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipDeviceGetStreamPriorityRange(int *LeastPriority,
                                           int *GreatestPriority) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(LeastPriority, GreatestPriority);

  if (LeastPriority)
    *LeastPriority = Backend->getQueuePriorityRange();
  if (GreatestPriority)
    *GreatestPriority = 0;
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipStreamDestroy(hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  // Can't be locking this mutex because callback monitor needs to be able to
  // set events
  // LOCK(Backend->EventsMtx);
  CHIPInitialize();

  if (!Stream)
    RETURN(hipErrorInvalidResourceHandle);

  if (Stream == hipStreamPerThread)
    CHIPERR_LOG_AND_THROW("Attemped to destroy default per-thread queue",
                          hipErrorInvalidValue);

  if (Stream == hipStreamLegacy)
    CHIPERR_LOG_AND_THROW("Attemped to destroy default legacy queue",
                          hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  if (!ChipQueue)
    RETURN(hipErrorContextIsDestroyed);

  if (!ChipQueue->getContext())
    RETURN(hipErrorContextIsDestroyed);

  // Leave any capture so that neither the capture's origin stream nor the
  // events recorded here keep a pointer to the destroyed queue.
  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone)
    ChipQueue->endCapture();

  chipstar::Device *Dev = Backend->getActiveDevice();

  // finish all streams. Need to make sure that no Dev->synchronizeQueues();
  hipDeviceSynchronizeInternal();

  LOCK(Dev->QueueAddRemoveMtx);
  if (Dev->removeQueue(ChipQueue))
    RETURN(hipSuccess);
  else
    RETURN(hipErrorInvalidValue);

  CHIP_CATCH
}

static inline hipError_t hipStreamQueryInternal(hipStream_t Stream) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone) {
    ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
    return hipErrorStreamCaptureInvalidated;
  }

  if (ChipQueue->query()) {
    return hipSuccess;
  } else
    return hipErrorNotReady;
}

hipError_t hipStreamQuery(hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipStreamQueryInternal(Stream));
  CHIP_CATCH
}

static inline hipError_t hipStreamSynchronizeInternal(hipStream_t Stream) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone) {
    ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
    return hipErrorStreamCaptureInvalidated;
  }

  // If this is a blocking stream (not the default stream), also sync with
  // the default stream per HIP/CUDA implicit synchronization semantics.
  // Blocking streams implicitly synchronize with the NULL/default stream.
  if (ChipQueue->getQueueFlags().isBlocking() &&
      !ChipQueue->isDefaultLegacyQueue() &&
      !ChipQueue->isDefaultPerThreadQueue()) {
    auto Dev = Backend->getActiveDevice();
    Dev->getLegacyDefaultQueue()->finish();
    if (Dev->isPerThreadStreamUsed()) {
      Dev->getPerThreadDefaultQueue()->finish();
    }
  }

  // The null stream waits for all other blocking streams on the device.
  if (ChipQueue->isDefaultLegacyQueue()) {
    auto Dev = Backend->getActiveDevice();
    LOCK(Dev->QueueAddRemoveMtx);
    for (auto Q : Dev->getQueuesNoLock())
      if (Q->getQueueFlags().isBlocking() && !Q->isEmptyQueue())
        Q->finish();
    auto *PT = chipstar::Device::getLivePerThreadQueue();
    if (PT && PT->getDevice() == Dev && !PT->isEmptyQueue())
      PT->finish();
  }

  ChipQueue->finish();
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipStreamSynchronizeInternal(Stream));
  CHIP_CATCH
}

hipError_t hipStreamWaitEventInternal(hipStream_t Stream, hipEvent_t Event,
                                      unsigned int Flags) {
  auto ChipEvent = static_cast<chipstar::Event *>(Event);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  ERROR_IF((!ChipQueue), hipErrorInvalidResourceHandle);
  ERROR_IF((!Event), hipErrorInvalidResourceHandle);

  // An event recorded by a stream of an active capture carries the capture's
  // dependencies at that point. Waiting on it is not a graph node: it joins
  // this stream into that capture (cross-stream capture) and makes the next
  // node recorded here depend on those nodes. hipEventWaitExternal keeps the
  // wait as an event wait node instead.
  if (Flags != hipEventWaitExternal && ChipEvent->getCaptureQueue()) {
    auto *EventQueue = ChipEvent->getCaptureQueue();
    if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusActive &&
        ChipQueue->getCaptureGraph() != EventQueue->getCaptureGraph()) {
      if (ChipQueue->isDefaultLegacyQueue())
        return hipErrorStreamCaptureImplicit;
      ChipQueue->joinCapture(EventQueue);
    } else if (ChipQueue->getCaptureGraph() != EventQueue->getCaptureGraph()) {
      ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
      return hipErrorStreamCaptureMerge;
    }
    ChipQueue->addCaptureDependencies(ChipEvent->getCaptureNodes());
    return hipSuccess;
  }

  if (ChipQueue->captureIntoGraph<CHIPGraphNodeWaitEvent>(ChipEvent)) {
    return hipSuccess;
  }

  if (ChipEvent->getEventStatus() == EVENT_STATUS_INIT)
    RETURN(hipSuccess);

  // An opened IPC event has no local work to depend on.
  if (ChipEvent->isIpcOpened()) {
    ChipEvent->wait();
    RETURN(hipSuccess);
  }

  // Instead of depending on the user event directly (which might get reset),
  // extract its dependencies and depend on those instead. This way:
  // 1. User event can be reset freely without creating circular dependencies
  // 2. Barrier fires when the original dependencies complete (correct timing)
  // 3. We avoid the circular dependency issue with event reuse
  std::vector<std::shared_ptr<chipstar::Event>> EventsToWaitOn;

  if (ChipEvent->isFinished())
    RETURN(hipSuccess);

  if (ChipEvent->getEventStatus() == EVENT_STATUS_INIT) {
    logError("hipStreamWaitEventInternal: trying to enqueue a wait on an event "
             "that hasn't been recorded yet",
             (void *)ChipEvent);
    std::abort();
  }

  {
    LOCK(ChipEvent->DependsOnListMtx);
    for (const auto &dep : ChipEvent->DependsOnList) {
      ChipEvent->isDeletedSanityCheck();
      EventsToWaitOn.push_back(dep);
    }
  }

  // A failed hipEventRecord can leave a recording event with no deps.
  if (EventsToWaitOn.empty())
    ChipEvent->wait();

  auto BarrierEvent = ChipQueue->enqueueBarrier(EventsToWaitOn);
  BarrierEvent->Msg = "hipStreamWaitEvent-enqueueBarrier";

  return hipSuccess;
}

hipError_t hipStreamWaitEvent(hipStream_t Stream, hipEvent_t Event,
                              unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  RETURN(hipStreamWaitEventInternal(Stream, Event, Flags));
  CHIP_CATCH
}

int hipGetStreamDeviceId(hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  chipstar::Device *Device =
      Backend->findQueue(static_cast<chipstar::Queue *>(Stream))->getDevice();
  return Device->getDeviceId();
  CHIP_CATCH
}

static inline hipError_t hipStreamGetFlagsInternal(hipStream_t Stream,
                                                   unsigned int *Flags) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone) {
    ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
    return hipErrorStreamCaptureInvalidated;
  }

  auto ChipQueueFlags = ChipQueue->getFlags();
  *Flags = ChipQueueFlags.getRaw();
  return hipSuccess;
}

hipError_t hipStreamGetFlags(hipStream_t Stream, unsigned int *Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Stream)
    RETURN(hipErrorInvalidValue);

  if (!Flags)
    RETURN(hipErrorInvalidValue);

  RETURN(hipStreamGetFlagsInternal(Stream, Flags));
  CHIP_CATCH
}

static inline hipError_t hipStreamGetPriorityInternal(hipStream_t Stream,
                                                      int *Priority) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  if (!Priority)
    CHIPERR_LOG_AND_THROW("Priority is nullptr", hipErrorInvalidValue);

  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone) {
    ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
    return hipErrorStreamCaptureInvalidated;
  }

  *Priority = ChipQueue->getPriority();
  return hipSuccess;
}

hipError_t hipStreamGetPriority(hipStream_t Stream, int *Priority) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipStreamGetPriorityInternal(Stream, Priority));
  CHIP_CATCH
}

hipError_t hipStreamAddCallback(hipStream_t Stream,
                                hipStreamCallback_t Callback, void *UserData,
                                unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (Flags)
    CHIPERR_LOG_AND_THROW(
        "hipStreamAddCallback: Flags are non-zero (reserved argument. Must be "
        "0)",
        hipErrorTbd);
  // TODO: Can't use NULLCHECK for this one
  if (!Callback)
    CHIPERR_LOG_AND_THROW("passed in nullptr", hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  LOCK(ChipQueue->QueueMtx);

  if (ChipQueue->getCaptureStatus() != hipStreamCaptureStatusNone) {
    ChipQueue->setCaptureStatus(hipStreamCaptureStatusInvalidated);
    RETURN(hipErrorStreamCaptureInvalidated);
  }

  ChipQueue->addCallback(Callback, UserData);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipMemGetAddressRange(hipDeviceptr_t *Base, size_t *Size,
                                 hipDeviceptr_t Ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  auto AllocTracker = Backend->getActiveDevice()->AllocTracker;
  auto AllocInfo = AllocTracker->getAllocInfo(Ptr);
  if (!AllocInfo)
    RETURN(hipErrorNotFound);

  // Base and Size are optional, as in cuMemGetAddressRange.
  if (Base)
    *Base = AllocInfo->DevPtr;
  if (Size)
    *Size = AllocInfo->Size;

  RETURN(hipSuccess);
  CHIP_CATCH
}

static inline hipError_t hipEventCreateWithFlagsInternal(hipEvent_t *Event,
                                                         unsigned Flags) {
  chipstar::EventFlags EventFlags{Flags};

  *Event = Backend->createEvent(Backend->getActiveContext(), EventFlags);

  return hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t *Event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Event);
  RETURN(hipEventCreateWithFlagsInternal(Event, 0));
  CHIP_CATCH
}

hipError_t hipEventCreateWithFlags(hipEvent_t *Event, unsigned Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Event);
  RETURN(hipEventCreateWithFlagsInternal(Event, Flags));
  CHIP_CATCH
}

hipError_t hipEventRecordInternal(hipEvent_t Event, hipStream_t Stream) {
  auto ChipEvent = static_cast<chipstar::Event *>(Event);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  LOCK(ChipQueue->QueueMtx);

  // Recording during capture adds no node: the event stands for the nodes
  // the stream's next node would depend on, so that another stream waiting
  // on it can continue from them (see hipStreamWaitEventInternal).
  if (ChipQueue->getCaptureStatus() == hipStreamCaptureStatusActive) {
    ChipQueue->captureEvent(ChipEvent);
    return hipSuccess;
  }

  // A record outside a capture ends the event's association with it.
  if (auto *CaptureQueue = ChipEvent->getCaptureQueue())
    CaptureQueue->releaseCaptureEvent(ChipEvent);

  ChipQueue->recordEvent(ChipEvent);
  return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t Event, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Event)
    RETURN(hipErrorInvalidResourceHandle);
  RETURN(hipEventRecordInternal(Event, Stream));
  CHIP_CATCH
}

hipError_t hipEventDestroy(hipEvent_t Event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Event);
  auto *ChipEvent = static_cast<chipstar::Event *>(Event);
  if (auto *CaptureQueue = ChipEvent->getCaptureQueue())
    CaptureQueue->releaseCaptureEvent(ChipEvent);
  // Delete through chipstar::Event*: hipEvent_t is ihipEvent_t*, a
  // non-polymorphic empty base, so `delete Event` would skip the virtual
  // destructor and leak the backend cl_event/ze_event handle.
  delete ChipEvent;

  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipEventSynchronize(hipEvent_t Event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Event);
  chipstar::Event *ChipEvent = static_cast<chipstar::Event *>(Event);

  if (ChipEvent->isRecordingOrRecorded())
    ChipEvent->wait();

  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipEventElapsedTime(float *Ms, hipEvent_t Start, hipEvent_t Stop) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Ms)
    CHIPERR_LOG_AND_THROW("Ms pointer is null", hipErrorInvalidValue);
  if (!Start || !Stop)
    RETURN(hipErrorInvalidHandle);
  chipstar::Event *ChipEventStart = static_cast<chipstar::Event *>(Start);
  chipstar::Event *ChipEventStop = static_cast<chipstar::Event *>(Stop);

  if (ChipEventStart->getFlags().isDisableTiming() ||
      ChipEventStop->getFlags().isDisableTiming())
    CHIPERR_LOG_AND_THROW("One of the events has timings disabled. "
                          "Unable to return elasped time",
                          hipErrorInvalidHandle);

  if (!ChipEventStart->isRecordingOrRecorded() ||
      !ChipEventStop->isRecordingOrRecorded()) {
    CHIPERR_LOG_AND_THROW("One of the events was not recorded",
                          hipErrorInvalidHandle);
  }

  *Ms = ChipEventStart->getElapsedTime(ChipEventStop);
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipEventQuery(hipEvent_t Event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Event);
  chipstar::Event *ChipEvent = static_cast<chipstar::Event *>(Event);

  ChipEvent->updateFinishStatus();
  if (ChipEvent->isFinished())
    RETURN(hipSuccess);

  RETURN(hipErrorNotReady);

  CHIP_CATCH
}

static inline hipError_t hipMallocInternal(void **Ptr, size_t Size) {
  if (Size == 0) {
    *Ptr = nullptr;
    return hipSuccess;
  }
  // Lock the default queue in case map/unmap operations needed
  LOCK(::Backend->getActiveDevice()->getDefaultQueue()->QueueMtx)
  // On macOS (clvk), use unified memory for proper SVM semantics
  // On other platforms, use device memory (works with POCL, Intel OpenCL, Level Zero)
#ifdef __APPLE__
  hipMemoryType MemType = hipMemoryType::hipMemoryTypeUnified;
#else
  hipMemoryType MemType = hipMemoryType::hipMemoryTypeDevice;
#endif
  void *RetVal = Backend->getActiveContext()->allocate(Size, MemType);
  ERROR_IF((!RetVal), hipErrorMemoryAllocation);

  *Ptr = RetVal;
  logDebug("hipMallocInternal(ptr={}, size={})", (void *)RetVal, Size);

  return hipSuccess;
}

hipError_t hipMalloc(void **Ptr, size_t Size) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Ptr)
    RETURN(hipErrorInvalidValue);

  RETURN(hipMallocInternal(Ptr, Size));
  CHIP_CATCH
}

hipError_t hipMallocManaged(void **DevPtr, size_t Size, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!DevPtr)
    RETURN(hipErrorInvalidValue);

  // TODO: Create a class for parsing this, default to attach global
  // attach host should be device allocate with associated host poitner?
  auto FlagsParsed = chipstar::ManagedMemFlags{Flags};
  switch (FlagsParsed) {
  case chipstar::ManagedMemFlags::AttachGlobal:
    break;
  case chipstar::ManagedMemFlags::AttachHost:
    break;
  default:
    CHIPERR_LOG_AND_THROW("Invalid value passed for hipMallocManaged flags",
                          hipErrorInvalidValue);
  }

  if (Size < 0)
    CHIPERR_LOG_AND_THROW("Negative Allocation size",
                          hipErrorInvalidResourceHandle);

  if (Size == 0) {
    *DevPtr = nullptr;
    RETURN(hipSuccess);
  }

  void *RetVal = Backend->getActiveDevice()->getContext()->allocate(
      Size, hipMemoryType::hipMemoryTypeUnified);
  ERROR_IF((!RetVal), hipErrorMemoryAllocation);

  *DevPtr = RetVal;
  RETURN(hipSuccess);

  CHIP_CATCH
};

static inline hipError_t hipHostMallocInternal(void **Ptr, size_t Size,
                                               unsigned int Flags) {
  if (!Ptr)
    CHIPERR_LOG_AND_THROW("Ptr is null", hipErrorInvalidValue);
  if (Size == 0) {
    *Ptr = nullptr;
    return hipSuccess;
  }

  auto *ActiveDev = Backend->getActiveDevice();
  if (ActiveDev->hasUnifiedVirtualAddressing()) {
    // UVA implies hipHostMallocMapped and hipHostMallocPortable.
    // [https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__UNIFIED.html]
    Flags |= hipHostMallocMapped | hipHostMallocPortable;
  }

  auto FlagsParsed = chipstar::HostAllocFlags(Flags);

  void *RetVal = ActiveDev->getContext()->allocate(
      Size, 0x1000, hipMemoryType::hipMemoryTypeHost, FlagsParsed);
  ERROR_IF((!RetVal), hipErrorMemoryAllocation);

  int PageLockSuccess = mlock(RetVal, Size);
  if (PageLockSuccess != 0) {
    if (errno == EPERM) {
      logWarn("Page Lock failure: insufficient privileges (CAP_IPC_LOCK "
              "required) - continuing without locked memory");
    } else if (errno == ENOMEM) {
      logWarn("Page Lock failure: memory limit exceeded (ulimit -l {}) - "
              "continuing without locked memory",
              Size);
    } else {
      logWarn("Page Lock failure, errno: {} - continuing without locked memory",
              errno);
    }
    // Note: Memory allocation still works, just won't be page-locked
    // This can happen in constrained environments like CI runners or containers
  }

  *Ptr = RetVal;
  return hipSuccess;
}

hipError_t hipHostMalloc(void **Ptr, size_t Size, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipHostMallocInternal(Ptr, Size, Flags));
  CHIP_CATCH
}

hipError_t hipMallocHost(void **Ptr, size_t Size) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipHostMallocInternal(Ptr, Size, hipHostMallocDefault));
  CHIP_CATCH
}

hipError_t hipHostAlloc(void **Ptr, size_t Size, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipHostMallocInternal(Ptr, Size, Flags));
  CHIP_CATCH
}

static inline hipError_t hipFreeInternal(void *Ptr) {
  logDebug("hipFreeInternal(ptr={})", (void *)Ptr);

  auto Status = hipDeviceSynchronizeInternal();
  ERROR_IF((Status != hipSuccess), hipErrorTbd);

  if (!Ptr)
    return hipSuccess;
  return Backend->getActiveContext()->free(Ptr);
}

hipError_t hipFree(void *Ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipFreeInternal(Ptr));
  CHIP_CATCH
}

static inline hipError_t hipHostFreeInternal(void *Ptr) {
  int Status = munlock(Ptr, 0);
  assert(Status == 0 && "Failed to unlock page-locked memory");

  auto *AllocTracker = Backend->getActiveDevice()->AllocTracker;
  auto *AllocInfo = AllocTracker->getAllocInfo(Ptr);
  if (AllocInfo && AllocInfo->IsHostRegistered)
    return hipErrorInvalidValue; // Must use hipHostUnregister() instead.

  return hipFreeInternal(Ptr);
}

hipError_t hipHostFree(void *Ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipHostFreeInternal(Ptr));
  CHIP_CATCH
}

hipError_t hipFreeHost(void *Ptr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipHostFreeInternal(Ptr));
  CHIP_CATCH
}

hipError_t hipMemPrefetchAsync(const void *Ptr, size_t Count, int DstDevId,
                               hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Ptr);

  if (Count == 0) {
    CHIPERR_LOG_AND_THROW("Count cannot be zero", hipErrorInvalidValue);
  }

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  // TODO Graphs - async operation should be supported by graphs but no prefetch
  // node is defined
  // Allow hipCpuDeviceId (-1) as a valid device for prefetching
  if (DstDevId != hipCpuDeviceId) {
    ERROR_CHECK_DEVNUM(DstDevId);
  }
  
  chipstar::Device *Dev = nullptr;
  if (DstDevId != hipCpuDeviceId) {
    Dev = Backend->getDevices()[DstDevId];
    // Check if given Stream belongs to the requested device
    ERROR_IF(ChipQueue->getDevice() != Dev, hipErrorInvalidDevice);
  } else {
    // For CPU device, use the device from the stream
    Dev = ChipQueue->getDevice();
  }

  // Find the allocation info - check all devices
  chipstar::AllocationInfo *AllocInfo = nullptr;
  for (auto *SearchDev : Backend->getDevices()) {
    AllocInfo = SearchDev->AllocTracker->getAllocInfo(Ptr);
    if (AllocInfo)
      break;
  }
  
  // If pointer is not in any known allocation, return error
  if (!AllocInfo) {
    CHIPERR_LOG_AND_THROW("Pointer not found in any allocation",
                          hipErrorInvalidValue);
  }
  
  // For non-managed memory, this is a no-op (similar to CUDA behavior)
  if (AllocInfo->MemoryType != hipMemoryTypeManaged && 
      AllocInfo->MemoryType != hipMemoryTypeUnified) {
    RETURN(hipSuccess);
  }
  
  // Validate that Count doesn't exceed the allocation size
  const char *PrefetchPtr = static_cast<const char *>(Ptr);
  const char *AllocPtr = static_cast<const char *>(AllocInfo->DevPtr);
  ptrdiff_t SignedOffset = PrefetchPtr - AllocPtr;
  if (SignedOffset < 0) {
    CHIPERR_LOG_AND_THROW("Pointer lies before allocation start",
                          hipErrorInvalidValue);
  }
  size_t Offset = static_cast<size_t>(SignedOffset);
  if (Offset + Count > AllocInfo->Size) {
    CHIPERR_LOG_AND_THROW("Count exceeds allocation size",
                          hipErrorInvalidValue);
  }

  ChipQueue->memPrefetch(Ptr, Count, DstDevId);

  // Update last prefetch location
  AllocInfo->LastPrefetchLocation = DstDevId;

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipMemAdvise(const void *Ptr, size_t Count, hipMemoryAdvise Advice,
                        int DstDevId) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Ptr);

  // Count of 0 is an error
  if (Count == 0) {
    RETURN(hipErrorInvalidValue);
  }

  // Validate device ID - must be a valid device or hipCpuDeviceId (-1)
  int NumDevices = Backend->getNumDevices();
  if (DstDevId != hipCpuDeviceId && (DstDevId < 0 || DstDevId >= NumDevices)) {
    RETURN(hipErrorInvalidDevice);
  }

  // Find the allocation info - check all devices
  chipstar::AllocationInfo *AllocInfo = nullptr;
  for (auto *SearchDev : Backend->getDevices()) {
    AllocInfo = SearchDev->AllocTracker->getAllocInfo(Ptr);
    if (AllocInfo)
      break;
  }

  // If pointer is not in any known allocation, return error
  if (!AllocInfo) {
    RETURN(hipErrorInvalidValue);
  }

  // Validate that count doesn't exceed allocation size
  uintptr_t PtrAddr = reinterpret_cast<uintptr_t>(Ptr);
  uintptr_t AllocStart = reinterpret_cast<uintptr_t>(AllocInfo->DevPtr);
  size_t Offset = PtrAddr - AllocStart;
  if (Offset + Count > AllocInfo->Size) {
    RETURN(hipErrorInvalidValue);
  }

  // Only managed/unified memory supports memory advice
  if (AllocInfo->MemoryType != hipMemoryTypeManaged &&
      AllocInfo->MemoryType != hipMemoryTypeUnified) {
    RETURN(hipErrorInvalidValue);
  }

  // Apply the advice hint - these are hints and don't need backend support
  switch (Advice) {
  case hipMemAdviseSetReadMostly:
    AllocInfo->ReadMostly = true;
    break;
  case hipMemAdviseUnsetReadMostly:
    AllocInfo->ReadMostly = false;
    break;
  case hipMemAdviseSetPreferredLocation:
    AllocInfo->PreferredLocation = DstDevId;
    break;
  case hipMemAdviseUnsetPreferredLocation:
    AllocInfo->PreferredLocation = hipInvalidDeviceId;
    break;
  case hipMemAdviseSetAccessedBy:
    // Add device to list if not already there
    if (std::find(AllocInfo->AccessedBy.begin(), AllocInfo->AccessedBy.end(),
                  DstDevId) == AllocInfo->AccessedBy.end()) {
      AllocInfo->AccessedBy.push_back(DstDevId);
    }
    break;
  case hipMemAdviseUnsetAccessedBy:
    // Remove device from list
    AllocInfo->AccessedBy.erase(
        std::remove(AllocInfo->AccessedBy.begin(), AllocInfo->AccessedBy.end(),
                    DstDevId),
        AllocInfo->AccessedBy.end());
    break;
  case hipMemAdviseSetCoarseGrain:
    // Recorded for hipMemRangeAttributeCoherencyMode only; the backends keep
    // the range coherent either way.
    AllocInfo->CoarseGrain = true;
    break;
  case hipMemAdviseUnsetCoarseGrain:
    AllocInfo->CoarseGrain = false;
    break;
  default:
    RETURN(hipErrorInvalidValue);
  }

  RETURN(hipSuccess);
  CHIP_CATCH
}

static hipError_t hostGetDevicePointer(void **DevPtr, void *HostPtr) {
  auto *Device = Backend->getActiveDevice();
  auto *AllocInfo = Device->AllocTracker->getAllocInfo(HostPtr);
  if (!AllocInfo)
    CHIPERR_LOG_AND_THROW("Host pointer is not allocated by hipHostMalloc or "
                          "registered with hipHostRegister!",
                          hipErrorInvalidValue);

  // HostPtr may point anywhere inside the allocation and the device pointer
  // must carry the same offset from the device base. The offset is measured
  // from whichever range of the record contains HostPtr: the host range when
  // there is one (mapped host USM and unified allocations record
  // HostPtr = DevPtr), else the device range.
  auto InRange = [&](void *Start) {
    return Start && HostPtr >= Start &&
           HostPtr < static_cast<char *>(Start) + AllocInfo->Size;
  };
  char *Base = static_cast<char *>(
      InRange(AllocInfo->HostPtr) ? AllocInfo->HostPtr : AllocInfo->DevPtr);
  size_t Offset = static_cast<char *>(HostPtr) - Base;

  if (AllocInfo->DevPtr == nullptr) {
    // First call: allocate backing device memory now and replace the deferred
    // placeholder.
    size_t Size = AllocInfo->Size;
    unsigned BufferId = AllocInfo->BufferId;

    void *DevPtr_internal;
    CHIP_TRY
    if (hipMallocInternal(&DevPtr_internal, Size) != hipSuccess)
      return hipErrorInvalidValue;
    CHIP_CATCH_RETURN_CODE(hipErrorInvalidValue)

    Device->AllocTracker->eraseRecord(AllocInfo);
    // Register the base of the host range, not the queried pointer, so that
    // later queries at any offset resolve to this record.
    Device->AllocTracker->registerHostPointer(Base, DevPtr_internal);
    Device->AllocTracker->getAllocInfo(Base)->BufferId = BufferId;
    *DevPtr = static_cast<char *>(DevPtr_internal) + Offset;
  }
  else {
    *DevPtr = static_cast<char *>(AllocInfo->DevPtr) + Offset;
  }
  return hipSuccess;
}

hipError_t hipHostGetDevicePointer(void **DevPtr, void *HostPtr,
                                   unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!DevPtr || Flags)
    RETURN(hipErrorInvalidValue);

  if (!HostPtr)
    RETURN(hipErrorInvalidValue);

  RETURN(hostGetDevicePointer(DevPtr, HostPtr));
  CHIP_CATCH
}

hipError_t hipHostGetFlags(unsigned int *FlagsPtr, void *HostPtr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!FlagsPtr)
    RETURN(hipErrorInvalidValue);

  if (!HostPtr)
    RETURN(hipErrorInvalidValue);

  auto AllocTracker = Backend->getActiveDevice()->AllocTracker;
  auto AllocInfo = AllocTracker->getAllocInfo(HostPtr);

  if (!AllocInfo)
    RETURN(hipErrorInvalidValue);

  if (!AllocInfo->IsHostRegistered)
    RETURN(hipErrorInvalidValue);

  *FlagsPtr = AllocInfo->Flags.getRaw();

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipHostRegister(void *HostPtr, size_t SizeBytes,
                           unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!HostPtr || !SizeBytes)
    RETURN(hipErrorInvalidValue);

  // Validate that the size doesn't exceed available device memory.
  // We use >= because allocating exactly all free memory should also fail
  // (need some headroom for internal allocations).
  auto *Dev = Backend->getActiveDevice();
  size_t TotalMem = Dev->getGlobalMemSize();
  size_t UsedMem = Dev->getUsedGlobalMem();
  size_t FreeMem = (TotalMem > UsedMem) ? (TotalMem - UsedMem) : 0;
  if (SizeBytes >= FreeMem)
    RETURN(hipErrorInvalidValue);

  // TODO fixOpenCLTests - make this a class
  // First 4 bits are valid flag bits. This includes flags from CUDA which are
  // not supported or documented in HIP.
  constexpr unsigned FlagMask = (1u << 4u) - 1u;
  if (Flags & ~FlagMask)
    CHIPERR_LOG_AND_THROW("Invalid hipHostRegister flags passed",
                          hipErrorInvalidValue);
  if (Flags & hipHostRegisterIoMemory)
    CHIPERR_LOG_AND_THROW("Unsupported hipHostRegisterIoMemory flag",
                          hipErrorInvalidValue);

  // TODO fixOpenCLTests - use recordAllocation()
  // Record the registration without allocating device memory. Device memory
  // is allocated lazily the first time hipHostGetDevicePointer is called.
  Dev->AllocTracker->registerHostPointerDeferred(
      HostPtr, Dev->getDeviceId(), SizeBytes, chipstar::HostAllocFlags());

  Backend->getActiveContext()->importHostMemory(HostPtr, SizeBytes);

  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipHostUnregister(void *HostPtr) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!HostPtr)
    CHIPERR_LOG_AND_THROW("Host pointer is nullptr!", hipErrorInvalidValue);

  auto *Device = Backend->getActiveDevice();
  auto *AllocInfo = Device->AllocTracker->getAllocInfo(HostPtr);
  if (!AllocInfo)
    CHIPERR_LOG_AND_THROW("Host pointer is not registered!",
                          hipErrorHostMemoryNotRegistered);

  Backend->getActiveContext()->releaseHostMemory(HostPtr);

  if (AllocInfo->DevPtr == nullptr) {
    // hipHostGetDevicePointer was never called; no device memory to free.
    Device->AllocTracker->eraseRecord(AllocInfo);
    RETURN(hipSuccess);
  }

  auto Err = hipFreeInternal(AllocInfo->DevPtr);
  RETURN(Err);

  CHIP_CATCH
}

static inline hipError_t hipMallocPitch3DInternal(void **Ptr, size_t *Pitch,
                                                  size_t Width, size_t Height,
                                                  size_t Depth) {
  if (!Ptr || !Pitch)
    return hipErrorInvalidValue;

  if (Width == 0 || Height == 0) {
    *Ptr = nullptr;
    return hipSuccess;
  }

  ERROR_IF(Width > SIZE_MAX - (SVM_ALIGNMENT - 1), hipErrorInvalidValue);
  size_t CandidatePitch = roundUp(Width, SVM_ALIGNMENT);
  size_t SizeBytes;
  ERROR_IF(__builtin_mul_overflow(CandidatePitch, Height, &SizeBytes) ||
               __builtin_mul_overflow(SizeBytes, std::max<size_t>(1, Depth),
                                      &SizeBytes),
           hipErrorOutOfMemory);

  void *RetVal = Backend->getActiveContext()->allocate(
      SizeBytes, hipMemoryType::hipMemoryTypeDevice);
  ERROR_IF((!RetVal), hipErrorOutOfMemory);

  *Ptr = RetVal;
  *Pitch = CandidatePitch;
  return hipSuccess;
}

hipError_t hipMallocPitch(void **Ptr, size_t *Pitch, size_t Width,
                          size_t Height) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  RETURN(hipMallocPitch3DInternal(Ptr, Pitch, Width, Height, 0));

  CHIP_CATCH
}

hipError_t hipMalloc3DArray(hipArray **Array,
                            const struct hipChannelFormatDesc *Desc,
                            struct hipExtent Extent, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Array)
    RETURN(hipErrorInvalidValue);

  if (!Desc)
    RETURN(hipErrorInvalidValue);

  // 1, 2 or 4 channels of one size: 8, 16 or 32 bits.
  const int Bits = Desc->x;
  bool OneChannel = !Desc->y && !Desc->z && !Desc->w;
  bool TwoChannels = Desc->y == Bits && !Desc->z && !Desc->w;
  bool FourChannels = Desc->y == Bits && Desc->z == Bits && Desc->w == Bits;
  if ((Bits != 8 && Bits != 16 && Bits != 32) ||
      !(OneChannel || TwoChannels || FourChannels))
    CHIPERR_LOG_AND_THROW("Invalid channel layout", hipErrorInvalidValue);

  if (Flags & ~(hipArrayLayered | hipArraySurfaceLoadStore | hipArrayCubemap |
                hipArrayTextureGather))
    CHIPERR_LOG_AND_THROW("Invalid array flags", hipErrorInvalidValue);

  auto Width = Extent.width;
  auto Height = Extent.height;
  auto Depth = Extent.depth;

  ERROR_IF((Width == 0), hipErrorInvalidValue);

  // Zero height arrays are only allowed for 1D arrays and layered arrays
  if (Height == 0 && !(Depth == 0 || (Flags & hipArrayLayered)))
    CHIPERR_LOG_AND_THROW(
        "Zero height arrays are only allowed for 1D arrays and layered arrays",
        hipErrorInvalidValue);

  // Check for invalid Height and Depth based on Flags - commented as other
  // tests fail due to this check
  /*if (Flags != hipArrayLayered && Flags != hipArrayCubemap && Height == 0)
    ERROR_IF((Height == 0), hipErrorInvalidValue);

  if (Depth > 0 && (Flags == hipArrayTextureGather))
    RETURN(hipErrorInvalidValue); */

  // The backends do not report layered or cubemap limits.
  const auto Prop = Backend->getActiveDevice()->getDeviceProps();
  if (Prop.maxTexture1D && !(Flags & (hipArrayLayered | hipArrayCubemap))) {
    const int *Max = Depth ? Prop.maxTexture3D : Prop.maxTexture2D;
    size_t MaxWidth = Depth || Height ? Max[0] : Prop.maxTexture1D;
    if (Width > MaxWidth || Height > static_cast<size_t>(Max[1]) ||
        (Depth && Depth > static_cast<size_t>(Max[2])))
      CHIPERR_LOG_AND_THROW("Array extent too large", hipErrorInvalidValue);
  }

  size_t AllocSize = getChannelByteSize(*Desc);
  if (__builtin_mul_overflow(AllocSize, Width, &AllocSize) ||
      __builtin_mul_overflow(AllocSize, std::max<size_t>(Height, 1),
                             &AllocSize) ||
      __builtin_mul_overflow(AllocSize, std::max<size_t>(Depth, 1), &AllocSize))
    CHIPERR_LOG_AND_THROW("Array size overflows", hipErrorInvalidValue);

  *Array = new hipArray;
  ERROR_IF((*Array == nullptr), hipErrorOutOfMemory);

  auto TexType = hipTextureType1D;
  if (Depth) {
    TexType = hipTextureType3D;
  } else if (Height) {
    TexType = hipTextureType2D;
  }
  hipArray_Format hipArrayFormatArray;
  switch (Desc->f) {
  case hipChannelFormatKindSigned:
    hipArrayFormatArray = HIP_AD_FORMAT_SIGNED_INT32;
    break;

  case hipChannelFormatKindUnsigned:
    hipArrayFormatArray = HIP_AD_FORMAT_UNSIGNED_INT32;
    break;

  case hipChannelFormatKindFloat:
    ERROR_IF((Desc->x == 8), hipErrorInvalidValue);
    hipArrayFormatArray = HIP_AD_FORMAT_FLOAT;
    break;

  case hipChannelFormatKindNone:
    CHIPERR_LOG_AND_THROW("hipChannelFormatKindNone?", hipErrorInvalidValue);
    break;

  default:
    CHIPERR_LOG_AND_THROW("Invalid channel format", hipErrorInvalidValue);
  }

  (*Array)->data = nullptr;
  (*Array)->desc = *Desc;
  (*Array)->type = hipArrayDefault;
  (*Array)->width = Width;
  (*Array)->height = Height;
  (*Array)->depth = Depth;
  (*Array)->Format = hipArrayFormatArray;
  (*Array)->NumChannels = 1;
  (*Array)->isDrv = false;
  (*Array)->textureType = TexType;
  void **Ptr = &Array[0]->data;

  void *RetVal = Backend->getActiveContext()->allocate(
      AllocSize, hipMemoryType::hipMemoryTypeDevice);
  ERROR_IF((!RetVal), hipErrorMemoryAllocation);

  *Ptr = RetVal;
  LiveArrays.insert(*Array);
  RETURN(hipSuccess);
  CHIP_CATCH
};

hipError_t hipMallocArray(hipArray **Array, const hipChannelFormatDesc *Desc,
                          size_t Width, size_t Height, unsigned int Flags) {

  // TODO: Sink the logic here into hipMalloc3DArray and call it when
  // it is implemented.
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Array)
    RETURN(hipErrorInvalidValue);

  if (!Desc)
    RETURN(hipErrorInvalidValue);

  size_t maxSize = std::numeric_limits<size_t>::max();
  if (Width >= maxSize || Height >= maxSize) {
    RETURN(hipErrorInvalidValue);
  }

  // Valid channel format check
  if (Desc->f != hipChannelFormatKindFloat &&
      Desc->f != hipChannelFormatKindUnsigned &&
      Desc->f != hipChannelFormatKindSigned) {
    CHIPERR_LOG_AND_THROW("Invalid channel format", hipErrorInvalidValue);
  }

  // Valid bit channels check
  /*if ((Desc->x != 8 && Desc->x != 16 && Desc->x != 32) ||
      (Desc->y != 8 && Desc->y != 16 && Desc->y != 32) ||
      (Desc->z != 8 && Desc->z != 16 && Desc->z != 32) ||
      (Desc->w != 8 && Desc->w != 16 && Desc->w != 32)) {
    CHIPERR_LOG_AND_THROW("Invalid bit channels", hipErrorInvalidValue);
  }*/

  // Different sizes channels check
  /*if(Desc->x != Desc->y || Desc->x != Desc->z || Desc->x != Desc->w){
    CHIPERR_LOG_AND_THROW("Channels of different sizes not supported",
  hipErrorInvalidValue);
  }*/

  // Inappropriate flags check for 1D arrays
  if (Height == 0) {
    if (Flags & (hipArrayLayered | hipArrayCubemap | hipArrayTextureGather)) {
      CHIPERR_LOG_AND_THROW("Inappropriate flags given for 1D arrays",
                            hipErrorInvalidValue);
    }
  }

  // Inappropriate flags check for 2D arrays
  if (Height > 0) {
    if (Flags & (hipArrayCubemap | (hipArrayLayered | hipArrayCubemap))) {
      CHIPERR_LOG_AND_THROW("Inappropriate flags given for 2D arrays",
                            hipErrorInvalidValue);
    }
  }

  // Check if Width or Height exceeds the device's maximum texture size

  ERROR_IF((Width == 0), hipErrorInvalidValue);

  // 8-bit float channels check (unsupported)
  if ((Desc->x == 8 || Desc->y == 8 || Desc->z == 8 || Desc->w == 8) &&
      Desc->f == hipChannelFormatKindFloat) {
    CHIPERR_LOG_AND_THROW("8-bit float channels not supported",
                          hipErrorInvalidValue);
  }

  // creating elements with 3 channels is not supported.
  if (Desc->x != 0 && Desc->y != 0 && Desc->z != 0 && Desc->w == 0) {
    CHIPERR_LOG_AND_THROW("Creating elements with 3 channels is not supported",
                          hipErrorInvalidValue);
  }

  *Array = new hipArray;
  ERROR_IF((*Array == nullptr), hipErrorOutOfMemory);

  auto TexType = Height ? hipTextureType2D : hipTextureType1D;
  Array[0]->type = Flags;
  Array[0]->width = Width;
  Array[0]->height = Height;
  Array[0]->depth = 0;
  Array[0]->desc = *Desc;
  Array[0]->isDrv = false;
  Array[0]->textureType = TexType;
  void **Ptr = &Array[0]->data;

  size_t AllocSize =
      Width * std::max<size_t>(Height, 1) * getChannelByteSize(*Desc);

  void *RetVal = Backend->getActiveContext()->allocate(
      AllocSize, hipMemoryType::hipMemoryTypeDevice);
  ERROR_IF((!RetVal), hipErrorMemoryAllocation);

  *Ptr = RetVal;
  LiveArrays.insert(*Array);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipArrayCreate(hipArray **Array,
                          const HIP_ARRAY_DESCRIPTOR *AllocateArray) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Array, AllocateArray);

  ERROR_IF((AllocateArray->Width == 0), hipErrorInvalidValue);

  *Array = new hipArray;
  ERROR_IF((*Array == nullptr), hipErrorOutOfMemory);

  Array[0]->width = AllocateArray->Width;
  Array[0]->height = AllocateArray->Height;
  Array[0]->depth = 0;
  Array[0]->isDrv = true;
  Array[0]->textureType = hipTextureType2D;
  void **Ptr = &Array[0]->data;

  size_t Size = AllocateArray->Width;
  if (AllocateArray->Height > 0) {
    Size = Size * AllocateArray->Height;
  }
  Size *= std::max(AllocateArray->NumChannels, 1u);
  size_t AllocSize = 0;
  switch (AllocateArray->Format) {
  case HIP_AD_FORMAT_UNSIGNED_INT8:
    AllocSize = Size * sizeof(uint8_t);
    break;
  case HIP_AD_FORMAT_UNSIGNED_INT16:
    AllocSize = Size * sizeof(uint16_t);
    break;
  case HIP_AD_FORMAT_UNSIGNED_INT32:
    AllocSize = Size * sizeof(uint32_t);
    break;
  case HIP_AD_FORMAT_SIGNED_INT8:
    AllocSize = Size * sizeof(int8_t);
    break;
  case HIP_AD_FORMAT_SIGNED_INT16:
    AllocSize = Size * sizeof(int16_t);
    break;
  case HIP_AD_FORMAT_SIGNED_INT32:
    AllocSize = Size * sizeof(int32_t);
    break;
  case HIP_AD_FORMAT_HALF:
    AllocSize = Size * sizeof(int16_t);
    break;
  case HIP_AD_FORMAT_FLOAT:
    AllocSize = Size * sizeof(float);
    break;
  default:
    AllocSize = Size;
    break;
  }

  void *RetVal = Backend->getActiveContext()->allocate(
      AllocSize, hipMemoryType::hipMemoryTypeDevice);
  ERROR_IF((!RetVal), hipErrorMemoryAllocation);

  *Ptr = RetVal;
  LiveArrays.insert(*Array);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipFreeArray(hipArray *Array) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Array)
    RETURN(hipErrorInvalidValue);

  if (!Array->data)
    RETURN(hipErrorContextIsDestroyed);

  hipError_t Err = hipFreeInternal(Array->data);
  if (Err != hipSuccess)
    // HIP test suite expects this but HIP API doc doesn't even list it as
    // one of the possible error codes.
    RETURN(hipErrorContextIsDestroyed);
  LiveArrays.erase(Array);
  delete Array;
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipMalloc3D(hipPitchedPtr *PitchedDevPtr, hipExtent Extent) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!PitchedDevPtr)
    RETURN(hipErrorInvalidValue);

  size_t Pitch = 0;

  hipError_t HipStatus = hipMallocPitch3DInternal(
      &PitchedDevPtr->ptr, &Pitch, Extent.width, Extent.height, Extent.depth);

  if (HipStatus == hipSuccess) {
    PitchedDevPtr->pitch = Pitch;
    PitchedDevPtr->xsize = Extent.width;
    PitchedDevPtr->ysize = Extent.height;
  }
  RETURN(HipStatus);

  CHIP_CATCH
}

hipError_t hipMemGetInfo(size_t *Free, size_t *Total) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Free)
    RETURN(hipErrorInvalidValue);

  if (!Total)
    RETURN(hipErrorInvalidValue);

  auto Dev = Backend->getActiveDevice();
  *Total = Dev->getGlobalMemSize();

  // Ensure the reported free memory accounts for minimum allocation size
  size_t usedMemory = Dev->getUsedGlobalMem();
  size_t minAllocSize = 1024;

  if (usedMemory > 0 && usedMemory < minAllocSize)
    usedMemory = minAllocSize;

  // Allocated memory should never exceed total memory.
  assert(*Total >= usedMemory); 

  *Free = *Total - usedMemory;

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipMemPtrGetInfo(void *Ptr, size_t *Size) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Ptr, Size);

  chipstar::AllocationInfo *AllocInfo =
      Backend->getActiveDevice()->AllocTracker->getAllocInfo(Ptr);
  *Size = AllocInfo->Size;

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipMemcpyInternal(void *Dst, const void *Src, size_t SizeBytes,
                             hipMemcpyKind Kind) {
  logDebug("hipMemcpy Dst={} Src={} Size={} Kind={}", Dst, Src, SizeBytes,
           hipMemcpyKindToString(Kind));

  if (SizeBytes == 0)
    return hipSuccess;

  NULLCHECK(Dst, Src);

  if (Dst == Src) {
    logWarn("Src and Dst are same. Skipping the copy");
    return hipSuccess;
  }

  if (Kind == hipMemcpyHostToHost) {
    memcpy(Dst, Src, SizeBytes);
    return hipSuccess;
  }

  auto Queue = Backend->getActiveDevice()->getDefaultQueue();
  checkMemcpyKind(*Queue->getDevice(), Kind);
  LOCK(Queue->QueueMtx);

  return Queue->memCopy(Dst, Src, SizeBytes, Kind);
}

hipError_t hipMemcpy(void *Dst, const void *Src, size_t SizeBytes,
                     hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyInternal(Dst, Src, SizeBytes, Kind));
  CHIP_CATCH
}

hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t Dst, hipDeviceptr_t Src,
                              size_t SizeBytes, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyAsyncInternal(Dst, Src, SizeBytes, hipMemcpyDeviceToDevice,
                                Stream));
  CHIP_CATCH
}

hipError_t hipMemcpyDtoD(hipDeviceptr_t Dst, hipDeviceptr_t Src,
                         size_t SizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyInternal(Dst, Src, SizeBytes, hipMemcpyDeviceToDevice));
  CHIP_CATCH
}

hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t Dst, const void *Src, size_t SizeBytes,
                              hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyAsyncInternal(Dst, Src, SizeBytes, hipMemcpyHostToDevice,
                                Stream));
  CHIP_CATCH
}

hipError_t hipMemcpyHtoD(hipDeviceptr_t Dst, const void *Src, size_t SizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyInternal(Dst, Src, SizeBytes, hipMemcpyHostToDevice));
  CHIP_CATCH
}

hipError_t hipMemcpyDtoHAsync(void *Dst, hipDeviceptr_t Src, size_t SizeBytes,
                              hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyAsyncInternal(Dst, Src, SizeBytes, hipMemcpyDeviceToHost,
                                Stream));
  CHIP_CATCH
}

hipError_t hipMemcpyDtoH(void *Dst, hipDeviceptr_t Src, size_t SizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyInternal(Dst, Src, SizeBytes, hipMemcpyDeviceToHost));
  CHIP_CATCH
}

static inline hipError_t hipMemsetAsyncInternal(void *Dst, int Value,
                                                size_t SizeBytes,
                                                hipStream_t Stream) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  const hipMemsetParams Params = {
      /* Dst */ Dst,
      /* elementSize*/ 1,
      /* height */ 1,
      /* pitch */ 1,
      /* value */ (unsigned int)Value, /* TODO Graphs - why is the arg for
                                          memset unsigned? */
      /* width */ SizeBytes};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemset>(Params)) {
    return hipSuccess;
  }

  char CharVal = Value;
  ChipQueue->memFillAsync(Dst, SizeBytes, &CharVal, 1);

  return hipSuccess;
}

hipError_t hipMemsetAsync(void *Dst, int Value, size_t SizeBytes,
                          hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!SizeBytes)
    return hipSuccess;

  if (!Dst)
    RETURN(hipErrorInvalidValue);

  RETURN(hipMemsetAsyncInternal(Dst, Value, SizeBytes, Stream));
  CHIP_CATCH
}

static inline hipError_t hipMemset2DAsyncInternal(void *Dst, size_t Pitch,
                                                  int Value, size_t Width,
                                                  size_t Height,
                                                  hipStream_t Stream) {
  if (!Stream || !Dst)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  LOCK(ChipQueue->QueueMtx);

  auto *AllocTracker = Backend->getActiveDevice()->AllocTracker;
  const auto *AllocInfo = AllocTracker->getAllocInfo(Dst);
  if (!AllocInfo || !AllocInfo->isDeviceAccessible())
    CHIPERR_LOG_AND_THROW("Invalid destination pointer!", hipErrorInvalidValue);
  if (Width > Pitch)
    CHIPERR_LOG_AND_THROW("Width exceeds pitch value!", hipErrorInvalidValue);
  int size = Pitch * Height - Pitch - Width;
  if (size > int(AllocInfo->Size))
    CHIPERR_LOG_AND_THROW("Out of bounds 2D memset!", hipErrorInvalidValue);
  int TrueHeight = AllocInfo->Size / Pitch;
  if (Height > TrueHeight)
    CHIPERR_LOG_AND_THROW("Height requested exceeds allocations!",
                          hipErrorInvalidValue);

  const hipMemsetParams Params = {
      /* Dst */ Dst,
      /* elementSize*/ 1,
      /* height */ Height,
      /* pitch */ Pitch,
      /* value */ (unsigned int)Value, /* TODO Graphs - why is the arg for
                                          memset unsigned? */
      /* width */ Width};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemset>(Params)) {
    return hipSuccess;
  }

  ChipQueue->memFillAsync2D(Dst, Pitch, Value, Width, Height);

  return hipSuccess;
}

hipError_t hipMemset2DAsync(void *Dst, size_t Pitch, int Value, size_t Width,
                            size_t Height, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemset2DAsyncInternal(Dst, Pitch, Value, Width, Height, Stream));
  CHIP_CATCH
}

hipError_t hipMemset2D(void *Dst, size_t Pitch, int Value, size_t Width,
                       size_t Height) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  auto Res =
      hipMemset2DAsyncInternal(Dst, Pitch, Value, Width, Height, ChipQueue);
  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

static inline hipError_t hipMemset3DAsyncInternal(hipPitchedPtr PitchedDevPtr,
                                                  int Value, hipExtent Extent,
                                                  hipStream_t Stream) {

  if (!PitchedDevPtr.ptr)
    RETURN(hipErrorInvalidValue);

  if (!Stream)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  LOCK(ChipQueue->QueueMtx);

  const hipMemsetParams Params = {
      /* Dst */ PitchedDevPtr.ptr,
      /* elementSize*/ 1,
      /* height */ Extent.height,
      /* pitch */ PitchedDevPtr.pitch,
      /* value */ (unsigned int)Value, /* TODO Graphs - why is the arg for
                                          memset unsigned? */
      /* width */ Extent.width};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemset>(Params))
    return hipSuccess;

  if (Extent.height * Extent.width * Extent.depth == 0)
    return hipSuccess;

  if (Extent.height > PitchedDevPtr.ysize ||
      Extent.width > PitchedDevPtr.xsize || Extent.depth > PitchedDevPtr.pitch)
    CHIPERR_LOG_AND_THROW("Extent exceeds allocation", hipErrorInvalidValue);

  // Check if pointer inside allocation range
  auto AllocTracker = ChipQueue->getDevice()->AllocTracker;
  chipstar::AllocationInfo *AllocInfo =
      AllocTracker->getAllocInfoCheckPtrRanges(PitchedDevPtr.ptr);
  if (!AllocInfo)
    CHIPERR_LOG_AND_THROW("PitchedDevPointer not found in allocation ranges",
                          hipErrorInvalidValue);

  // Check if extents don't overextend the allocation?

  size_t Width = Extent.width;
  size_t Height = Extent.height;
  size_t Depth = Extent.depth;

  if (PitchedDevPtr.pitch == Extent.width)
    ChipQueue->memFillAsync(PitchedDevPtr.ptr, Width * Height * Depth, &Value,
                            1);
  else
    ChipQueue->memFillAsync3D(PitchedDevPtr, Value, Extent);

  return hipSuccess;
}

hipError_t hipMemset3DAsync(hipPitchedPtr PitchedDevPtr, int Value,
                            hipExtent Extent, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!PitchedDevPtr.ptr)
    RETURN(hipErrorInvalidValue);

  if (!Stream)
    RETURN(hipErrorInvalidValue);

  if (Extent.height > PitchedDevPtr.ysize ||
      Extent.width > PitchedDevPtr.xsize || Extent.depth > PitchedDevPtr.pitch)
    RETURN(hipErrorInvalidValue);

  RETURN(hipMemset3DAsyncInternal(PitchedDevPtr, Value, Extent, Stream));
  CHIP_CATCH
}

hipError_t hipMemset3D(hipPitchedPtr PitchedDevPtr, int Value,
                       hipExtent Extent) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!PitchedDevPtr.ptr)
    RETURN(hipErrorInvalidValue);

  if (Extent.height > PitchedDevPtr.ysize ||
      Extent.width > PitchedDevPtr.xsize || Extent.depth > PitchedDevPtr.pitch)
    RETURN(hipErrorInvalidValue);

  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  auto Res = hipMemset3DAsyncInternal(PitchedDevPtr, Value, Extent, ChipQueue);
  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

static inline hipError_t hipMemsetInternal(void *Dst, int Value,
                                           size_t SizeBytes) {
  logDebug("hipMemset(Dst={}, Value={}, SizeBytes={})", Dst, Value, SizeBytes);

  if (!Dst)
    RETURN(hipErrorInvalidValue);

  char CharVal = Value;

  // Check if this pointer is registered
  auto AllocTracker = Backend->getActiveDevice()->AllocTracker;
  auto AllocInfo = AllocTracker->getAllocInfo(Dst);

  if (!AllocInfo)
    CHIPERR_LOG_AND_THROW("AllocInfo not found for the given pointer",
                          hipErrorInvalidValue);

  Backend->getActiveDevice()->getDefaultQueue()->memFill(Dst, SizeBytes,
                                                         &CharVal, 1);

  if (AllocInfo->HostPtr && !AllocInfo->isMappedHostAllocation()) {
    logDebug("DevPtr {} is associated with HostPtr {}", AllocInfo->DevPtr,
             AllocInfo->HostPtr);
    char *HostBase = static_cast<char *>(AllocInfo->HostPtr);
    char *D = static_cast<char *>(Dst);
    // Dst may be in the host range or the device range of the record.
    char *HostDst = D >= HostBase && D < HostBase + AllocInfo->Size
                        ? D
                        : HostBase + (D - static_cast<char *>(AllocInfo->DevPtr));
    if (AllocInfo->MemoryType == hipMemoryTypeUnified) {
      logDebug("AllocInfo->MemoryType == hipMemoryTypeUnified - skipping "
               "memset on host");
    } else if (AllocInfo->MemoryType == hipMemoryTypeHost) {
      logDebug("AllocInfo->MemoryType == hipMemoryTypeHost - executing memset "
               "on host");
      Backend->getActiveDevice()->getDefaultQueue()->MemMap(
          AllocInfo, chipstar::Queue::MEM_MAP_TYPE::HOST_WRITE);
      memset(HostDst, Value, SizeBytes);
      Backend->getActiveDevice()->getDefaultQueue()->MemUnmap(AllocInfo);
    } else if (AllocInfo->MemoryType == hipMemoryTypeManaged && AllocInfo->DevPtr) {
      // For managed memory (from hipHostRegister), we need to memset both
      // device and host sides. Device memset is already done above.
      // Host memset ensures the host-accessible memory is also updated.
      // DevPtr will be null if hipHostGetDevicePointer was never called, in
      // which case there is no device backing and only the host side exists.
      logDebug("AllocInfo->MemoryType == hipMemoryTypeManaged - executing "
               "memset on host");
      // No SVM map: HostPtr is host memory the caller registered.
      memset(HostDst, Value, SizeBytes);
    } else if (AllocInfo->MemoryType == hipMemoryTypeDevice) {
      CHIPERR_LOG_AND_THROW(
          "hipMemoryTypeDevice can't have an associated HostPtr", hipErrorTbd);
    } else if (AllocInfo->MemoryType == hipMemoryTypeArray) {
      CHIPERR_LOG_AND_THROW(
          "hipMemoryTypeArray can't have an associated HostPtr", hipErrorTbd);
    } else {
      CHIPERR_LOG_AND_THROW("Unknown MemoryType", hipErrorTbd);
    }
  }
  return hipSuccess;
}

hipError_t hipMemset(void *Dst, int Value, size_t SizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!SizeBytes)
    return hipSuccess;

  if (!Dst)
    RETURN(hipErrorInvalidValue);

  RETURN(hipMemsetInternal(Dst, Value, SizeBytes));
  CHIP_CATCH
}

hipError_t hipMemsetD8Async(hipDeviceptr_t Dest, unsigned char Value,
                            size_t Count, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Count)
    return hipSuccess;

  if (!Dest)
    CHIPERR_LOG_AND_THROW("Null dest pointer", hipErrorInvalidValue);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  const hipMemsetParams Params = {
      /* Dst */ Dest,
      /* elementSize*/ 1,
      /* height */ 1,
      /* pitch */ 1,
      /* value */ (unsigned int)Value, /* TODO Graphs - why is the arg for
                                          memset unsigned? */
      /* width */ Count};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemset>(Params))
    RETURN(hipSuccess);

  ChipQueue->memFillAsync(Dest, 1 * Count, &Value, 1);
  RETURN(hipSuccess);

  CHIP_CATCH
};

hipError_t hipMemsetD8(hipDeviceptr_t Dest, unsigned char Value,
                       size_t SizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!SizeBytes)
    return hipSuccess;
  NULLCHECK(Dest);

  if (!Dest)
    RETURN(hipErrorInvalidValue);

  RETURN(hipMemsetInternal(Dest, Value, SizeBytes));
  CHIP_CATCH
}

hipError_t hipMemsetD16Async(hipDeviceptr_t Dest, unsigned short Value,
                             size_t Count, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Count)
    return hipSuccess;

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  const hipMemsetParams Params = {
      /* Dst */ Dest,
      /* elementSize*/ 2,
      /* height */ 1,
      /* pitch */ 1,
      /* value */ (unsigned int)Value, /* TODO Graphs - why is the arg for
                                          memset unsigned? */
      /* width */ 2 * Count};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemset>(Params))
    RETURN(hipSuccess);

  ChipQueue->memFillAsync(Dest, 2 * Count, &Value, 2);
  RETURN(hipSuccess);

  CHIP_CATCH
}
hipError_t hipMemsetD16(hipDeviceptr_t Dest, unsigned short Value,
                        size_t Count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Count)
    return hipSuccess;
  NULLCHECK(Dest);

  Backend->getActiveDevice()->getDefaultQueue()->memFill(Dest, 2 * Count,
                                                         &Value, 2);
  RETURN(hipSuccess);

  CHIP_CATCH
};

hipError_t hipMemsetD32Async(hipDeviceptr_t Dst, int Value, size_t Count,
                             hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Count)
    return hipSuccess;

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  const hipMemsetParams Params = {
      /* Dst */ Dst,
      /* elementSize*/ 4,
      /* height */ 1,
      /* pitch */ 1,
      /* value */ (unsigned int)Value, /* TODO Graphs - why is the arg for
                                          memset unsigned? */
      /* width */ 4 * Count};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemset>(Params))
    RETURN(hipSuccess);

  ChipQueue->memFillAsync(Dst, 4 * Count, &Value, 4);
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipMemsetD32(hipDeviceptr_t Dst, int Value, size_t Count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Count)
    return hipSuccess;
  NULLCHECK(Dst);

  Backend->getActiveDevice()->getDefaultQueue()->memFill(Dst, 4 * Count, &Value,
                                                         4);
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipMemcpyParam2D(const hip_Memcpy2D *PCopy) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(PCopy);
  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  auto Res = hipMemcpyParam2DAsyncInternal(PCopy, ChipQueue);
  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

hipError_t hipMemcpy2D(void *Dst, size_t DPitch, const void *Src, size_t SPitch,
                       size_t Width, size_t Height, hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dst, Src);
  if (SPitch < 1 || DPitch < 1 || Width > DPitch)
    CHIPERR_LOG_AND_THROW("Source Pitch less than 1", hipErrorInvalidValue);

  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);

  hipError_t Res = hipMemcpy2DAsyncInternal(Dst, DPitch, Src, SPitch, Width,
                                            Height, Kind, ChipQueue);

  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(hipSuccess);
  CHIP_CATCH
}

static inline hipError_t
hipMemcpy2DToArrayAsyncInternal(hipArray *Dst, size_t WOffset, size_t HOffset,
                                const void *Src, size_t SPitch, size_t Width,
                                size_t Height, hipMemcpyKind Kind,
                                hipStream_t Stream) {
  if (!Dst)
    return hipErrorInvalidHandle;

  if (Width == 0 || Height == 0)
    return hipSuccess;

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);
  LOCK(ChipQueue->QueueMtx);

  const hipMemcpy3DParms Params = {
      /* hipArray_t srcArray */ nullptr,
      /* struct hipPos srcPos */ make_hipPos(1, 1, 1),
      /* struct hipPitchedPtr srcPtr */
      make_hipPitchedPtr(const_cast<void *>(Src), SPitch, Width, Height),
      /* hipArray_t dstArray */ Dst,
      /* struct hipPos dstPos */ make_hipPos(WOffset, HOffset, 1),
      /* struct hipPitchedPtr dstPtr */ make_hipPitchedPtr(nullptr, 0, 0, 0),
      /* struct hipExtent extent */ make_hipExtent(Width, Height, 1),
      /* enum hipMemcpyKind kind */ Kind};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpy>(Params)) {
    return hipSuccess;
  }

  size_t ByteSize = getChannelByteSize(Dst->desc);

  if ((WOffset + Width > (Dst->width * ByteSize)) || Width > SPitch)
    return hipErrorInvalidValue;

  size_t SrcW = SPitch;
  size_t DstW = (Dst->width) * ByteSize;
  for (size_t Offset = HOffset; Offset < Height; ++Offset) {
    void *DstP = ((unsigned char *)Dst->data + Offset * DstW);
    void *SrcP = ((unsigned char *)Src + Offset * SrcW);
    if (Kind == hipMemcpyHostToHost)
      memcpy(DstP, SrcP, Width);
    else
      ChipQueue->memCopyAsync(DstP, SrcP, Width, Kind);
  }

  return hipSuccess;
};

hipError_t hipMemcpy2DToArrayAsync(hipArray *Dst, size_t WOffset,
                                   size_t HOffset, const void *Src,
                                   size_t SPitch, size_t Width, size_t Height,
                                   hipMemcpyKind Kind, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Src);
  RETURN(hipMemcpy2DToArrayAsyncInternal(Dst, WOffset, HOffset, Src, SPitch,
                                         Width, Height, Kind, Stream));
  CHIP_CATCH
};

hipError_t hipMemcpy2DToArray(hipArray *Dst, size_t WOffset, size_t HOffset,
                              const void *Src, size_t SPitch, size_t Width,
                              size_t Height, hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Src);
  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);

  auto Res = hipMemcpy2DToArrayAsyncInternal(Dst, WOffset, HOffset, Src, SPitch,
                                             Width, Height, Kind, ChipQueue);

  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

static inline hipError_t
hipMemcpy2DFromArrayAsyncInternal(void *Dst, size_t DPitch,
                                  hipArray_const_t Src, size_t WOffset,
                                  size_t HOffset, size_t Width, size_t Height,
                                  hipMemcpyKind Kind, hipStream_t Stream) {
  if (!Src)
    return hipErrorInvalidHandle;

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);
  LOCK(ChipQueue->QueueMtx);

  const hipMemcpy3DParms Params = {
      /* hipArray_t srcArray */ const_cast<hipArray_t>(Src),
      /* struct hipPos srcPos */ make_hipPos(WOffset, HOffset, 1),
      /* struct hipPitchedPtr srcPtr */ make_hipPitchedPtr(nullptr, 0, 0, 0),
      /* hipArray_t dstArray */ nullptr,
      /* struct hipPos dstPos */ make_hipPos(1, 1, 1),
      /* struct hipPitchedPtr dstPtr */
      make_hipPitchedPtr(Dst, DPitch, Width, Height),
      /* struct hipExtent extent */ make_hipExtent(Width, Height, 1),
      /* enum hipMemcpyKind kind */ Kind};
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpy>(Params)) {
    return hipSuccess;
  }

  if (!Width || !Height)
    return hipSuccess;

  size_t ByteSize;
  if (Src) {
    switch (Src[0].desc.f) {
    case hipChannelFormatKindSigned:
      ByteSize = sizeof(int);
      break;
    case hipChannelFormatKindUnsigned:
      ByteSize = sizeof(unsigned int);
      break;
    case hipChannelFormatKindFloat:
      ByteSize = sizeof(float);
      break;
    case hipChannelFormatKindNone:
      ByteSize = sizeof(size_t);
      break;
    }
  } else {
    return hipErrorUnknown;
  }

  if ((WOffset + Width > (Src->width * ByteSize)) || Width > DPitch) {
    return hipErrorInvalidValue;
  }

  size_t DstW = DPitch;
  size_t SrcW = (Src->width) * ByteSize;
  // TODO 1.1
  //   ChipQueue->memCopy2DAsync(Dst, DstW, Src->data, SrcW, Width, Height);
  for (size_t Offset = 0; Offset < Height; ++Offset) {
    void *SrcP = ((unsigned char *)Src->data + Offset * SrcW);
    void *DstP = ((unsigned char *)Dst + Offset * DstW);
    if (Kind == hipMemcpyHostToHost)
      memcpy(DstP, SrcP, Width);
    else
      ChipQueue->memCopyAsync(DstP, SrcP, Width, Kind);
  }

  return hipSuccess;
}

hipError_t hipMemcpy2DFromArrayAsync(void *Dst, size_t DPitch,
                                     hipArray_const_t Src, size_t WOffset,
                                     size_t HOffset, size_t Width,
                                     size_t Height, hipMemcpyKind Kind,
                                     hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dst);
  RETURN(hipMemcpy2DFromArrayAsyncInternal(Dst, DPitch, Src, WOffset, HOffset,
                                           Width, Height, Kind, Stream));
  CHIP_CATCH
}

hipError_t hipMemcpy2DFromArray(void *Dst, size_t DPitch, hipArray_const_t Src,
                                size_t WOffset, size_t HOffset, size_t Width,
                                size_t Height, hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dst);
  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  checkMemcpyKind(*ChipQueue->getDevice(), Kind);

  auto Res = hipMemcpy2DFromArrayAsyncInternal(
      Dst, DPitch, Src, WOffset, HOffset, Width, Height, Kind, ChipQueue);
  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

hipError_t hipMemcpyToArray(hipArray *Dst, size_t WOffset, size_t HOffset,
                            const void *Src, size_t Count, hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dst, Src);

  void *DstP = (unsigned char *)Dst->data + WOffset;
  RETURN(hipMemcpyInternal(DstP, Src, Count, Kind));
  CHIP_CATCH
}

hipError_t hipMemcpyFromArray(void *Dst, hipArray_const_t SrcArray,
                              size_t WOffset, size_t HOffset, size_t Count,
                              hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dst, SrcArray);

  void *SrcP = (unsigned char *)SrcArray->data + WOffset;
  RETURN(hipMemcpyInternal(Dst, SrcP, Count, Kind));

  CHIP_CATCH
}

// Like the AMD runtime, a linear array copy must stay within one row.
static void checkArrayRowRange(const hipArray *Array, size_t Offset,
                               size_t Count) {
  auto Info =
      Backend->getActiveDevice()->AllocTracker->getAllocInfo(Array->data);
  if (!Info)
    CHIPERR_LOG_AND_THROW("Array not allocated on device",
                          hipErrorInvalidValue);
  size_t RowSize = Info->Size / std::max<size_t>(Array->height, 1) /
                   std::max<size_t>(Array->depth, 1);
  if (Offset > RowSize || Count > RowSize - Offset)
    CHIPERR_LOG_AND_THROW("Copy outside of the array row",
                          hipErrorInvalidValue);
}

hipError_t hipMemcpyAtoH(void *Dst, hipArray *SrcArray, size_t SrcOffset,
                         size_t Count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dst, SrcArray);
  checkArrayRowRange(SrcArray, SrcOffset, Count);

  RETURN(hipMemcpyInternal((char *)Dst, (char *)SrcArray->data + SrcOffset,
                           Count, hipMemcpyDeviceToHost));

  CHIP_CATCH
}

hipError_t hipMemcpyHtoA(hipArray *DstArray, size_t DstOffset,
                         const void *SrcHost, size_t Count) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(SrcHost, DstArray);

  checkArrayRowRange(DstArray, DstOffset, Count);

  RETURN(hipMemcpyInternal((char *)DstArray->data + DstOffset, SrcHost, Count,
                           hipMemcpyHostToDevice));

  CHIP_CATCH
}

hipError_t hipMemcpy3DAsyncInternal(const struct hipMemcpy3DParms *Params,
                                    hipStream_t Stream) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  LOCK(ChipQueue->QueueMtx);

  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpy>(Params)) {
    return hipSuccess;
  }

  const HIP_MEMCPY3D PDrvI = getDrvMemcpy3DDesc(*Params);
  const HIP_MEMCPY3D *PDrv = &PDrvI;

  size_t ByteSize = 1;
  size_t Depth;
  size_t Height;
  size_t Width;
  size_t WidthInBytes;
  size_t SrcPitch;
  size_t DstPitch;
  void *SrcPtr;
  void *DstPtr;
  size_t YSize;
  size_t XSize;

  bool ArrayDst = Params->dstArray != nullptr ? true : false;
  bool ArraySrc = Params->srcArray != nullptr ? true : false;
  bool DrvSrc = false;
  if (ArrayDst)
    DrvSrc = Params->dstArray->isDrv;

  if (ArrayDst || ArraySrc) {
    auto Desc = ArrayDst ? Params->dstArray->desc.f : Params->srcArray->desc.f;
    switch (Desc) {
    case hipChannelFormatKindSigned:
      ByteSize = sizeof(int);
      break;
    case hipChannelFormatKindUnsigned:
      ByteSize = sizeof(unsigned int);
      break;
    case hipChannelFormatKindFloat:
      ByteSize = sizeof(float);
      break;
    case hipChannelFormatKindNone:
      ByteSize = sizeof(size_t);
      break;
    }
  }

  if (ArrayDst && DrvSrc) {

    Depth = PDrv->Depth;
    Height = PDrv->Height;
    WidthInBytes = PDrv->WidthInBytes;
    Width = WidthInBytes / ByteSize;
    DstPitch = PDrv->dstArray->width * 4;
    SrcPitch = PDrv->srcPitch;
    SrcPtr = (void *)PDrv->srcHost;
    YSize = PDrv->srcHeight;
    XSize = PDrv->srcXInBytes / ByteSize;
    DstPtr = PDrv->dstArray->data;
  } else { // non Drc params
    Depth = Params->extent.depth;
    Height = Params->extent.height;
    Width = Params->extent.width;
    WidthInBytes = Params->extent.width * ByteSize;

    if (ArraySrc) {
      SrcPitch = PDrv->srcArray->width * ByteSize; // ???
      SrcPtr = Params->srcArray->data;
    } else {
      SrcPitch = Params->srcPtr.pitch;
      SrcPtr = Params->srcPtr.ptr;
    }

    if (ArraySrc) {
      YSize = Params->srcArray->height;
      XSize = Params->srcArray->width;
    } else {
      YSize = Params->srcPtr.ysize;
      XSize = Params->srcPtr.xsize;
    }

    if (ArrayDst) {
      DstPitch = Params->dstArray->width * ByteSize;
      DstPtr = Params->dstArray->data;
    } else {
      DstPitch = Params->dstPtr.pitch;
      DstPtr = Params->dstPtr.ptr;
    }
  }

  if (YSize * XSize == 0)
    return hipSuccess;
  if (WidthInBytes == 0)
    return hipSuccess;
  if (Depth == 0)
    return hipSuccess;
  if (Height == 0)
    return hipSuccess;

  size_t srcSlicePitch = SrcPitch * YSize;
  size_t dstSlicePitch = DstPitch * YSize;
  if ((WidthInBytes == DstPitch) && (WidthInBytes == SrcPitch))
    ChipQueue->memCopyAsync(DstPtr, SrcPtr, WidthInBytes * Height * Depth,
                            Params->kind);
  else {
    // TODO What am I doing wrong here?
    // ChipQueue->memCopy3DAsync(DstPtr, DstPitch, dstSlicePitch, SrcPtr,
    // SrcPitch, srcSlicePitch, Width, Height, Depth);
    for (size_t i = 0; i < Depth; i++) {
      for (size_t j = 0; j < Height; j++) {
        unsigned char *Src =
            (unsigned char *)SrcPtr + i * YSize * SrcPitch + j * SrcPitch;
        unsigned char *Dst =
            (unsigned char *)DstPtr + i * Height * DstPitch + j * DstPitch;
        if (Params->kind == hipMemcpyHostToHost)
          memcpy(Dst, Src, WidthInBytes);
        else
          ChipQueue->memCopyAsync(Dst, Src, WidthInBytes, Params->kind);
      }
    }
  }
  return hipSuccess;
}

hipError_t hipMemcpy3DAsync(const struct hipMemcpy3DParms *Params,
                            hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Params);
  RETURN(hipMemcpy3DAsyncInternal(Params, Stream));
  CHIP_CATCH
}

hipError_t hipMemcpy3D(const struct hipMemcpy3DParms *Params) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Params);

  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();
  auto Res = hipMemcpy3DAsyncInternal(Params, ChipQueue);
  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

hipError_t hipFuncGetAttributes(hipFuncAttributes *Attr,
                                const void *HostFunction) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Attr);

  chipstar::Device *Dev = Backend->getActiveDevice();
  chipstar::Kernel *Kernel = Dev->findKernel(HostPtr(HostFunction));
  if (!Kernel)
    RETURN(hipErrorInvalidDeviceFunction);
  hipError_t Res = Kernel->getAttributes(Attr);
  RETURN(Res);

  CHIP_CATCH
}

hipError_t hipFuncGetAttribute(int *value, hipFunction_attribute attrib,
                               hipFunction_t hfunc) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(value);
  ERROR_IF(!hfunc, hipErrorInvalidResourceHandle);

  hipFuncAttributes Attr;
  hipError_t Res = static_cast<chipstar::Kernel *>(hfunc)->getAttributes(&Attr);
  if (Res != hipSuccess)
    RETURN(Res);
  switch (attrib) {
  case HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
    *value = Attr.maxThreadsPerBlock;
    break;
  case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
    *value = Attr.sharedSizeBytes;
    break;
  case HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
    *value = Attr.constSizeBytes;
    break;
  case HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
    *value = Attr.localSizeBytes;
    break;
  case HIP_FUNC_ATTRIBUTE_NUM_REGS:
    *value = Attr.numRegs;
    break;
  case HIP_FUNC_ATTRIBUTE_PTX_VERSION:
    *value = Attr.ptxVersion;
    break;
  case HIP_FUNC_ATTRIBUTE_BINARY_VERSION:
    *value = Attr.binaryVersion;
    break;
  case HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA:
    *value = Attr.cacheModeCA;
    break;
  case HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
    *value = Attr.maxDynamicSharedSizeBytes;
    break;
  case HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
    *value = Attr.preferredShmemCarveout;
    break;
  default:
    RETURN(hipErrorInvalidValue);
  }
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipModuleGetGlobal(hipDeviceptr_t *Dptr, size_t *Bytes,
                              hipModule_t Hmod, const char *Name) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Dptr, Bytes, Hmod, Name);
  auto *ChipModule = static_cast<chipstar::Module *>(Hmod);

  chipstar::DeviceVar *Var = ChipModule->getGlobalVar(Name);
  ERROR_IF(!Var, hipErrorNotFound);

  // Variables registered from a module-loaded SPIR-V (hipModuleLoadDataEx)
  // are not allocated until something forces it. hipMemcpyToSymbol calls
  // prepareDeviceVariables for this exact reason; do the same here so the
  // returned device address is non-null. Without this, getDevAddr()
  // returns nullptr and consumers (e.g. LAMMPS' hipMemcpyHtoD into a
  // __device__ pointer slot) fail with hipErrorInvalidHandle.
  {
    auto *Device = Backend->getActiveDevice();
    LOCK(Device->DeviceVarMtx);
    ChipModule->prepareDeviceVariablesNoLock(Device, Device->getDefaultQueue());
  }

  *Dptr = Var->getDevAddr();
  if (Bytes) *Bytes = Var->getSize();

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGetSymbolSize(size_t *Size, const void *Symbol) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Size, Symbol);

  chipstar::DeviceVar *Var =
      Backend->getActiveDevice()->getGlobalVar((const char *)Symbol);
  ERROR_IF(!Var, hipErrorInvalidSymbol);

  *Size = Var->getSize();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipMemcpyToSymbolAsyncInternal(const void *Symbol, const void *Src,
                                          size_t SizeBytes, size_t Offset,
                                          hipMemcpyKind Kind,
                                          hipStream_t Stream) {

  if (!Symbol)
    CHIPERR_LOG_AND_THROW("Destination is invalid symbol!",
                          hipErrorInvalidSymbol);
  if (!Src && SizeBytes)
    CHIPERR_LOG_AND_THROW("Source is nullptr!", hipErrorInvalidValue);
  if (!(Kind == hipMemcpyHostToDevice || Kind == hipMemcpyDeviceToDevice ||
        Kind == hipMemcpyDefault))
    CHIPERR_LOG_AND_THROW("Invalid memcpy direction!",
                          hipErrorInvalidMemcpyDirection);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpyToSymbol>(
          const_cast<void *>(Src), Symbol, SizeBytes, Offset, Kind)) {
    return hipSuccess;
  }

  Backend->getActiveDevice()->prepareDeviceVariables(HostPtr(Symbol));

  chipstar::DeviceVar *Var = Backend->getActiveDevice()->getGlobalVar(Symbol);

  ERROR_IF(!Var, hipErrorInvalidSymbol);
  if (Offset + SizeBytes > Var->getSize())
    CHIPERR_LOG_AND_THROW("Copy has out-of-bounds accesses!",
                          hipErrorInvalidValue);
  if (!SizeBytes)
    return hipSuccess;
  void *DevPtr = Var->getDevAddr();
  assert(DevPtr && "Found the symbol but not its device address?");

  ChipQueue->memCopyAsync((void *)((intptr_t)DevPtr + Offset), Src, SizeBytes,
                          Kind);
  return hipSuccess;
}

hipError_t hipMemcpyToSymbolAsync(const void *Symbol, const void *Src,
                                  size_t SizeBytes, size_t Offset,
                                  hipMemcpyKind Kind, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyToSymbolAsyncInternal(Symbol, Src, SizeBytes, Offset, Kind,
                                        Stream));
  CHIP_CATCH
}

hipError_t hipMemcpyToSymbol(const void *Symbol, const void *Src,
                             size_t SizeBytes, size_t Offset,
                             hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();

  hipError_t Res = hipMemcpyToSymbolAsyncInternal(Symbol, Src, SizeBytes,
                                                  Offset, Kind, ChipQueue);

  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

hipError_t hipMemcpyFromSymbolAsyncInternal(void *Dst, const void *Symbol,
                                            size_t SizeBytes, size_t Offset,
                                            hipMemcpyKind Kind,
                                            hipStream_t Stream) {

  if (!Dst && SizeBytes)
    CHIPERR_LOG_AND_THROW("Destination is nullptr!", hipErrorInvalidValue);
  if (!Symbol)
    CHIPERR_LOG_AND_THROW("Source is invalid symbol!", hipErrorInvalidSymbol);
  if (!(Kind == hipMemcpyDeviceToHost || Kind == hipMemcpyDeviceToDevice ||
        Kind == hipMemcpyDefault))
    CHIPERR_LOG_AND_THROW("Invalid memcpy direction!",
                          hipErrorInvalidMemcpyDirection);

  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeMemcpyFromSymbol>(
          const_cast<void *>(Dst), Symbol, SizeBytes, Offset, Kind)) {
    return hipSuccess;
  }

  Backend->getActiveDevice()->prepareDeviceVariables(HostPtr(Symbol));
  chipstar::DeviceVar *Var = ChipQueue->getDevice()->getGlobalVar(Symbol);
  ERROR_IF(!Var, hipErrorInvalidSymbol);
  if (Offset + SizeBytes > Var->getSize())
    CHIPERR_LOG_AND_THROW("Copy has out-of-bounds accesses!",
                          hipErrorInvalidValue);
  if (!SizeBytes)
    return hipSuccess;
  void *DevPtr = Var->getDevAddr();

  ChipQueue->memCopyAsync(Dst, (void *)((intptr_t)DevPtr + Offset), SizeBytes,
                          Kind);
  return hipSuccess;
}

hipError_t hipMemcpyFromSymbolAsync(void *Dst, const void *Symbol,
                                    size_t SizeBytes, size_t Offset,
                                    hipMemcpyKind Kind, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipMemcpyFromSymbolAsyncInternal(Dst, Symbol, SizeBytes, Offset, Kind,
                                          Stream));
  CHIP_CATCH
}

hipError_t hipMemcpyFromSymbol(void *Dst, const void *Symbol, size_t SizeBytes,
                               size_t Offset, hipMemcpyKind Kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  auto ChipQueue = Backend->getActiveDevice()->getDefaultQueue();

  hipError_t Res = hipMemcpyFromSymbolAsyncInternal(Dst, Symbol, SizeBytes,
                                                    Offset, Kind, ChipQueue);

  if (Res == hipSuccess)
    ChipQueue->finish();

  RETURN(Res);
  CHIP_CATCH
}

static inline hipError_t hipModuleLoadDataInternal(hipModule_t *ModuleHandle,
                                                   const void *Image) {
  std::string ErrorMsg;
  // Image is expected to be a Clang offload bundle.
  std::string_view ModuleCode = extractSPIRVModule(Image, ErrorMsg);
  if (ModuleCode.empty()) {
    logDebug("{}", ErrorMsg);
    return hipErrorTbd;
  }

  auto Entry = getSPVRegister().registerSource(ModuleCode);
  auto *SrcMod = getSPVRegister().getSource(Entry);
  auto *ChipModule = Backend->getActiveDevice()->getOrCreateModule(*SrcMod);
  
  // Register device variables from the source module
  Backend->getActiveDevice()->registerModuleVariables(ChipModule, SrcMod);
  
  *ModuleHandle = ChipModule;

  return hipSuccess;
}

hipError_t hipModuleLoadData(hipModule_t *ModuleHandle, const void *Image) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(ModuleHandle, Image);
  RETURN(hipModuleLoadDataInternal(ModuleHandle, Image));
  CHIP_CATCH
}

hipError_t hipModuleLoadDataEx(hipModule_t *Module, const void *Image,
                               unsigned int NumOptions, hipJitOption *Options,
                               void **OptionValues) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Module, Image);
  RETURN(hipModuleLoadDataInternal(Module, Image));
  CHIP_CATCH
}

static inline hipError_t hipLaunchKernelInternal(const void *HostFunction,
                                                 dim3 GridDim, dim3 BlockDim,
                                                 void **Args, size_t SharedMem,
                                                 hipStream_t Stream) {
  if (!Args) {
    auto *K = Backend->getActiveDevice()->findKernel(HostPtr(HostFunction));
    if (K && K->getFuncInfo()->getNumClientArgs())
      return hipErrorInvalidValue;
  }
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  if (ChipQueue->captureIntoGraph<CHIPGraphNodeKernel>(
          HostFunction, GridDim, BlockDim, Args, SharedMem)) {
    return hipSuccess;
  }

  auto *Device = Backend->getActiveDevice();
  Device->prepareDeviceVariables(HostPtr(HostFunction));

  auto *ChipKernel = Device->findKernel(HostPtr(HostFunction));
  if (!ChipKernel)
    CHIPERR_LOG_AND_THROW("Unexpected error: could not find a kernel.",
                          hipErrorTbd);
  ChipQueue->launchKernel(ChipKernel, GridDim, BlockDim, Args, SharedMem);
  handleAbortRequest(*ChipQueue, *ChipKernel->getModule());

  return hipSuccess;
}

hipError_t hipLaunchKernel(const void *HostFunction, dim3 GridDim,
                           dim3 BlockDim, void **Args, size_t SharedMem,
                           hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(HostFunction);
  RETURN(hipLaunchKernelInternal(HostFunction, GridDim, BlockDim, Args,
                                 SharedMem, Stream));
  CHIP_CATCH
}

static unsigned getNumTextureDimensions(const hipResourceDesc *ResDesc) {
  switch (ResDesc->resType) {
  default:
    CHIPASSERT(false && "Unknown resource type.");
    return 0;
  case hipResourceTypeLinear:
    return 1;
  case hipResourceTypePitch2D:
    return 2;
  case hipResourceTypeArray: {
    switch (ResDesc->res.array.array->textureType) {
    default:
      CHIPASSERT(false && "Unknown texture type.");
      return 0;
    case hipTextureType1D:
    case hipTextureType1DLayered:
      return 1;
    case hipTextureType2D:
    case hipTextureType2DLayered:
    case hipTextureTypeCubemap:
    case hipTextureTypeCubemapLayered:
      return 2;
    case hipTextureType3D:
      return 3;
    }
  }
  }
  CHIPASSERT(false && "Unreachable.");
  return 0;
}

hipError_t
hipCreateTextureObject(hipTextureObject_t *TexObject,
                       const hipResourceDesc *ResDesc,
                       const hipTextureDesc *TexDesc,
                       const struct hipResourceViewDesc *ResViewDesc) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!TexObject)
    RETURN(hipErrorInvalidValue);

  // Initialize the output handle so that any error return below leaves the
  // caller with a safe, destroyable value. Otherwise a RAII wrapper that
  // calls hipDestroyTextureObject during exception unwind would operate on an
  // uninitialized handle and crash. See #1256. Value-initialize so this
  // compiles whether hipTextureObject_t is a pointer or an integral handle.
  *TexObject = hipTextureObject_t{};

  if (!ResDesc)
    RETURN(hipErrorInvalidValue);

  if (!TexDesc)
    RETURN(hipErrorInvalidValue);

  // Check the descriptions are valid and supported.
  switch (ResDesc->resType) {
  default:
    RETURN(hipErrorInvalidValue);
  case hipResourceTypeArray: {
    if (!ResDesc->res.array.array || !ResDesc->res.array.array->data)
      RETURN(hipErrorInvalidValue);

    break;
  }
  case hipResourceTypeLinear: {
    if (!ResDesc->res.linear.devPtr)
      RETURN(hipErrorInvalidValue);

    size_t MaxTexInTexels = Backend->getActiveDevice()->getAttr(
        hipDeviceAttributeMaxTexture1DLinear);
    size_t MaxTexInBytes =
        MaxTexInTexels * getChannelByteSize(ResDesc->res.linear.desc);
    if (ResDesc->res.linear.sizeInBytes > MaxTexInBytes)
      RETURN(hipErrorInvalidValue);

    break;
  }
  case hipResourceTypePitch2D: {
    auto &Pitch2dDesc = ResDesc->res.pitch2D;
    if (!Pitch2dDesc.devPtr)
      RETURN(hipErrorInvalidValue);

    size_t PitchInTexels =
        Pitch2dDesc.pitchInBytes / getChannelByteSize(Pitch2dDesc.desc);
    if (PitchInTexels < Pitch2dDesc.width)
      RETURN(hipErrorInvalidValue);

    size_t MaxDimSize = Backend->getActiveDevice()->getAttr(
        hipDeviceAttributeMaxTexture2DLinear);
    if (Pitch2dDesc.width > MaxDimSize || Pitch2dDesc.height > MaxDimSize ||
        PitchInTexels > MaxDimSize)
      RETURN(hipErrorInvalidValue);

    break;
  }
  };

  unsigned NumDims = getNumTextureDimensions(ResDesc);
  bool AddrModeSupported =
      (NumDims < 2 || TexDesc->addressMode[0] == TexDesc->addressMode[1]) &&
      (NumDims < 3 || TexDesc->addressMode[0] == TexDesc->addressMode[2]);
  if (!AddrModeSupported)
    CHIPERR_LOG_AND_THROW(
        "Heterogeneous texture addressing modes are not supported yet",
        hipErrorTbd);

  chipstar::Texture *RetObj =
      Backend->getActiveDevice()->createTexture(ResDesc, TexDesc, ResViewDesc);
  if (RetObj) {
    *TexObject = reinterpret_cast<hipTextureObject_t>(RetObj);
    RETURN(hipSuccess);
  } else
    RETURN(hipErrorInvalidValue);
  CHIP_CATCH
}

hipError_t hipDestroyTextureObject(hipTextureObject_t TextureObject) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  // TODO CRITCAL look into the define for hipTextureObject_t
  if (!TextureObject)
    RETURN(hipSuccess);
  chipstar::Texture *ChipTexture = (chipstar::Texture *)TextureObject;
  Backend->getActiveDevice()->destroyTexture(ChipTexture);
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipGetTextureObjectResourceDesc(hipResourceDesc *ResDesc,
                                           hipTextureObject_t TextureObject) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!TextureObject)
    RETURN(hipErrorInvalidValue);
  chipstar::Texture *ChipTexture = (chipstar::Texture *)TextureObject;
  *ResDesc = ChipTexture->getResourceDesc();
  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipModuleLoad(hipModule_t *Module, const char *FuncName) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Module, FuncName);

  // The file is a Clang offload bundle, identical in format to the image
  // accepted by hipModuleLoadData, so read it and reuse the same load path.
  // (Previously this function was a no-op stub: it returned hipSuccess
  // without initializing *Module, leaving callers with a garbage module
  // handle that produced a "kernel not found" error or a segfault.)
  std::ifstream ModuleFile(FuncName,
                           std::ios::in | std::ios::binary | std::ios::ate);
  ERROR_IF((ModuleFile.fail()), hipErrorFileNotFound);

  size_t Size = ModuleFile.tellg();
  std::string Content(Size, '\0');
  ModuleFile.seekg(0, std::ios::beg);
  ModuleFile.read(&Content[0], Size);
  ModuleFile.close();

  RETURN(hipModuleLoadDataInternal(Module, Content.data()));
  CHIP_CATCH
}

hipError_t hipModuleUnload(hipModule_t Module) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Module);
  logDebug("hipModuleUnload(Module={}", (void *)Module);

  // Synchronize all queues before releasing the module.  Some OpenCL drivers
  // (e.g. Intel Arc / libigdrcl.so) crash in clFinish() if the underlying
  // cl::Program is released while kernels compiled from it are still in-flight.
  // Completing all work first ensures the driver holds no dangling references
  // to the program object when we call delete Module below.
  auto SyncStatus = hipDeviceSynchronizeInternal();
  if (SyncStatus != hipSuccess)
    RETURN(SyncStatus);

  auto *ChipModule = reinterpret_cast<chipstar::Module *>(Module);
  const auto &SrcMod = ChipModule->getSourceModule();
  Backend->getActiveDevice()->eraseModule(ChipModule);
  getSPVRegister().unregisterSource(&SrcMod);

  RETURN(hipSuccess);
  CHIP_CATCH
}

hipError_t hipModuleGetFunction(hipFunction_t *Function, hipModule_t Module,
                                const char *Name) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Function, Module, Name);
  auto ChipModule = (chipstar::Module *)Module;
  chipstar::Kernel *Kernel = ChipModule->getKernelByName(Name);

  ERROR_IF((!Kernel), hipErrorInvalidDeviceFunction);

  *Function = Kernel;
  RETURN(hipSuccess);
  CHIP_CATCH
}

static inline hipError_t hipModuleLaunchKernelInternal(
    hipFunction_t Kernel, unsigned int GridDimX, unsigned int GridDimY,
    unsigned int GridDimZ, unsigned int BlockDimX, unsigned int BlockDimY,
    unsigned int BlockDimZ, unsigned int SharedMemBytes, hipStream_t Stream,
    void *KernelParams[], void *Extra[]) {
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));

  if (KernelParams == Extra)
    CHIPERR_LOG_AND_THROW("either kernelParams or extra is required",
                          hipErrorLaunchFailure);

  dim3 Grid(GridDimX, GridDimY, GridDimZ);
  dim3 Block(BlockDimX, BlockDimY, BlockDimZ);

  auto ChipKernel = static_cast<chipstar::Kernel *>(Kernel);
  auto *ChipModule = ChipKernel->getModule();
  auto *Device = Backend->getActiveDevice();
  {
    LOCK(Device->DeviceVarMtx);
    ChipModule->prepareDeviceVariablesNoLock(Device, ChipQueue);
  }

  if (KernelParams)
    ChipQueue->launchKernel(ChipKernel, Grid, Block, KernelParams,
                            SharedMemBytes);
  else {
    // Convert the "extra" argument passing style to KernelParams's
    // format (an array of pointers to the argument data) for avoiding
    // adding another argument processing logic in the downstream.

    void *ExtraArgBuf = nullptr;
    // Some limit to avoid a run away case (e.g. missing HIP_LAUNCH_PARAM_END).
    constexpr unsigned ArgLimit = 100;
    for (unsigned i = 0; Extra[i] != HIP_LAUNCH_PARAM_END && i < ArgLimit;
         i++) {
      if (Extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER)
        ExtraArgBuf = Extra[++i];
      else if (Extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) {
        i++; // Ignore setting value.
        continue;
      } else
        return hipErrorInvalidValue;
    }

    if (!ExtraArgBuf) // Null argument pointer.
      return hipErrorInvalidValue;

    auto ChipKernel = static_cast<chipstar::Kernel *>(Kernel);

    auto *FuncInfo = ChipKernel->getFuncInfo();
    auto ParamBuffer = convertExtraArgsToPointerArray(ExtraArgBuf, *FuncInfo);

    ChipQueue->launchKernel(ChipKernel, Grid, Block, ParamBuffer.data(),
                            SharedMemBytes);
  }

  handleAbortRequest(*ChipQueue, *ChipKernel->getModule());
  return hipSuccess;
}

hipError_t hipModuleLaunchKernel(hipFunction_t Kernel, unsigned int GridDimX,
                                 unsigned int GridDimY, unsigned int GridDimZ,
                                 unsigned int BlockDimX, unsigned int BlockDimY,
                                 unsigned int BlockDimZ,
                                 unsigned int SharedMemBytes,
                                 hipStream_t Stream, void *KernelParams[],
                                 void *Extra[]) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(hipModuleLaunchKernelInternal(
      Kernel, GridDimX, GridDimY, GridDimZ, BlockDimX, BlockDimY, BlockDimZ,
      SharedMemBytes, Stream, KernelParams, Extra));
  CHIP_CATCH
}

hipError_t hipExtModuleLaunchKernel(
    hipFunction_t Kernel,
    // NOTE: Grid units are threads/work-items instead of blocks/workgroups.
    uint32_t GlobalWorkSizeX, uint32_t GlobalWorkSizeY,
    uint32_t GlobalWorkSizeZ, uint32_t LocalWorkSizeX, uint32_t LocalWorkSizeY,
    uint32_t LocalWorkSizeZ, size_t SharedMemBytes, hipStream_t Stream,
    void **KernelParams, void **Extra, hipEvent_t StartEvent,
    hipEvent_t StopEvent, uint32_t Flags) {

  CHIP_TRY
  NULLCHECK(Kernel);
  // A zero local size would trap on the modulo below; reject it before that.
  if (LocalWorkSizeX == 0 || LocalWorkSizeY == 0 || LocalWorkSizeZ == 0)
    RETURN(hipErrorInvalidValue);
  // Null checks on the KernelParams and Extra arguments are performed by
  // hipModuleLaunchKernelInternal().
  LOCK(ApiMtx);
  CHIPInitialize();

  // TODO: Process flags (hipExtAnyOrderLaunch).

  // Check local sizes divide grids.
  if (GlobalWorkSizeX % LocalWorkSizeX != 0 ||
      GlobalWorkSizeY % LocalWorkSizeY != 0 ||
      GlobalWorkSizeZ % LocalWorkSizeZ != 0)
    RETURN(hipErrorInvalidValue);

  auto GridBlocksX = GlobalWorkSizeX / LocalWorkSizeX;
  auto GridBlocksY = GlobalWorkSizeY / LocalWorkSizeY;
  auto GridBlocksZ = GlobalWorkSizeZ / LocalWorkSizeZ;

  hipError_t Result = hipSuccess;

  if (StartEvent)
    Result = hipEventRecordInternal(StartEvent, Stream);
  if (Result != hipSuccess)
    RETURN(Result);

  Result = hipModuleLaunchKernelInternal(
      Kernel, GridBlocksX, GridBlocksY, GridBlocksZ, LocalWorkSizeX,
      LocalWorkSizeY, LocalWorkSizeZ, SharedMemBytes, Stream, KernelParams,
      Extra);
  if (Result != hipSuccess)
    RETURN(Result);

  if (StopEvent)
    Result = hipEventRecordInternal(StopEvent, Stream);

  RETURN(Result);
  CHIP_CATCH
}

//*****************************************************************************
//*****************************************************************************
//*****************************************************************************

hipError_t hipLaunchByPtr(const void *HostFunction) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(HostFunction);

  logTrace("hipLaunchByPtr");
  Backend->getActiveDevice()->prepareDeviceVariables(HostPtr(HostFunction));
  chipstar::ExecItem *ExecItem = ChipExecStack.top();
  ChipExecStack.pop();

  auto ChipQueue = ExecItem->getQueue();
  if (!ChipQueue) {
    std::string Msg =
        "Tried to launch chipstar::ExecItem but its queue is null";
    CHIPERR_LOG_AND_THROW(Msg, hipErrorLaunchFailure);
  }

  auto *ChipDev = ChipQueue->getDevice();
  auto *ChipKernel = ChipDev->findKernel(HostPtr(HostFunction));
  ExecItem->setKernel(ChipKernel);

  ChipQueue->launch(ExecItem);
  handleAbortRequest(*ChipQueue, *ChipKernel->getModule());
  delete ExecItem;

  return hipSuccess;
  CHIP_CATCH
}

hipError_t hipConfigureCall(dim3 GridDim, dim3 BlockDim, size_t SharedMem,
                            hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto ChipQueue = Backend->findQueue(static_cast<chipstar::Queue *>(Stream));
  logDebug("hipConfigureCall()");
  RETURN(Backend->configureCall(GridDim, BlockDim, SharedMem, ChipQueue));
  RETURN(hipSuccess);
  CHIP_CATCH
}

// Reference of HIP entity registration, generated by Clang, presented
// in pseudo C++ which was derived from LLVM bitcode:
//
//   static void **Handle = nullptr;
//
//   static void __attribute__((constructor)) __hip_module_ctor() {
//     if (!Handle)
//       Handle = __hipRegisterFatBinary(...);
//     __hip_register_globals(Handle);
//     atexit(__hip_module_dtor);
//   }
//
//   static void __hip_register_globals(void **Handle) {
//     // One for each __global__ definition.
//     __hipRegisterFunction(Handle, ...);
//     ...
//     // One for each __device__ and __constant__ variable in the module.
//     __hipRegisterVar(Handle, ...);
//     ...
//     // And possibly more registrations of other entities (legacy
//     // textures, surfaces, managed variables, etc.)
//   }
//
//   static void __hip_module_dtor(void **Handle) {
//     if (Handle) {
//       __hipUnregisterFatBinary(Handle);
//       Handle = nullptr;
//     }
//   }

extern "C" void **__hipRegisterFatBinary(const void *Data) {
  CHIP_TRY
  // Increment before calling potentially exception throwing functions.
  CHIPNumRegisteredFatBinaries++;

  logDebug("__hipRegisterFatBinary");

  // NOTE: CHIP backend initialization is undesired here. This is done
  //       for avoiding start-up lag and other unexpected issues that
  //       may come from the backend before a client makes any HIP API
  //       function call.

  // FIXME: There are segfaults that occur sometimes at program exit
  //        in some cases (e.g. in Unit_hipStreamPerThread_DeviceReset_1 test
  //        case) and they go away if we have the CHIP runtime initialized
  //        early. Should find the causes, fix them and then and then remove the
  //        CHIPInitialize() call.
  LOCK(ApiMtx);
  // Attempt backend initialization at most once across all fat-binary
  // registrations, and tolerate a missing device. This lets test discovery
  // (e.g. Catch2 --list-tests) run on machines without a GPU. Without the
  // guard, a no-device failure (which now throws rather than aborts) would be
  // retried for every registered module -- one per kernel TU -- because
  // std::call_once does not latch when its callable throws, hanging startup.
  static bool BackendInitTried = false;
  if (!BackendInitTried) {
    BackendInitTried = true;
    try { CHIPInitialize(); } catch (...) {}
  }

  const __CudaFatBinaryWrapper *Wrapper =
      reinterpret_cast<const __CudaFatBinaryWrapper *>(Data);
  if (Wrapper->magic != __hipFatMAGIC2 || Wrapper->version != 1) {
    CHIPERR_LOG_AND_THROW("The given object is not hipFatBinary",
                          hipErrorInitializationError);
  }

  if (Backend) {
    std::string DevName = Backend->getActiveDevice()->getName();
    getSPVRegister().PreventNameDemangling =
        (DevName.find("PowerVR") != std::string::npos);
  }

  std::string ErrorMsg;
  auto SPIRVModuleSpan = extractSPIRVModule(Wrapper->binary, ErrorMsg);
  if (SPIRVModuleSpan.empty())
    CHIPERR_LOG_AND_THROW(ErrorMsg, hipErrorInitializationError);

  SPVRegister::Handle ModHandle =
      getSPVRegister().registerSource(SPIRVModuleSpan);

  if (!ChipEnvVars.getLazyJit() && Backend) {
    logDebug("Lazy JIT disabled, compiling module now");
    const SPVModule *SMod = getSPVRegister().getSource(ModHandle);
    // Keep registering; the build error is replayed at launch.
    try {
      Backend->getActiveDevice()->getOrCreateModule(*SMod);
    } catch (CHIPError &Err) {
      logWarn("Eager module build failed: {}", Err.getErrStr());
    }
  }

  logDebug("Registered SPIR-V module {}, source-binary={}",
           static_cast<const void *>(ModHandle.Module),
           static_cast<const void *>(SPIRVModuleSpan.data()));
  return (void **)ModHandle.Module;

  CHIP_CATCH_NO_RETURN
  return nullptr;
}

extern "C" void __hipUnregisterFatBinary(void *Data) {
  // With current Clang codegen this method is not called with nullptr.
  assert(Data && "__hipUnregisterFatBinary called with nullptr!");

  CHIP_TRY

  // Decrement before calling potentially exception throwing functions.
  auto NumBins = CHIPNumRegisteredFatBinaries.fetch_sub(1);
  assert(NumBins && "Underflow!");

  logDebug("Unregister module: {}", Data);
  SPVRegister::Handle ModHandle{Data};
  getSPVRegister().unregisterSource(ModHandle);

  logDebug("Modules left: {}", NumBins - 1);

  if (Backend && NumBins == 1)
    CHIPUninitialize();

  CHIP_CATCH_NO_RETURN
}

extern "C" void __hipRegisterFunction(void **Data, const void *HostFunction,
                                      char *DeviceFunction,
                                      const char *FuncDeviceName,
                                      unsigned int ThreadLimit, void *Tid,
                                      void *Bid, dim3 *BlockDim, dim3 *GridDim,
                                      int *WSize) {
  if (!Data) // May happen if the fatbin registration failed.
    return;

  CHIP_TRY
  // NOTE: CHIP backend initialization is undesired here. See the
  //       rationale in __hipRegisterFatBinary().

  logDebug("chipstar::Module {}: register function ({}) {}",
           static_cast<const void *>(Data),
           static_cast<const void *>(HostFunction), FuncDeviceName);
  SPVRegister::Handle ModHandle{reinterpret_cast<void *>(Data)};
  getSPVRegister().bindFunction(ModHandle, HostPtr(HostFunction),
                                FuncDeviceName);
  CHIP_CATCH_NO_RETURN
}

hipError_t hipSetupArgument(const void *Arg, size_t Size, size_t Offset) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  // Development focus has been on the new HIP launch API so this path
  // is likely bitrotted.
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

extern "C" void
__hipRegisterVar(void **Data,
                 void *Var,        // The shadow variable in host code
                 char *HostName,   // Variable name in host code
                 char *DeviceName, // Variable name in device code
                 int Ext,          // Whether this variable is external
                 int Size,         // Size of the variable
                 int Constant,     // Whether this variable is constant
                 int Global        // Unknown, always 0
) {
  assert(Ext == 0);    // Device code should be fully linked so no
                       // external variables.
  assert(Global == 0); // HIP-Clang fixes this to zero.
  assert(std::string(HostName) == std::string(DeviceName));

  if (!Data) // May happen if the fatbin registration failed.
    return;

  CHIP_TRY
  // NOTE: CHIP backend initialization is undesired here. See the
  //       rationale in __hipRegisterFatBinary().

  logDebug("chipstar::Module {}: Register variable ({}) size={}, name={}",
           (void *)Data, (void *)Var, Size, DeviceName);

  SPVRegister::Handle ModHandle{reinterpret_cast<void *>(Data)};
  getSPVRegister().bindVariable(ModHandle, HostPtr(Var), DeviceName, Size);

  CHIP_CATCH_NO_RETURN
}

extern "C" void __hipRegisterTexture(
    void **fatCubinHandle,
    const struct textureReference *hostVar, // shadow variable in host code
    const void **deviceAddress,             // actually variable name
    const char *deviceName,                 // variable name, same as ^^
    int TextureType,                        // 1D/2D/3D
    int Normalized,                         //
    int Extern) {
  // Not implemented - just the symbol is exposed for Clang in HIP
  // compilation which expects this when using the new offload driver.
  assert(!"Unsupported legacy texture reference!");
}

extern "C" void __hipRegisterManagedVar(void **, char *, char *, const char *,
                                        size_t, unsigned) {
  // Not implemented - same reason as in the above.
  assert(!"Unsupported managed variable!");
}

extern "C" void __hipRegisterSurface(void **, const struct surfaceReference *,
                                     const void **, const char *, int, int) {
  // Not implemented - same reason as in the above.
  assert(!"Unsupported surface object!");
}

hipError_t hipGetSymbolAddress(void **DevPtr, const void *Symbol) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(DevPtr, Symbol);

  Backend->getActiveDevice()->prepareDeviceVariables(HostPtr(Symbol));
  chipstar::DeviceVar *Var = Backend->getActiveDevice()->getGlobalVar(Symbol);
  ERROR_IF(!Var, hipErrorInvalidSymbol);
  *DevPtr = Var->getDevAddr();
  assert(*DevPtr);
  RETURN(hipSuccess);

  CHIP_CATCH
}

hipError_t hipIpcOpenEventHandle(hipEvent_t *Event,
                                 hipIpcEventHandle_t Handle) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Event);
  chipstar::Event *ChipEvent =
      Backend->openIpcEvent(Backend->getActiveContext(), Handle);
  ChipEvent->setUserEvent(true);
  *Event = ChipEvent;
  RETURN(hipSuccess);
  CHIP_CATCH
}
hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t *Handle, hipEvent_t Event) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(Handle, Event);
  auto *ChipEvent = static_cast<chipstar::Event *>(Event);
  if (!ChipEvent->getFlags().isInterprocess())
    RETURN(hipErrorInvalidConfiguration);
  ChipEvent->getIpcHandle(Handle);
  RETURN(hipSuccess);
  CHIP_CATCH
}

/// Largest block the kernel, the device and the caller's limit all accept.
static int maxFeasibleBlockSize(const hipDeviceProp_t &Props,
                                const hipFuncAttributes &Attr,
                                int BlockSizeLimit) {
  int MaxBlock = std::min(Attr.maxThreadsPerBlock, Props.maxThreadsPerBlock);
  if (BlockSizeLimit > 0)
    MaxBlock = std::min(MaxBlock, BlockSizeLimit);
  return MaxBlock;
}

/// Blocks of \p BlockSize that fit one multiprocessor's threads and memory.
static hipError_t occupancyMaxActiveBlocksPerMP(int *NumBlocks,
                                                chipstar::Kernel *Kernel,
                                                int BlockSize,
                                                size_t DynSharedMemPerBlk) {
  NULLCHECK(NumBlocks, Kernel);
  if (BlockSize <= 0)
    RETURN(hipErrorInvalidValue);

  hipDeviceProp_t Props = Backend->getActiveDevice()->getDeviceProps();
  hipFuncAttributes Attr{};
  hipError_t Err = Kernel->getAttributes(&Attr);
  if (Err != hipSuccess)
    RETURN(Err);

  size_t ShmemPerMP = Props.maxSharedMemoryPerMultiProcessor;
  *NumBlocks = 0;
  if (BlockSize > std::min(Attr.maxThreadsPerBlock, Props.maxThreadsPerBlock) ||
      Attr.sharedSizeBytes > ShmemPerMP ||
      DynSharedMemPerBlk > ShmemPerMP - Attr.sharedSizeBytes)
    RETURN(hipSuccess);

  size_t ShmemPerBlock = Attr.sharedSizeBytes + DynSharedMemPerBlk;
  int Limit = Props.maxThreadsPerMultiProcessor / BlockSize;
  if (ShmemPerBlock)
    Limit = std::min<size_t>(Limit, ShmemPerMP / ShmemPerBlock);

  *NumBlocks = Limit;
  RETURN(hipSuccess);
}

/// The feasible or warp-aligned block that keeps the most threads resident.
static hipError_t occupancyMaxPotentialBlockSize(int *GridSize, int *BlockSize,
                                                 chipstar::Kernel *Kernel,
                                                 size_t DynSharedMemPerBlk,
                                                 int BlockSizeLimit) {
  NULLCHECK(GridSize, BlockSize, Kernel);

  hipDeviceProp_t Props = Backend->getActiveDevice()->getDeviceProps();
  hipFuncAttributes Attr{};
  hipError_t Err = Kernel->getAttributes(&Attr);
  if (Err != hipSuccess)
    RETURN(Err);

  int BestBlock = 0, BestBlocks = 0, Warp = std::max(Props.warpSize, 1);
  for (int Block = maxFeasibleBlockSize(Props, Attr, BlockSizeLimit); Block > 0;
       Block = (Block - 1) / Warp * Warp) {
    int Blocks = 0;
    Err = occupancyMaxActiveBlocksPerMP(&Blocks, Kernel, Block,
                                        DynSharedMemPerBlk);
    if (Err != hipSuccess)
      RETURN(Err);
    if (Block * Blocks > BestBlock * BestBlocks) {
      BestBlock = Block;
      BestBlocks = Blocks;
    }
  }
  if (BestBlocks == 0)
    RETURN(hipErrorInvalidValue);

  *BlockSize = BestBlock;
  *GridSize = std::max(Props.multiProcessorCount, 1) * BestBlocks;
  RETURN(hipSuccess);
}

/// chipStar never overrides caching, so DisableCachingOverride is a no-op.
static bool isKnownOccupancyFlags(unsigned int Flags) {
  return Flags == hipOccupancyDefault ||
         Flags == hipOccupancyDisableCachingOverride;
}

hipError_t hipModuleOccupancyMaxPotentialBlockSize(int *GridSize,
                                                   int *BlockSize,
                                                   hipFunction_t Func,
                                                   size_t DynSharedMemPerBlk,
                                                   int BlockSizeLimit) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(occupancyMaxPotentialBlockSize(GridSize, BlockSize,
                                        static_cast<chipstar::Kernel *>(Func),
                                        DynSharedMemPerBlk, BlockSizeLimit));
  CHIP_CATCH
}

hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
    int *GridSize, int *BlockSize, hipFunction_t Func,
    size_t DynSharedMemPerBlk, int BlockSizeLimit, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!isKnownOccupancyFlags(Flags))
    RETURN(hipErrorInvalidValue);
  RETURN(occupancyMaxPotentialBlockSize(GridSize, BlockSize,
                                        static_cast<chipstar::Kernel *>(Func),
                                        DynSharedMemPerBlk, BlockSizeLimit));
  CHIP_CATCH
}

hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
    int *NumBlocks, hipFunction_t Func, int BlockSize,
    size_t DynSharedMemPerBlk) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  RETURN(occupancyMaxActiveBlocksPerMP(NumBlocks,
                                       static_cast<chipstar::Kernel *>(Func),
                                       BlockSize, DynSharedMemPerBlk));
  CHIP_CATCH
}

hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *NumBlocks, hipFunction_t Func, int BlockSize,
    size_t DynSharedMemPerBlk, unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!isKnownOccupancyFlags(Flags))
    RETURN(hipErrorInvalidValue);
  RETURN(occupancyMaxActiveBlocksPerMP(NumBlocks,
                                       static_cast<chipstar::Kernel *>(Func),
                                       BlockSize, DynSharedMemPerBlk));
  CHIP_CATCH
}

hipError_t
hipOccupancyMaxActiveBlocksPerMultiprocessor(int *NumBlocks, const void *Func,
                                             int BlockSize,
                                             size_t DynSharedMemPerBlk) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  chipstar::Kernel *Kernel =
      Backend->getActiveDevice()->findKernel(HostPtr(Func));
  if (!Kernel)
    RETURN(hipErrorInvalidDeviceFunction);
  RETURN(occupancyMaxActiveBlocksPerMP(NumBlocks, Kernel, BlockSize,
                                       DynSharedMemPerBlk));
  CHIP_CATCH
}

hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *NumBlocks, const void *Func, int BlockSize, size_t DynSharedMemPerBlk,
    unsigned int Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!isKnownOccupancyFlags(Flags))
    RETURN(hipErrorInvalidValue);
  chipstar::Kernel *Kernel =
      Backend->getActiveDevice()->findKernel(HostPtr(Func));
  if (!Kernel)
    RETURN(hipErrorInvalidDeviceFunction);
  RETURN(occupancyMaxActiveBlocksPerMP(NumBlocks, Kernel, BlockSize,
                                       DynSharedMemPerBlk));
  CHIP_CATCH
}

hipError_t hipOccupancyMaxPotentialBlockSize(int *GridSize, int *BlockSize,
                                             const void *Func,
                                             size_t DynSharedMemPerBlk,
                                             int BlockSizeLimit) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  chipstar::Kernel *Kernel =
      Backend->getActiveDevice()->findKernel(HostPtr(Func));
  if (!Kernel)
    RETURN(hipErrorInvalidDeviceFunction);
  RETURN(occupancyMaxPotentialBlockSize(GridSize, BlockSize, Kernel,
                                        DynSharedMemPerBlk, BlockSizeLimit));
  CHIP_CATCH
}

hipError_t hipGetDeviceFlags(unsigned int *Flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (!Flags)
    RETURN(hipErrorInvalidValue);

  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

/************************************************************
 ************************************************************
 ************************************************************/

hipError_t hipMemcpy_spt(void *dst, const void *src, size_t sizeBytes,
                         hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  hipError_t Res =
      hipMemcpyAsyncInternal(dst, src, sizeBytes, kind, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpyToSymbol_spt(const void *symbol, const void *src,
                                 size_t sizeBytes, size_t offset,
                                 hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  hipError_t Res = hipMemcpyToSymbolAsyncInternal(
      symbol, src, sizeBytes, offset, kind, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpyFromSymbol_spt(void *dst, const void *symbol,
                                   size_t sizeBytes, size_t offset,
                                   hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  hipError_t Res = hipMemcpyFromSymbolAsyncInternal(
      dst, symbol, sizeBytes, offset, kind, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpy2D_spt(void *dst, size_t dpitch, const void *src,
                           size_t spitch, size_t width, size_t height,
                           hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  hipError_t Res = hipMemcpy2DAsyncInternal(dst, dpitch, src, spitch, width,
                                            height, kind, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpy2DToArray_spt(hipArray *dst, size_t wOffset, size_t hOffset,
                                  const void *src, size_t spitch, size_t width,
                                  size_t height, hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(src);
  hipError_t Res =
      hipMemcpy2DToArrayAsyncInternal(dst, wOffset, hOffset, src, spitch, width,
                                      height, kind, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpy2DFromArray_spt(void *dst, size_t dpitch,
                                    hipArray_const_t src, size_t wOffset,
                                    size_t hOffset, size_t width, size_t height,
                                    hipMemcpyKind kind) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(dst);
  hipError_t Res = hipMemcpy2DFromArrayAsyncInternal(dst, dpitch, src, wOffset,
                                                     hOffset, width, height,
                                                     kind, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpy3D_spt(const struct hipMemcpy3DParms *p) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(p);
  hipError_t Res = hipMemcpy3DAsyncInternal(p, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemset_spt(void *dst, int value, size_t sizeBytes) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(dst);
  hipError_t Res =
      hipMemsetAsyncInternal(dst, value, sizeBytes, hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemset2D_spt(void *dst, size_t pitch, int value, size_t width,
                           size_t height) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(dst);
  hipError_t Res = hipMemset2DAsyncInternal(dst, pitch, value, width, height,
                                            hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemset3D_spt(hipPitchedPtr pitchedDevPtr, int value,
                           hipExtent extent) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(pitchedDevPtr.ptr);
  hipError_t Res = hipMemset3DAsyncInternal(pitchedDevPtr, value, extent,
                                            hipStreamPerThread);
  if (hipSuccess != Res)
    RETURN(Res);
  RETURN(hipStreamSynchronizeInternal(hipStreamPerThread));
  CHIP_CATCH
}

hipError_t hipMemcpyAsync_spt(void *dst, const void *src, size_t sizeBytes,
                              hipMemcpyKind kind, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipMemcpyAsyncInternal(dst, src, sizeBytes, kind, Queue));
  CHIP_CATCH
}

hipError_t hipStreamQuery_spt(hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipStreamQueryInternal(Queue));
  CHIP_CATCH
}

hipError_t hipStreamSynchronize_spt(hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipStreamSynchronizeInternal(Queue));
  CHIP_CATCH
}

hipError_t hipStreamGetPriority_spt(hipStream_t stream, int *priority) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipStreamGetPriorityInternal(Queue, priority));
  CHIP_CATCH
}

hipError_t hipStreamWaitEvent_spt(hipStream_t stream, hipEvent_t event,
                                  unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipStreamWaitEventInternal(Queue, event, flags));
  CHIP_CATCH
}

hipError_t hipEventRecord_spt(hipEvent_t Event, hipStream_t Stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  if (!Event)
    RETURN(hipErrorInvalidResourceHandle);
  auto Queue = Stream ? Stream : hipStreamPerThread;
  RETURN(hipEventRecordInternal(Event, Queue));
  CHIP_CATCH
}

hipError_t hipStreamGetFlags_spt(hipStream_t stream, unsigned int *flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(flags);
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipStreamGetFlagsInternal(Queue, flags));
  CHIP_CATCH
}

hipError_t hipLaunchCooperativeKernel_spt(const void *f, dim3 gridDim,
                                          dim3 blockDim, void **kernelParams,
                                          uint32_t sharedMemBytes,
                                          hipStream_t hStream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipModuleLaunchCooperativeKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, hipStream_t stream,
    void **kernelParams) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipModuleLaunchCooperativeKernelMultiDevice(
    hipFunctionLaunchParams *launchParamsList, unsigned int numDevices,
    unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipLaunchCooperativeKernel(const void *f, dim3 gridDim,
                                      dim3 blockDimX, void **kernelParams,
                                      unsigned int sharedMemBytes,
                                      hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t
hipLaunchCooperativeKernelMultiDevice(hipLaunchParams *launchParamsList,
                                      int numDevices, unsigned int flags) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipLaunchKernel_spt(const void *function_address, dim3 numBlocks,
                               dim3 dimBlocks, void **args,
                               size_t sharedMemBytes, hipStream_t stream) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  NULLCHECK(function_address);
  auto Queue = stream ? stream : hipStreamPerThread;
  RETURN(hipLaunchKernelInternal(function_address, numBlocks, dimBlocks, args,
                                 sharedMemBytes, Queue));
  CHIP_CATCH
}

/************************************************************
 ************************************************************
 ************************************************************/

// returning a hipError_t from these API is problematic, because icpx is used
// as compiler for sycl and the use of hipError_t mandates inclusion
// of hip/hip_runtime.h which is not compatible which icpx

/**
 * @brief Return native handles to the chipStar backend objects. This function
 * is meant to be called twice:
 * 1. First call to get the NumHandles. All other arguments must be null.
 * 2. Use the NumHandles to allocate the NativeHandles array and call the
 * function again to get the handles. NumHandles must be null;
 *
 * Example:
 *
 * int numItems;
 * auto Error = hipGetBackendNativeHandles(0, 0, &numItems);
 * assert(Error == hipSuccess);
 * uintptr_t nativeHandlers[numItems];
 * auto Error = hipGetBackendNativeHandles((uintptr_t)stream, nativeHandlers,
 * 0); assert(Error == hipSuccess);
 * @param Stream
 * @param NativeEvent This pointer must be allocated to the size of at least
 * NumHandles, and gets
 * @param NumHandles This pointer gets set to the required array size for
 * NativeHandles
 * @return int/hipError_t success or failure
 */
int hipGetBackendNativeHandles(uintptr_t Stream, uintptr_t *NativeHandles,
                               int *NumHandles) {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  logDebug("hipGetBackendNativeHandles");

  // Check the arugments
  if (NativeHandles == 0 && NumHandles == 0) {
    logError("hipGetBackendNativeHandles: both NativeHandles and NumHandles "
             "are null");
    return hipErrorInvalidValue;
  } else if (NativeHandles && NumHandles) {
    logError("hipGetBackendNativeHandles: both NativeHandles and NumHandles "
             "are not null");
    return hipErrorInvalidValue;
  }

  auto ChipQueue =
      Backend->findQueue(reinterpret_cast<chipstar::Queue *>(Stream));
  RETURN(ChipQueue->getBackendHandles(NativeHandles, NumHandles));
  CHIP_CATCH
}

int hipInitFromNativeHandles(const uintptr_t *NativeHandles, int NumHandles) {
  CHIP_TRY
  logDebug("hipInitFromNativeHandles");
  RETURN(CHIPReinitialize(NativeHandles, NumHandles));
  CHIP_CATCH
}

void *hipGetNativeEventFromHipEvent(void *HipEvent) {
  logDebug("hipGetNativeEventFromHipEvent");
  void *E = nullptr;
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (HipEvent == NULL)
    return NULL;

  E = Backend->getNativeEvent((hipEvent_t)HipEvent);
  CHIP_CATCH_NO_RETURN
  return E;
}

void *hipGetHipEventFromNativeEvent(void *NativeEvent) {
  logDebug("hipGetHipEventFromNativeEvent");
  hipEvent_t E = nullptr;
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();

  if (NativeEvent == NULL)
    return NULL;

  E = Backend->getHipEvent(NativeEvent);
  CHIP_CATCH_NO_RETURN
  return E;
}

hipError_t hipProfilerStart() {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

hipError_t hipProfilerStop() {
  CHIP_TRY
  LOCK(ApiMtx);
  CHIPInitialize();
  UNIMPLEMENTED(hipErrorNotSupported);
  CHIP_CATCH
}

#endif
