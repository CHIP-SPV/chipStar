#include <cuda_runtime.h>

static_assert(cudaStreamCaptureModeGlobal == 0, "");
static_assert(cudaGraphExecUpdateErrorTopologyChanged == 2, "");
static_assert(cudaGraphInstantiateFlagUseNodePriority == 8, "");
static_assert(cudaEventRecordExternal == 1 && cudaEventWaitExternal == 1, "");
static_assert(cudaEventRecordDefault == 0 && cudaEventWaitDefault == 0, "");

cudaError_t use(cudaStream_t S, cudaEvent_t E) {
  enum cudaStreamCaptureMode M1 = cudaStreamCaptureModeThreadLocal;
  cudaStreamCaptureMode M2 = cudaStreamCaptureModeRelaxed;
  cudaGraph_t G;
  cudaGraphExec_t X;
  cudaGraphExecUpdateResultInfo Info;
  cudaGraphNode_t N;
  cudaStreamBeginCapture(S, M1);
  cudaStreamBeginCapture(S, M2);
  cudaEventRecordWithFlags(E, S, cudaEventRecordExternal);
  cudaEventRecordWithFlags(E);
  cudaStreamWaitEvent(S, E, cudaEventWaitExternal);
  cudaStreamEndCapture(S, &G);
  cudaGraphInstantiate(&X, G);
  cudaGraphInstantiate(&X, G, cudaGraphInstantiateFlagUseNodePriority);
  cudaError_t Err = cudaGraphExecUpdate(X, G, &Info);
  enum cudaGraphExecUpdateResult R = Info.result;
  N = Info.errorNode;
  N = Info.errorFromNode;
  if (R == cudaGraphExecUpdateSuccess || R == cudaGraphExecUpdateError ||
      R == cudaGraphExecUpdateErrorNodeTypeChanged ||
      R == cudaGraphExecUpdateErrorFunctionChanged ||
      R == cudaGraphExecUpdateErrorParametersChanged ||
      R == cudaGraphExecUpdateErrorNotSupported ||
      R == cudaGraphExecUpdateErrorUnsupportedFunctionChange)
    (void)N;
  cudaGraphLaunch(X, S);
  cudaGraphExecDestroy(X);
  cudaGraphDestroy(G);
  return Err;
}
