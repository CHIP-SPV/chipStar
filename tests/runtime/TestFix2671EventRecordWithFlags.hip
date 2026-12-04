// hipEventRecordWithFlags: rejects unknown flags, records normally outside a
// capture, and with hipEventRecordExternal adds an event record node during
// capture (hipEventRecordDefault adds none).
#include <hip/hip_runtime.h>
#include <iostream>

__global__ void setVal(int *Dst, int Val) { Dst[0] = Val; }

#define CHECK(Call)                                                            \
  do {                                                                         \
    hipError_t Err = (Call);                                                   \
    if (Err != hipSuccess) {                                                   \
      std::cout << "FAIL: " #Call " -> " << hipGetErrorString(Err) << "\n";    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define EXPECT(Cond, Code)                                                     \
  do {                                                                         \
    if (!(Cond)) {                                                             \
      std::cout << "FAIL: " #Cond "\n";                                        \
      return Code;                                                             \
    }                                                                          \
  } while (0)

static size_t countNodes(hipGraph_t G, hipGraphNodeType Type,
                         hipGraphNode_t *Found) {
  size_t N = 0;
  if (hipGraphGetNodes(G, nullptr, &N) != hipSuccess)
    return ~size_t(0);
  hipGraphNode_t Nodes[8];
  if (N > 8 || hipGraphGetNodes(G, Nodes, &N) != hipSuccess)
    return ~size_t(0);
  size_t Count = 0;
  for (size_t I = 0; I < N; ++I) {
    hipGraphNodeType T;
    if (hipGraphNodeGetType(Nodes[I], &T) != hipSuccess)
      return ~size_t(0);
    if (T == Type) {
      ++Count;
      if (Found)
        *Found = Nodes[I];
    }
  }
  return Count;
}

int main() {
  hipStream_t S, S2, SC;
  hipEvent_t Ev, Ext;
  CHECK(hipStreamCreate(&S));
  CHECK(hipStreamCreate(&S2));
  CHECK(hipStreamCreate(&SC));
  CHECK(hipEventCreate(&Ev));
  CHECK(hipEventCreate(&Ext));
  int *Dev;
  CHECK(hipMalloc(&Dev, sizeof(int)));
  CHECK(hipMemset(Dev, 0, sizeof(int)));
  CHECK(hipDeviceSynchronize());

  // a. Invalid flag.
  EXPECT(hipEventRecordWithFlags(Ev, S, 0x2) == hipErrorInvalidValue, 2);
  (void)hipGetLastError(); // clear the expected error

  // b. Default record outside a capture.
  setVal<<<1, 1, 0, S>>>(Dev, 7);
  CHECK(hipGetLastError());
  CHECK(hipEventRecordWithFlags(Ev, S, hipEventRecordDefault));
  CHECK(hipEventSynchronize(Ev));
  float Ms;
  CHECK(hipEventElapsedTime(&Ms, Ev, Ev)); // fails if never recorded
  int Host = 0;
  CHECK(hipMemcpy(&Host, Dev, sizeof(int), hipMemcpyDeviceToHost));
  EXPECT(Host == 7, 3);
  CHECK(hipMemset(Dev, 0, sizeof(int)));
  CHECK(hipDeviceSynchronize());

  // c. Node counts during capture.
  hipGraph_t Graph;
  CHECK(hipStreamBeginCapture(S, hipStreamCaptureModeGlobal));
  setVal<<<1, 1, 0, S>>>(Dev, 9);
  CHECK(hipGetLastError());
  CHECK(hipEventRecordWithFlags(Ev, S, hipEventRecordDefault));
  CHECK(hipEventRecordWithFlags(Ext, S, hipEventRecordExternal));
  CHECK(hipStreamEndCapture(S, &Graph));
  size_t NumNodes = 0;
  CHECK(hipGraphGetNodes(Graph, nullptr, &NumNodes));
  EXPECT(NumNodes == 2, 4);
  hipGraphNode_t RecNode = nullptr;
  EXPECT(countNodes(Graph, hipGraphNodeTypeEventRecord, &RecNode) == 1, 5);
  hipEvent_t NodeEv = nullptr;
  CHECK(hipGraphEventRecordNodeGetEvent(RecNode, &NodeEv));
  EXPECT(NodeEv == Ext, 6);

  // d. The graph records the event after the kernel.
  hipGraphExec_t Exec;
  CHECK(hipGraphInstantiate(&Exec, Graph, nullptr, nullptr, 0));
  EXPECT(hipEventElapsedTime(&Ms, Ext, Ext) == hipErrorInvalidHandle, 11);
  (void)hipGetLastError(); // clear the expected error
  CHECK(hipGraphLaunch(Exec, S));
  CHECK(hipStreamWaitEvent(S2, Ext, 0));
  Host = 0;
  CHECK(hipMemcpyAsync(&Host, Dev, sizeof(int), hipMemcpyDeviceToHost, S2));
  CHECK(hipStreamSynchronize(S2));
  EXPECT(Host == 9, 7);
  CHECK(hipStreamSynchronize(S));
  CHECK(hipEventElapsedTime(&Ms, Ext, Ext));
  CHECK(hipGraphExecDestroy(Exec));
  CHECK(hipGraphDestroy(Graph));

  // e. Event reuse: the latest capturing record owns the event.
  hipGraph_t GraphA, GraphB;
  CHECK(hipStreamBeginCapture(S, hipStreamCaptureModeGlobal));
  CHECK(hipEventRecordWithFlags(Ev, S, hipEventRecordDefault));
  CHECK(hipStreamBeginCapture(S2, hipStreamCaptureModeGlobal));
  CHECK(hipEventRecordWithFlags(Ev, S2, hipEventRecordExternal));
  CHECK(hipStreamWaitEvent(SC, Ev, 0));
  setVal<<<1, 1, 0, SC>>>(Dev, 5);
  CHECK(hipGetLastError());
  hipEvent_t Join;
  CHECK(hipEventCreate(&Join));
  CHECK(hipEventRecord(Join, SC));
  CHECK(hipStreamWaitEvent(S2, Join, 0));
  CHECK(hipStreamEndCapture(S2, &GraphB));
  CHECK(hipStreamEndCapture(S, &GraphA));
  EXPECT(countNodes(GraphB, hipGraphNodeTypeKernel, nullptr) == 1, 9);
  EXPECT(countNodes(GraphA, hipGraphNodeTypeKernel, nullptr) == 0, 10);
  CHECK(hipGraphDestroy(GraphA));
  CHECK(hipGraphDestroy(GraphB));

  // f. Fork, external record on the fork, default wait joins it back.
  hipGraph_t GraphF;
  hipGraphExec_t ExecF;
  CHECK(hipStreamBeginCapture(S, hipStreamCaptureModeGlobal));
  CHECK(hipEventRecord(Ev, S));
  CHECK(hipStreamWaitEvent(S2, Ev, 0));
  setVal<<<1, 1, 0, S2>>>(Dev, 1);
  CHECK(hipGetLastError());
  CHECK(hipEventRecordWithFlags(Join, S2, hipEventRecordExternal));
  CHECK(hipStreamWaitEvent(S, Join, 0));
  setVal<<<1, 1, 0, S>>>(Dev, 2);
  CHECK(hipGetLastError());
  CHECK(hipStreamEndCapture(S, &GraphF));
  CHECK(hipGraphInstantiate(&ExecF, GraphF, nullptr, nullptr, 0));
  CHECK(hipGraphLaunch(ExecF, S));
  CHECK(hipStreamSynchronize(S));
  Host = 0;
  CHECK(hipMemcpy(&Host, Dev, sizeof(int), hipMemcpyDeviceToHost));
  EXPECT(Host == 2, 12);
  CHECK(hipGraphExecDestroy(ExecF));
  CHECK(hipGraphDestroy(GraphF));

  CHECK(hipEventDestroy(Join));
  CHECK(hipEventDestroy(Ext));
  CHECK(hipEventDestroy(Ev));
  CHECK(hipFree(Dev));
  CHECK(hipStreamDestroy(S));
  CHECK(hipStreamDestroy(S2));
  CHECK(hipStreamDestroy(SC));
  std::cout << "PASSED\n";
  return 0;
}
