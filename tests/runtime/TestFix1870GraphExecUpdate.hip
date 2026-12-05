// Reproduces https://github.com/CHIP-SPV/chipStar/issues/1870:
// hipGraphExecUpdate fails for every non empty graph, may leave the executable
// graph half updated, and hipGraphExecChildGraphNodeSetParams edits the
// original node instead of the executable graph's copy.
#include <hip/hip_runtime.h>
#include <iostream>

__global__ void writeKernel(int *Data, int Value) { *Data = Value; }
__device__ int Sym[1];

#define CHECK(Call)                                                            \
  do {                                                                         \
    hipError_t Err = (Call);                                                   \
    if (Err != hipSuccess) {                                                   \
      std::cout << "FAIL: " #Call " -> " << hipGetErrorString(Err) << "\n";    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define EXPECT(Cond)                                                           \
  do {                                                                         \
    if (!(Cond)) {                                                             \
      std::cout << "FAIL line " << __LINE__ << ": " #Cond "\n";                \
      return 2;                                                                \
    }                                                                          \
  } while (0)

static int *Dev; // Dev[0] memcpy, Dev[1] and Dev[2] kernels or memset.

static hipError_t addKernel(hipGraphNode_t *N, hipGraph_t G, int Slot,
                            int Value, hipGraphNode_t *Dep = nullptr) {
  int *Dst = Dev + Slot;
  void *Args[] = {&Dst, &Value};
  hipKernelNodeParams K = {};
  K.func = (void *)writeKernel;
  K.gridDim = dim3(1);
  K.blockDim = dim3(1);
  K.kernelParams = Args;
  return hipGraphAddKernelNode(N, G, Dep, Dep ? 1 : 0, &K);
}

static int checkAt(int Line, hipGraphExec_t Exec, int A, int B, int C) {
  CHECK(hipMemset(Dev, 0, 3 * sizeof(int)));
  CHECK(hipGraphLaunch(Exec, 0));
  CHECK(hipDeviceSynchronize());
  int Out[3];
  CHECK(hipMemcpy(Out, Dev, sizeof(Out), hipMemcpyDeviceToHost));
  if (Out[0] != A || Out[1] != B || Out[2] != C) {
    std::cout << "FAIL line " << Line << ": got " << Out[0] << " " << Out[1]
              << " " << Out[2] << ", want " << A << " " << B << " " << C
              << "\n";
    return 2;
  }
  return 0;
}
#define check(...) checkAt(__LINE__, __VA_ARGS__)

// Memcpy, kernel and memset nodes, with Memcpy -> Kernel as the only edge.
static int build(hipGraph_t *G, int *Host, int Value, int Fill,
                 hipGraphNode_t *N, bool OtherEdge, bool MemsetFirst) {
  hipMemsetParams S = {};
  S.dst = Dev + 2;
  S.elementSize = 1;
  S.width = sizeof(int);
  S.height = 1;
  S.value = Fill;
  CHECK(hipGraphCreate(G, 0));
  if (MemsetFirst)
    CHECK(hipGraphAddMemsetNode(&N[0], *G, nullptr, 0, &S));
  else
    CHECK(hipGraphAddMemcpyNode1D(&N[0], *G, nullptr, 0, Dev, Host, sizeof(int),
                                  hipMemcpyHostToDevice));
  CHECK(addKernel(&N[1], *G, 1, Value));
  CHECK(hipGraphAddMemsetNode(&N[2], *G, nullptr, 0, &S));
  CHECK(hipGraphAddDependencies(*G, &N[OtherEdge ? 1 : 0],
                                &N[OtherEdge ? 2 : 1], 1));
  return 0;
}

int main() {
  CHECK(hipMalloc(&Dev, 3 * sizeof(int)));
  int HostA = 1, HostB = 2;
  hipGraphNode_t NA[3], NB[3], NC[3], ND[3];
  hipGraph_t GA, GB, GC, GD;
  if (build(&GA, &HostA, 11, 0x05, NA, false, false) ||
      build(&GB, &HostB, 22, 0x06, NB, false, false) ||
      build(&GC, &HostB, 22, 0x06, NC, false, true) ||
      build(&GD, &HostB, 22, 0x06, ND, true, false))
    return 1;

  hipGraphExec_t Exec;
  CHECK(hipGraphInstantiate(&Exec, GA, nullptr, nullptr, 0));
  if (check(Exec, 1, 11, 0x05050505))
    return 3;

  // A type or topology mismatch fails as documented and changes nothing.
  hipGraphNode_t ErrNode = nullptr;
  hipGraphExecUpdateResult Res;
  EXPECT(hipGraphExecUpdate(Exec, GC, &ErrNode, &Res) ==
         hipErrorGraphExecUpdateFailure);
  EXPECT(Res == hipGraphExecUpdateErrorNodeTypeChanged && ErrNode == NC[0]);
  EXPECT(hipGraphExecUpdate(Exec, GD, &ErrNode, &Res) ==
         hipErrorGraphExecUpdateFailure);
  EXPECT(Res == hipGraphExecUpdateErrorTopologyChanged && ErrNode != nullptr);
  if (check(Exec, 1, 11, 0x05050505))
    return 4;

  // A graph of the same shape replaces the parameters of the executable graph,
  // and the original graph is unchanged.
  CHECK(hipGraphExecUpdate(Exec, GB, &ErrNode, &Res));
  EXPECT(Res == hipGraphExecUpdateSuccess && ErrNode == nullptr);
  if (check(Exec, 2, 22, 0x06060606))
    return 5;
  hipGraphExec_t ExecA;
  CHECK(hipGraphInstantiate(&ExecA, GA, nullptr, nullptr, 0));
  if (check(ExecA, 1, 11, 0x05050505))
    return 6;

  // Handles of the original graph still address the executable graph.
  CHECK(addKernel(&ErrNode, GB, 1, 33)); // Only to get kernel params.
  hipKernelNodeParams K;
  CHECK(hipGraphKernelNodeGetParams(ErrNode, &K));
  CHECK(hipGraphExecKernelNodeSetParams(Exec, NA[1], &K));
  if (check(Exec, 2, 33, 0x06060606))
    return 7;

  // Parent, with a memcpy and a child graph of two kernel nodes.
  hipGraph_t P1, P2, C1, C2;
  hipGraphNode_t M1, M2, CN1, CN2, Tmp;
  CHECK(hipGraphCreate(&P1, 0));
  CHECK(hipGraphCreate(&P2, 0));
  CHECK(hipGraphCreate(&C1, 0));
  CHECK(hipGraphCreate(&C2, 0));
  CHECK(addKernel(&Tmp, C1, 1, 11));
  CHECK(addKernel(&Tmp, C1, 2, 11));
  CHECK(addKernel(&Tmp, C2, 1, 22));
  CHECK(hipGraphAddMemcpyNode1D(&M1, P1, nullptr, 0, Dev, &HostA, sizeof(int),
                                hipMemcpyHostToDevice));
  CHECK(hipGraphAddMemcpyNode1D(&M2, P2, nullptr, 0, Dev, &HostB, sizeof(int),
                                hipMemcpyHostToDevice));
  CHECK(hipGraphAddChildGraphNode(&CN1, P1, nullptr, 0, C1));
  CHECK(hipGraphAddChildGraphNode(&CN2, P2, nullptr, 0, C2));
  // The child's second node depends on a node of the parent: P2 cannot be
  // copied, so the update must fail and leave the executable graph as it was.
  hipGraph_t Inner;
  CHECK(hipGraphChildGraphNodeGetGraph(CN2, &Inner));
  CHECK(addKernel(&Tmp, Inner, 2, 22, &M2));
  hipGraphExec_t PExec;
  CHECK(hipGraphInstantiate(&PExec, P1, nullptr, nullptr, 0));
  EXPECT(hipGraphExecUpdate(PExec, P2, &ErrNode, &Res) != hipSuccess);
  EXPECT(Res != hipGraphExecUpdateSuccess);
  if (check(PExec, 1, 11, 11))
    return 9;

  // hipGraphExecChildGraphNodeSetParams changes the executable graph only.
  hipGraph_t PP, Child1, Child2;
  hipGraphNode_t ChildNode;
  CHECK(hipGraphCreate(&PP, 0));
  CHECK(hipGraphCreate(&Child1, 0));
  CHECK(hipGraphCreate(&Child2, 0));
  CHECK(addKernel(&Tmp, Child1, 1, 1));
  CHECK(addKernel(&Tmp, Child2, 1, 2));
  CHECK(hipGraphAddChildGraphNode(&ChildNode, PP, nullptr, 0, Child1));
  hipGraphExec_t ChildExec, ChildExec2;
  CHECK(hipGraphInstantiate(&ChildExec, PP, nullptr, nullptr, 0));
  CHECK(hipGraphExecChildGraphNodeSetParams(ChildExec, ChildNode, Child2));
  if (check(ChildExec, 0, 2, 0))
    return 10;
  CHECK(hipGraphInstantiate(&ChildExec2, PP, nullptr, nullptr, 0));
  if (check(ChildExec2, 0, 1, 0))
    return 11;

  // A symbol copy node takes its new destination.
  int Value = 77;
  CHECK(hipMemcpyToSymbol(HIP_SYMBOL(Sym), &Value, sizeof(int)));
  hipGraph_t S1, S2;
  hipGraphNode_t SN1, SN2;
  CHECK(hipGraphCreate(&S1, 0));
  CHECK(hipGraphCreate(&S2, 0));
  CHECK(hipGraphAddMemcpyNodeFromSymbol(&SN1, S1, nullptr, 0, Dev + 2,
                                        HIP_SYMBOL(Sym), sizeof(int), 0,
                                        hipMemcpyDeviceToDevice));
  CHECK(hipGraphAddMemcpyNodeFromSymbol(&SN2, S2, nullptr, 0, Dev,
                                        HIP_SYMBOL(Sym), sizeof(int), 0,
                                        hipMemcpyDeviceToDevice));
  hipGraphExec_t SymExec;
  CHECK(hipGraphInstantiate(&SymExec, S1, nullptr, nullptr, 0));
  CHECK(hipGraphExecUpdate(SymExec, S2, &ErrNode, &Res));
  if (check(SymExec, 77, 0, 0))
    return 8;

  std::cout << "PASSED\n";
  return 0;
}
