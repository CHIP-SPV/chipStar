// Reproduces https://github.com/CHIP-SPV/chipStar/issues/1870:
// hipGraphExecUpdate fails for every non empty graph and
// hipGraphExecChildGraphNodeSetParams edits the original node instead of the
// executable graph's copy.
#include <hip/hip_runtime.h>
#include <iostream>

__global__ void writeKernel(int *Data, int Value) { *Data = Value; }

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

static int *Dev; // Dev[0] memcpy, Dev[1] kernel, Dev[2] memset.

static int launchAndCheck(hipGraphExec_t Exec, int Copy, int Kern, int Set) {
  CHECK(hipMemset(Dev, 0, 3 * sizeof(int)));
  CHECK(hipGraphLaunch(Exec, 0));
  CHECK(hipDeviceSynchronize());
  int Out[3];
  CHECK(hipMemcpy(Out, Dev, sizeof(Out), hipMemcpyDeviceToHost));
  EXPECT(Out[0] == Copy && Out[1] == Kern && Out[2] == Set);
  return 0;
}

// Memcpy, kernel and memset nodes, with Memcpy -> Kernel as the only edge.
static int build(hipGraph_t *Graph, int *Host, int Value, int Fill,
                 hipGraphNode_t *Nodes, bool ChangeEdge, bool MemsetAsFirst) {
  int *DevK = Dev + 1;
  void *Args[] = {&DevK, &Value};
  hipKernelNodeParams K = {};
  K.func = (void *)writeKernel;
  K.gridDim = dim3(1);
  K.blockDim = dim3(1);
  K.kernelParams = Args;
  hipMemsetParams S = {};
  S.dst = Dev + 2;
  S.elementSize = 1;
  S.width = sizeof(int);
  S.height = 1;
  S.value = Fill;
  CHECK(hipGraphCreate(Graph, 0));
  if (MemsetAsFirst)
    CHECK(hipGraphAddMemsetNode(&Nodes[0], *Graph, nullptr, 0, &S));
  else
    CHECK(hipGraphAddMemcpyNode1D(&Nodes[0], *Graph, nullptr, 0, Dev, Host,
                                  sizeof(int), hipMemcpyHostToDevice));
  CHECK(hipGraphAddKernelNode(&Nodes[1], *Graph, nullptr, 0, &K));
  CHECK(hipGraphAddMemsetNode(&Nodes[2], *Graph, nullptr, 0, &S));
  if (ChangeEdge)
    CHECK(hipGraphAddDependencies(*Graph, &Nodes[1], &Nodes[2], 1));
  else
    CHECK(hipGraphAddDependencies(*Graph, &Nodes[0], &Nodes[1], 1));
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
  if (launchAndCheck(Exec, 1, 11, 0x05050505))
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
  if (launchAndCheck(Exec, 1, 11, 0x05050505))
    return 4;

  // A graph of the same shape replaces the parameters of the executable graph.
  ErrNode = NB[0];
  CHECK(hipGraphExecUpdate(Exec, GB, &ErrNode, &Res));
  EXPECT(Res == hipGraphExecUpdateSuccess && ErrNode == nullptr);
  if (launchAndCheck(Exec, 2, 22, 0x06060606))
    return 5;

  // The original graph is unchanged.
  hipGraphExec_t ExecA;
  CHECK(hipGraphInstantiate(&ExecA, GA, nullptr, nullptr, 0));
  if (launchAndCheck(ExecA, 1, 11, 0x05050505))
    return 6;

  // Handles of the original graph still address the executable graph.
  int ValueC = 33;
  int *DevKernel = Dev + 1;
  void *Args[] = {&DevKernel, &ValueC};
  hipKernelNodeParams K = {};
  K.func = (void *)writeKernel;
  K.gridDim = dim3(1);
  K.blockDim = dim3(1);
  K.kernelParams = Args;
  CHECK(hipGraphExecKernelNodeSetParams(Exec, NA[1], &K));
  if (launchAndCheck(Exec, 2, 33, 0x06060606))
    return 7;

  // hipGraphExecChildGraphNodeSetParams changes the executable graph only.
  hipGraph_t Child1, Child2, Parent;
  hipGraphNode_t ChildNode, ChildKernel;
  int One = 1, Two = 2;
  void *Args1[] = {&DevKernel, &One}, *Args2[] = {&DevKernel, &Two};
  K.kernelParams = Args1;
  CHECK(hipGraphCreate(&Child1, 0));
  CHECK(hipGraphAddKernelNode(&ChildKernel, Child1, nullptr, 0, &K));
  K.kernelParams = Args2;
  CHECK(hipGraphCreate(&Child2, 0));
  CHECK(hipGraphAddKernelNode(&ChildKernel, Child2, nullptr, 0, &K));
  CHECK(hipGraphCreate(&Parent, 0));
  CHECK(hipGraphAddChildGraphNode(&ChildNode, Parent, nullptr, 0, Child1));
  hipGraphExec_t ChildExec, ChildExec2;
  CHECK(hipGraphInstantiate(&ChildExec, Parent, nullptr, nullptr, 0));
  CHECK(hipGraphExecChildGraphNodeSetParams(ChildExec, ChildNode, Child2));
  if (launchAndCheck(ChildExec, 0, 2, 0))
    return 8;
  CHECK(hipGraphInstantiate(&ChildExec2, Parent, nullptr, nullptr, 0));
  if (launchAndCheck(ChildExec2, 0, 1, 0))
    return 9;

  std::cout << "PASSED\n";
  return 0;
}
