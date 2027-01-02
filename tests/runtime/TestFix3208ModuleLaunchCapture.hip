// hipModuleLaunchKernel on a capturing stream records a node (chipStar#3208).
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(X)                                                               \
  if ((X) != hipSuccess) {                                                     \
    printf("FAIL: %s at line %d\n", #X, __LINE__);                             \
    exit(1);                                                                   \
  }

static const char *Source = R"---(
__device__ int Scale = 1;
extern "C" __global__ void add(int *P, int N) { P[0] += N * Scale; }
)---";

static int *D;
static hipStream_t Stream;

// Launches the graph twice on zeroed memory and returns the sum.
static int runTwice(hipGraphExec_t Exec) {
  int Value = -1;
  CHECK(hipMemset(D, 0, sizeof(int)));
  CHECK(hipGraphLaunch(Exec, Stream));
  CHECK(hipGraphLaunch(Exec, Stream));
  CHECK(hipStreamSynchronize(Stream));
  CHECK(hipMemcpy(&Value, D, sizeof(int), hipMemcpyDeviceToHost));
  return Value;
}

int main() {
  hiprtcProgram Prog;
  size_t CodeSize = 0;
  if (hiprtcCreateProgram(&Prog, Source, "add.hip", 0, nullptr, nullptr) ||
      hiprtcCompileProgram(Prog, 0, nullptr) ||
      hiprtcGetCodeSize(Prog, &CodeSize)) {
    printf("FAIL: hiprtc\n");
    return 1;
  }
  std::vector<char> Code(CodeSize);
  hiprtcGetCode(Prog, Code.data());
  hipModule_t Module;
  hipFunction_t Add;
  CHECK(hipModuleLoadData(&Module, Code.data()));
  CHECK(hipModuleGetFunction(&Add, Module, "add"));
  CHECK(hipMalloc(&D, sizeof(int)));
  CHECK(hipStreamCreate(&Stream));

  for (bool UseExtra : {false, true}) {
    struct {
      int *P;
      int N;
    } Packed = {D, 1};
    size_t Size = sizeof(Packed);
    void *Args[] = {&Packed.P, &Packed.N};
    void *Extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &Packed,
                     HIP_LAUNCH_PARAM_BUFFER_SIZE, &Size, HIP_LAUNCH_PARAM_END};
    CHECK(hipMemset(D, 0, sizeof(int)));
    CHECK(hipStreamBeginCapture(Stream, hipStreamCaptureModeRelaxed));
    CHECK(hipModuleLaunchKernel(Add, 1, 1, 1, 1, 1, 1, 0, Stream,
                                UseExtra ? nullptr : Args,
                                UseExtra ? Extra : nullptr));
    hipGraph_t Graph;
    CHECK(hipStreamEndCapture(Stream, &Graph));
    Packed = {nullptr, 100}; // The node holds its own copy of the arguments.
    int Value = -1;
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(&Value, D, sizeof(int), hipMemcpyDeviceToHost));
    size_t NumNodes = 1;
    hipGraphNode_t Node;
    CHECK(hipGraphGetNodes(Graph, &Node, &NumNodes));
    if (Value != 0 || NumNodes != 1) {
      printf("FAIL: extra %d: during capture %d, nodes %zu\n", UseExtra, Value,
             NumNodes);
      return 1;
    }
    hipGraphExec_t Exec;
    CHECK(hipGraphInstantiate(&Exec, Graph, nullptr, nullptr, 0));
    int Sum = runTwice(Exec);

    // New arguments for the same function, as read back from the node.
    hipKernelNodeParams Params;
    CHECK(hipGraphKernelNodeGetParams(Node, &Params));
    Packed = {D, 5};
    Params.kernelParams = Args;
    CHECK(hipGraphExecKernelNodeSetParams(Exec, Node, &Params));
    int ExecSum = runTwice(Exec);
    CHECK(hipGraphKernelNodeSetParams(Node, &Params));
    hipGraphExec_t Exec2;
    CHECK(hipGraphInstantiate(&Exec2, Graph, nullptr, nullptr, 0));
    int NodeSum = runTwice(Exec2);

    if (Params.func != Add || Sum != 2 || ExecSum != 10 || NodeSum != 10) {
      printf("FAIL: extra %d: sums %d %d %d\n", UseExtra, Sum, ExecSum,
             NodeSum);
      return 1;
    }
    CHECK(hipGraphExecDestroy(Exec));
    CHECK(hipGraphExecDestroy(Exec2));
    CHECK(hipGraphDestroy(Graph));
  }

  CHECK(hipStreamDestroy(Stream));
  CHECK(hipFree(D));
  CHECK(hipModuleUnload(Module));
  printf("PASS\n");
  return 0;
}
