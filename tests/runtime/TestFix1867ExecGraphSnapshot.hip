// Reproduces: hipGraphLaunch schedules the graph the executable graph was
// instantiated from, so nodes and edges added to that graph after
// hipGraphInstantiate change what the executable graph does.
#include <hip/hip_runtime_api.h>
#include <iostream>

#define CHECK(Call)                                                            \
  do {                                                                         \
    hipError_t Err = (Call);                                                   \
    if (Err != hipSuccess) {                                                   \
      std::cout << "FAIL: " #Call " -> " << hipGetErrorString(Err) << "\n";    \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void setByte(unsigned char *Dst, unsigned char Value) {
  *Dst = Value;
}

// A kernel node that runs setByte(Dst, Value).
static hipError_t addSet(hipGraphNode_t *Node, hipGraph_t Graph,
                         const hipGraphNode_t *Dep, unsigned char *Dst,
                         unsigned char Value) {
  void *Args[] = {&Dst, &Value};
  hipKernelNodeParams Params = {};
  Params.func = reinterpret_cast<void *>(setByte);
  Params.gridDim = Params.blockDim = dim3(1);
  Params.kernelParams = Args;
  return hipGraphAddKernelNode(Node, Graph, Dep, Dep ? 1 : 0, &Params);
}

int main() {
  unsigned char *Dev;
  CHECK(hipMalloc(&Dev, 2));
  CHECK(hipMemset(Dev, 0, 2));

  // Dev[0] = 1, then Dev[0] = 2.
  hipGraph_t Graph;
  hipGraphNode_t First, Second, Added;
  CHECK(hipGraphCreate(&Graph, 0));
  CHECK(addSet(&First, Graph, nullptr, Dev, 1));
  CHECK(addSet(&Second, Graph, &First, Dev, 2));

  hipGraphExec_t Exec;
  CHECK(hipGraphInstantiate(&Exec, Graph, nullptr, nullptr, 0));

  // Reverse the edge and add a node that sets Dev[1]; neither may reach Exec.
  CHECK(hipGraphRemoveDependencies(Graph, &First, &Second, 1));
  CHECK(hipGraphAddDependencies(Graph, &Second, &First, 1));
  CHECK(addSet(&Added, Graph, nullptr, Dev + 1, 3));

  // HIP allows destroying the graph once it is instantiated.
  CHECK(hipGraphDestroy(Graph));
  CHECK(hipGraphLaunch(Exec, 0));
  CHECK(hipStreamSynchronize(0));
  unsigned char Host[2];
  CHECK(hipMemcpy(Host, Dev, 2, hipMemcpyDeviceToHost));

  int Failed = 0;
  if (Host[0] != 2) {
    std::cout << "FAIL: Dev[0] is " << int(Host[0])
              << ", expected 2: an edge changed after instantiation was used\n";
    Failed = 1;
  }
  if (Host[1] != 0) {
    std::cout << "FAIL: Dev[1] is " << int(Host[1])
              << ", expected 0: a node added after instantiation ran\n";
    Failed = 1;
  }

  CHECK(hipGraphExecDestroy(Exec));
  CHECK(hipFree(Dev));
  std::cout << (Failed ? "FAILED\n" : "PASSED\n");
  return Failed;
}
