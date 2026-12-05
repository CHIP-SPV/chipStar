// hipModuleLaunchKernel with HIP_LAUNCH_PARAM_BUFFER_POINTER: the packed buffer
// holds each argument at its own alignment, as a C++ struct of the parameters.

#include "TestCommon.hh"

struct S40 { long X; long Y[4]; };
struct F3 { float X, Y, Z; };
struct alignas(16) A16 { int V; };

static constexpr auto Source = R"---(
struct S40 { long X; long Y[4]; };
struct F3 { float X, Y, Z; };
struct alignas(16) A16 { int V; };
extern "C" __global__ void k(int *Out, char A, S40 B, int C, int D, F3 E, int F,
                             A16 G, short H) {
  Out[0] = A;
  Out[1] = B.X + B.Y[3];
  Out[2] = C;
  Out[3] = D;
  Out[4] = E.X + E.Z;
  Out[5] = F;
  Out[6] = G.V;
  Out[7] = H;
}
)---";

struct Packed {
  int *Out;
  char A;
  S40 B;
  int C;
  int D;
  F3 E;
  int F;
  A16 G;
  short H;
};

int main() {
  int *Out = nullptr;
  HIP_CHECK(hipMalloc(&Out, 8 * sizeof(int)));
  HIP_CHECK(hipMemset(Out, 0, 8 * sizeof(int)));

  auto Program = HiprtcAssertCreateProgram(Source);
  auto Code = HiprtcAssertCompileProgram(Program);
  hipModule_t Module;
  hipFunction_t Kernel;
  HIP_CHECK(hipModuleLoadData(&Module, Code.data()));
  HIP_CHECK(hipModuleGetFunction(&Kernel, Module, "k"));

  Packed P{};
  P.Out = Out;
  P.A = 3;
  P.B = {5, {0, 0, 0, 7}};
  P.C = 11;
  P.D = 13;
  P.E = {17, 0, 19};
  P.F = 23;
  P.G = {29};
  P.H = 31;
  size_t Size = sizeof(P);
  void *Extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &P,
                   HIP_LAUNCH_PARAM_BUFFER_SIZE, &Size, HIP_LAUNCH_PARAM_END};
  HIP_CHECK(hipModuleLaunchKernel(Kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr,
                                  Extra));
  HIP_CHECK(hipDeviceSynchronize());

  int R[8];
  HIP_CHECK(hipMemcpy(R, Out, sizeof(R), hipMemcpyDeviceToHost));
  const int Expected[8] = {3, 12, 11, 13, 36, 23, 29, 31};
  for (int I = 0; I < 8; I++)
    TEST_ASSERT(R[I] == Expected[I]);

  HIP_CHECK(hipModuleUnload(Module));
  HIP_CHECK(hipFree(Out));
  std::cout << "PASSED\n";
  return 0;
}
