// Exercise IL ingestion, JIT compilation and execution, even on an empty cache.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <omp.h>

#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

static void check(cl_int status) {
  if (status != CL_SUCCESS) {
    std::cerr << "OpenCL error " << status << '\n';
    std::exit(1);
  }
}

int main(int argc, char **argv) {
  assert(argc == 2 && omp_get_max_threads() > 0);
  std::ifstream input(argv[1], std::ios::binary);
  std::vector<char> il(std::istreambuf_iterator<char>{input}, {});
  assert(!il.empty());

  cl_platform_id platform;
  cl_device_id device;
  check(clGetPlatformIDs(1, &platform, nullptr));
  check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, nullptr));
  cl_device_fp_config fp64;
  cl_bool images;
  check(clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64,
                        nullptr));
  check(clGetDeviceInfo(device, CL_DEVICE_IMAGE_SUPPORT, sizeof(images), &images,
                        nullptr));
  assert(fp64 && images);

  cl_int err;
  auto context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  check(err);
  auto queue = clCreateCommandQueueWithProperties(context, device, nullptr, &err);
  check(err);
  auto program = clCreateProgramWithIL(context, il.data(), il.size(), &err);
  check(err);
  err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
  if (err != CL_SUCCESS) {
    char log[16384] = {};
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log),
                          log, nullptr);
    std::cerr << log << '\n';
    check(err);
  }
  auto kernel = clCreateKernel(program, "write_value", &err);
  check(err);
  int result = 0;
  auto buffer = clCreateBuffer(context, CL_MEM_COPY_HOST_PTR, sizeof(result),
                               &result, &err);
  check(err);
  check(clSetKernelArg(kernel, 0, sizeof(buffer), &buffer));
  size_t count = 1;
  check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &count, nullptr, 0,
                               nullptr, nullptr));
  check(clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, sizeof(result), &result,
                            0, nullptr, nullptr));
  assert(result == 42);
  std::cout << argv[1] << " returned " << result << '\n';
}
