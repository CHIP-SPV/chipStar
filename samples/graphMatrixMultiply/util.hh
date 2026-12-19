#include "hip/hip_runtime.h"
#include <cstdlib>
#include <iostream>

#define ERR_CHECK                                                              \
  do {                                                                         \
    if (err != hipSuccess) {                                                   \
      std::cerr << "HIP API error: " << hipGetErrorString(err) << " at "       \
                << __FILE__ << ":" << __LINE__ << "\n";                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)