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

// Same include guard name as NVIDIA's cufft.h so that it is excluded if it
// happens to be in the include search paths.
#ifndef _CUFFT_H_
#define _CUFFT_H_

#include <cuda_runtime.h>

#if !__has_include(<hipfft/hipfft.h>)
#error <cufft.h> needs chipFFT, which was not found. See https://github.com/CHIP-SPV/chipFFT
#endif

#include <hipfft/hipfft.h>

// cufftHandle is a pointer here and an int in CUDA.
#define cufftHandle hipfftHandle
#define cufftResult hipfftResult
#define cufftResult_t hipfftResult_t
#define cufftType hipfftType
#define cufftReal hipfftReal
#define cufftDoubleReal hipfftDoubleReal
#define cufftComplex hipfftComplex
#define cufftDoubleComplex hipfftDoubleComplex

#define CUFFT_SUCCESS HIPFFT_SUCCESS
#define CUFFT_INVALID_PLAN HIPFFT_INVALID_PLAN
#define CUFFT_ALLOC_FAILED HIPFFT_ALLOC_FAILED
#define CUFFT_INVALID_TYPE HIPFFT_INVALID_TYPE
#define CUFFT_INVALID_VALUE HIPFFT_INVALID_VALUE
#define CUFFT_INTERNAL_ERROR HIPFFT_INTERNAL_ERROR
#define CUFFT_EXEC_FAILED HIPFFT_EXEC_FAILED
#define CUFFT_SETUP_FAILED HIPFFT_SETUP_FAILED
#define CUFFT_INVALID_SIZE HIPFFT_INVALID_SIZE
#define CUFFT_UNALIGNED_DATA HIPFFT_UNALIGNED_DATA
#define CUFFT_INCOMPLETE_PARAMETER_LIST HIPFFT_INCOMPLETE_PARAMETER_LIST
#define CUFFT_INVALID_DEVICE HIPFFT_INVALID_DEVICE
#define CUFFT_PARSE_ERROR HIPFFT_PARSE_ERROR
#define CUFFT_NO_WORKSPACE HIPFFT_NO_WORKSPACE
#define CUFFT_NOT_IMPLEMENTED HIPFFT_NOT_IMPLEMENTED
#define CUFFT_LICENSE_ERROR ((hipfftResult)15)
#define CUFFT_NOT_SUPPORTED HIPFFT_NOT_SUPPORTED

#define CUFFT_R2C HIPFFT_R2C
#define CUFFT_C2R HIPFFT_C2R
#define CUFFT_C2C HIPFFT_C2C
#define CUFFT_D2Z HIPFFT_D2Z
#define CUFFT_Z2D HIPFFT_Z2D
#define CUFFT_Z2Z HIPFFT_Z2Z

#define CUFFT_FORWARD HIPFFT_FORWARD
#define CUFFT_INVERSE HIPFFT_BACKWARD

#define cufftPlan1d hipfftPlan1d
#define cufftPlan2d hipfftPlan2d
#define cufftPlan3d hipfftPlan3d
#define cufftPlanMany hipfftPlanMany
#define cufftCreate hipfftCreate
#define cufftMakePlan1d hipfftMakePlan1d
#define cufftMakePlan2d hipfftMakePlan2d
#define cufftMakePlan3d hipfftMakePlan3d
#define cufftMakePlanMany hipfftMakePlanMany
#define cufftDestroy hipfftDestroy
#define cufftSetStream hipfftSetStream
#define cufftSetAutoAllocation hipfftSetAutoAllocation
#define cufftSetWorkArea hipfftSetWorkArea
#define cufftGetSize hipfftGetSize
#define cufftGetVersion hipfftGetVersion
#define cufftEstimate1d hipfftEstimate1d
#define cufftExecC2C hipfftExecC2C
#define cufftExecR2C hipfftExecR2C
#define cufftExecC2R hipfftExecC2R
#define cufftExecZ2Z hipfftExecZ2Z
#define cufftExecD2Z hipfftExecD2Z
#define cufftExecZ2D hipfftExecZ2D

#endif
