// Stand-in for the few hipFFT declarations that TestFix2688CufftHeader uses.
#pragma once
#include <hip/hip_complex.h>
#include <hip/hip_runtime_api.h>

typedef enum hipfftResult_t { HIPFFT_SUCCESS = 0 } hipfftResult;
typedef enum hipfftType_t { HIPFFT_R2C = 0x2a, HIPFFT_C2R = 0x2c } hipfftType;
typedef float hipfftReal;
typedef hipFloatComplex hipfftComplex;
typedef struct hipfftHandle_t *hipfftHandle;

hipfftResult hipfftPlan3d(hipfftHandle *, int, int, int, hipfftType);
hipfftResult hipfftPlanMany(hipfftHandle *, int, int *, int *, int, int, int *,
                            int, int, hipfftType, int);
hipfftResult hipfftSetStream(hipfftHandle, hipStream_t);
hipfftResult hipfftDestroy(hipfftHandle);
hipfftResult hipfftExecR2C(hipfftHandle, hipfftReal *, hipfftComplex *);
hipfftResult hipfftExecC2R(hipfftHandle, hipfftComplex *, hipfftReal *);
