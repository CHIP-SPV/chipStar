# chipStar

![Unit Tests Intel GPUs](https://github.com/CHIP-SPV/chipStar/workflows/Unit%20Tests%20Intel%20GPUs/badge.svg)
![Unit Tests ARM GPUs](https://github.com/CHIP-SPV/chipStar/workflows/Unit%20Tests%20ARM%20GPUs/badge.svg)
![Docker Build and Publish](https://github.com/CHIP-SPV/chipStar/workflows/Docker%20Build%20and%20Publish/badge.svg)
[![Aurora CI](https://img.shields.io/github/checks-status/CHIP-SPV/chipStar/main?label=aurora-ci)](https://github.com/CHIP-SPV/chipStar/commits/main)

chipStar enables compiling and running HIP and CUDA applications on platforms which support
SPIR-V as the device intermediate representation. It supports
OpenCL and Level Zero as the low-level runtime alternatives.

* [User documentation](docs/Using.md)
* [Developer documentation](docs/Development.md)
* [A list of (un)supported features](docs/Features.md)

The [chipStar article](https://urn.fi/URN:NBN:fi:tuni-202603093048) provides an overview of chipStar. It is the preferred citation for academic publications referring to chipStar somehow.

The name chipStar comes from `c`uda and `hip` and the word `Star` which means asterisk, a typical shell wildcard, denoting the intention to make "CUDA and HIP applications run everywhere". The project was previously called CHIP-SPV.

## Library Support

chipStar supports a growing set of HIP/ROCm libraries. Use `install_chipstar.py` to install chipStar along with any of these libraries:

```bash
# Interactive mode with TUI
./install_chipstar.py

# Install specific components
./install_chipstar.py --components chipstar,rocprim,hipcub

# Install everything
./install_chipstar.py --all --install-dir ~/install/HIP

# List available components
./install_chipstar.py --list
```

**Note:** When run from within the chipStar repository, the installer will use the current repository instead of cloning a fresh copy. This is useful when testing local changes or working with a specific branch.

### Platform-Independent Libraries

These libraries have been ported to work with chipStar on any supported platform:

- [rocPRIM](https://github.com/CHIP-SPV/rocPRIM) - Parallel primitives library
- [hipCUB](https://github.com/CHIP-SPV/hipCUB) - CUB-like primitives for HIP
- [rocThrust](https://github.com/CHIP-SPV/rocThrust) - Thrust parallel algorithms
- [rocRAND](https://github.com/CHIP-SPV/rocRAND) - Random number generation
- [hipRAND](https://github.com/CHIP-SPV/hipRAND) - HIP random number interface
- [rocSPARSE](https://github.com/CHIP-SPV/rocSPARSE) - Sparse matrix operations
- [hipSPARSE](https://github.com/CHIP-SPV/hipSPARSE) - HIP sparse matrix interface
- [hipMM](https://github.com/CHIP-SPV/hipMM) - HIP memory manager (RMM port)

### Intel MKL-Based Libraries

These libraries are ported for Intel GPUs using oneAPI MKL as backend:

- [H4I-MKLShim](https://github.com/CHIP-SPV/H4I-MKLShim) - Intel MKL shim layer (required by libraries below)
- [H4I-HipBLAS](https://github.com/CHIP-SPV/H4I-HipBLAS) - hipBLAS via MKL
- [H4I-HipFFT](https://github.com/CHIP-SPV/H4I-HipFFT) - hipFFT via MKL
- [H4I-HipSOLVER](https://github.com/CHIP-SPV/H4I-HipSOLVER) - hipSOLVER via MKL

*If there is a library that you need that is not yet supported, please open an issue stating which libraries you require and what application you are trying to build.*

## Applications

chipStar has so far been tested using the following applications:
- [libCEED](https://github.com/CEED/libCEED)
- [GAMESS](https://www.msg.chem.iastate.edu/gamess/) Source code is not public.
- [HeCBench](https://github.com/zjin-lcf/HeCBench) CUDA Benchmarks. 
- [OpenMM](https://github.com/openmm/openmm) HIP platform.

The following were tested on Level Zero, OpenCL and native Vulkan (Intel Arc B570, AMD Radeon W6400), running each application's own validation:
- [BabelStream](https://github.com/UoB-HPC/BabelStream) HIP. All backends.
- [miniBUDE](https://github.com/UoB-HPC/miniBUDE) HIP. All backends.
- [XSBench](https://github.com/ANL-CESAR/XSBench) HIP. All backends (on Vulkan the large problem exceeds the 4 GB buffer limit).
- [RSBench](https://github.com/ANL-CESAR/RSBench) HIP. All backends.
- [CloverLeaf](https://github.com/UoB-HPC/CloverLeaf) HIP. All backends.
- [TeaLeaf](https://github.com/UoB-HPC/TeaLeaf) HIP. All backends.
- [Cholla](https://github.com/cholla-hydro/cholla) HIP. All backends (all system tests pass).
- [miniWeather](https://github.com/mrnorman/miniWeather) HIP via YAKL. Level Zero and OpenCL.
- [Gpufit](https://github.com/gpufit/Gpufit) CUDA. Level Zero and OpenCL; native Vulkan (W6400, GTX 1650) needs https://github.com/CHIP-SPV/chipStar/pull/2790.
- [AutoDock-GPU](https://github.com/ccsb-scripps/AutoDock-GPU) CUDA. Level Zero, OpenCL and native Vulkan (W6400, GTX 1650).
- [GASAL2](https://github.com/nahmedraja/GASAL2) CUDA. Native Vulkan (W6400, GTX 1650): local alignment scores and end positions of 3000 sequence pairs match an independent CPU reference. In all 30 option sets tested the output equals the app's own kernel source run on the CPU, except for the global traceback, which reads uninitialized memory. Several other modes return wrong scores or start positions on the CPU too, so those are errors of the app. Needs a small patch for the header path, `cucc` options (#2962, #3060) and zeroed result structs.
- [miniMDock](https://github.com/ORNL-PE/miniMDock) HIP and CUDA. Native Vulkan (W6400, GTX 1650): the best pose energies match the app's own host-side recomputation, and 20-run energy distributions are similar on both GPUs and in both languages. Needs an app patch: a missing parameter in the HIP header, a reduction that assumes 64-wide warps, and for `cucc` the missing `__any_sync` (#2635) and `cudaDeviceSetLimit` (#3056). The GTX 1650 needs https://github.com/CHIP-SPV/chipStar/pull/3057, without which NVIDIA's shader compiler crashes on the local search kernel (#3055).
- [cuSZ](https://github.com/szcompressor/cuSZ) CUDA. Level Zero and OpenCL for the Lorenzo, spline and Huffman codecs; the LC codecs decode wrong data. Native Vulkan (W6400, GTX 1650): the spline pipelines round-trip within the error bound; the default pipeline crashes the drivers (#2835). On the W6400 with Mesa 25.2.8 `lrz-zz,fzg`, `lc-drh`, `hicr` and `hitp` round-trip within the error bound too, with PRs [#3105](https://github.com/CHIP-SPV/chipStar/pull/3105) and [#3108](https://github.com/CHIP-SPV/chipStar/pull/3108); without them they give wrong data or fail to decompress. The LC codecs exceed the GTX 1650's 48 KiB of shared memory.
- [cuSZp](https://github.com/szcompressor/cuSZp) CUDA. Native Vulkan (W6400, GTX 1650): in 324 cases per card (float and double, three modes, 1D to 3D, 94,500 to 4.1 million values) the compressed and decompressed files are identical to those of NVIDIA's CUDA. Needs a patch that replaces inline PTX assembly with CUDA functions. On the GTX 1650, compressing 133 MB takes about 3 times as long as with CUDA in the fixed and plain modes and about 13 times in the outlier mode. That was before the fix of [#3125](https://github.com/CHIP-SPV/chipStar/issues/3125), which makes the outlier mode on the W6400 10% faster for compression and 31% for decompression. Its own tests were not run, they need 6 GB of GPU memory.
- [Quicksilver](https://github.com/LLNL/Quicksilver) HIP. Level Zero, OpenCL and native Vulkan (W6400, GTX 1650; on Vulkan about 20x slower than the CPU on `small.inp`).
- [GPUMD](https://github.com/brucefan1983/GPUMD) CUDA, built as HIP. Level Zero, OpenCL and native Vulkan (W6400, GTX 1650; on Vulkan the Tersoff potential works, NEP needs https://github.com/CHIP-SPV/chipStar/issues/2781).
- [LAMMPS](https://github.com/lammps/lammps) HIP, GPU package. Level Zero, OpenCL and native Vulkan (W6400, GTX 1650; on Vulkan its kernels must be launched through `kernelParams` instead of a packed argument buffer, see https://github.com/CHIP-SPV/chipStar/issues/2714).
- [SPECFEM2D](https://github.com/SPECFEM/specfem2d) CUDA. Native Vulkan (W6400, GTX 1650): no source changes. Elastic, coupled acoustic-elastic and adjoint kernel runs match the CPU build to single precision. The acoustic run with absorbing layers (PML) differs from the CPU by 2e-5, and NVIDIA's CUDA gives the same difference. Needs `-DCUDA_VERSION=12000` (#3063).
- [SPECFEM3D](https://github.com/SPECFEM/specfem3d) HIP. Native Vulkan (W6400, GTX 1650).
- [AWP-ODC](https://github.com/HPGeoC/awp-odc-os) CUDA. Native Vulkan (W6400, GTX 1650).
- [zfp](https://github.com/LLNL/zfp) CUDA. Native Vulkan (GTX 1650; the W6400 also passes once zfp stops shifting a 64-bit word by 64).
- [miniFE](https://github.com/Mantevo/miniFE) CUDA. Native Vulkan (W6400; the GTX 1650 needs `__syncwarp()` in the dot product reduction, see https://github.com/CHIP-SPV/chipStar/issues/2544).
- [Kripke](https://github.com/LLNL/Kripke) HIP through RAJA. Native Vulkan (W6400, GTX 1650; CMake 4.3 adds `-nogpulib` to chipStar HIP compiles, which must be removed on Vulkan).
- [PENNANT](https://github.com/lanl/PENNANT) CUDA (`cuda` branch). Native Vulkan (W6400, GTX 1650; its Thrust sort runs on the host, see https://github.com/CHIP-SPV/chipStar/issues/1429, and its own `atomicMin(double*)` needs https://github.com/CHIP-SPV/chipStar/pull/2824).
- [SIMULATeQCD](https://github.com/LatticeQCD/SIMULATeQCD) HIP. Native Vulkan (W6400, GTX 1650) with the pending Vulkan fixes (#2781, #2791, #2832, #2833) and https://github.com/CHIP-SPV/rocPRIM/pull/9: the correlator, dslash, gauge fixing, HISQ smearing and RNG reference tests pass; the improved topological charge is wrong on the W6400 with Mesa 25.2.8 (#2854) and correct with 25.3.5; gradientFlowTest generates its start configuration by heatbath and does not match the stored reference.
- [BookLeaf](https://github.com/UK-MAC/BookLeaf_Cpp) (`cuda` branch) CUDA. Native Vulkan (W6400, GTX 1650): time steps and final tables of the small Sod, Noh, Sedov and blast wave decks are identical to the CPU version; on the W6400 the blast wave was stopped by a 60 s limit after 95% of its steps, identical until then. It waits for the GPU after every kernel, so on the GTX 1650 the Noh deck takes about 5.5 times as long as with CUDA ([#3073](https://github.com/CHIP-SPV/chipStar/issues/3073)). Needs a small CMake patch ([#3113](https://github.com/CHIP-SPV/chipStar/issues/3113), C++14) and hipCUB in place of CUB.
- [FLAME GPU 2](https://github.com/FLAMEGPU/FLAMEGPU2) CUDA. Native Vulkan (W6400, GTX 1650), with a patch that replaces cuRAND, CUB and parts of `cuda.h` and leaves out run-time compiled models. W6400: the game_of_life example is identical to NVIDIA's CUDA, circles and boids agree to about 1e-4 or better, and 135 of 136 selected tests pass; one spatial messaging test (`Wrapped_EnvDimsNotFactor`) resets the card. GTX 1650: game_of_life is identical and circles agrees to 1e-4; boids gives the same result as the W6400 after 10 steps, but NVIDIA's driver needs about 50 s to compile one of its kernels ([#3116](https://github.com/CHIP-SPV/chipStar/issues/3116)). The same 135 of 136 tests pass; the spatial messaging tests were not run there. Needs the fix of [#3104](https://github.com/CHIP-SPV/chipStar/issues/3104), PRs [#3118](https://github.com/CHIP-SPV/chipStar/pull/3118) and [#3119](https://github.com/CHIP-SPV/chipStar/pull/3119) for the GTX 1650, and, with Mesa 25.2.8, PR [#3105](https://github.com/CHIP-SPV/chipStar/pull/3105).
- [HemePure-GPU](https://github.com/UCL-CCS/HemePure-GPU) (HemeLB) CUDA. Native Vulkan (W6400, GTX 1650): velocity and pressure of a six-branch vessel match NVIDIA's CUDA to 5e-13 after 6000 steps, and the two cards give identical output. On the GTX 1650 a step takes about 4 times as long as with CUDA ([#3073](https://github.com/CHIP-SPV/chipStar/issues/3073)). Needs the fixes of [#3101](https://github.com/CHIP-SPV/chipStar/issues/3101) and [#3102](https://github.com/CHIP-SPV/chipStar/issues/3102) and PR [#2684](https://github.com/CHIP-SPV/chipStar/pull/2684).
- [Umpire](https://github.com/LLNL/Umpire) HIP, unpatched. Native Vulkan (W6400, GTX 1650): its tests pass with four exceptions. Freeing managed memory through camp fails ([#3096](https://github.com/CHIP-SPV/chipStar/issues/3096)), the accessibility test writes to device memory from the CPU, the resource aware pool tests run out of memory on 4 GB cards unless run one at a time, and on the GTX 1650 programs without kernels can crash at exit ([#3040](https://github.com/CHIP-SPV/chipStar/issues/3040)). The device allocator, off by default, does not build.
- [Celeritas](https://github.com/celeritas-project/celeritas) HIP. Native Vulkan (W6400, GTX 1650), with 14 changed lines and without Geant4: its GPU tests pass on the W6400, except cases that expect an event to be ready immediately after it is recorded. One case of the geometry test needs Mesa 25.3 or newer. The longest simulation case takes the same 2399 steps as on the CPU, in 15 to 23 s; CUDA on the GTX 1650 takes 0.7 s ([#3094](https://github.com/CHIP-SPV/chipStar/issues/3094) made it much slower). On the GTX 1650 the driver needs more than a minute to compile the largest kernels, so the geometry, step collector and full stepper tests are untested there. The photoelectric effect and optical photon generator kernels do not compile yet ([#3091](https://github.com/CHIP-SPV/chipStar/issues/3091)).
- [FZ-GPU](https://github.com/szcompressor/FZ-GPU) CUDA. Native Vulkan (W6400, GTX 1650): archives and decompressed data are identical to NVIDIA's CUDA in all 24 cases tried (8 fields, 3 error bounds). On the GTX 1650 it takes about 1.7 times (compression) and 2 times (decompression) as long as with CUDA. Needs hipCUB in place of CUB.
- [MGARD](https://github.com/CODARcode/MGARD) HIP. Native Vulkan (W6400, GTX 1650): 2D and 3D compression with LZ4 respects the error bound in float and double, and its results match NVIDIA's CUDA. Not usable yet: Huffman compression can hang the GTX 1650 (cause unknown, not run on the W6400). 1D data with LZ4 respects the error bound on the W6400 with a compiler that has the fix for #2835 (not run on the GTX 1650 yet). Needs a small patch: the code assumes 64 threads per warp and uses `hipFuncSetAttribute` (#1432), and CMake builds an extra device image (#2956). 4D and 5D data do not work yet (#3078).
- [ndzip](https://github.com/celerity/ndzip) CUDA. Native Vulkan (W6400, GTX 1650): float and double data in 1D, 2D and 3D compress to the same bytes as with NVIDIA's CUDA and decompress to the exact input, and all GPU tests pass. Needs PR [#3112](https://github.com/CHIP-SPV/chipStar/pull/3112) and a small CMake patch, since `cucc` rejects `-Xcudafe` ([#3113](https://github.com/CHIP-SPV/chipStar/issues/3113)).
- [Ripser++](https://github.com/simonzhang00/ripser-plusplus) CUDA. Native Vulkan (W6400, GTX 1650): the persistence barcodes of four point sets (50 to 297 points, up to dimension 2) are identical to those of the CPU program Ripser and of NVIDIA's CUDA. Needs a patch that sorts structs on the host, because `thrust::sort` on a struct with an 8-byte member crashes the compiler ([#3120](https://github.com/CHIP-SPV/chipStar/issues/3120)); the largest case takes about 5 times as long as with CUDA. The `--sparse` option was not tested.
- [GPUSPH](https://github.com/GPUSPH/gpusph) CUDA. Native Vulkan (W6400, GTX 1650): particle speeds differ from those of NVIDIA's CUDA by at most 0.0002% of the top speed in the Poiseuille channel (17,480 particles, 1,000 steps) and 0.004% in the dam break (84,444 particles, 300 steps); the other problems were not tested. Needs PR [#3119](https://github.com/CHIP-SPV/chipStar/pull/3119) to start in reasonable time and a patch, among other things for its neighbor iterator with virtual base classes ([#3114](https://github.com/CHIP-SPV/chipStar/issues/3114)). On the GTX 1650 the dam break takes about 3.6 times as long as with CUDA when the application calls `powf` instead of `__powf`, and about 30 times as long otherwise, because chipStar computes `__powf` in double precision ([#3124](https://github.com/CHIP-SPV/chipStar/issues/3124), fixed by PR [#3126](https://github.com/CHIP-SPV/chipStar/pull/3126)).
- [DualSPHysics](https://github.com/DualSPHysics/DualSPHysics) CUDA. Native Vulkan (W6400, GTX 1650): in ten small dam breaks (2D, 3D, periodic; two time integrators, laminar viscosity with turbulence, density diffusion and four boundary settings) and one with 96,112 particles, positions differ from those of NVIDIA's CUDA by less than 0.001 mm and speeds by at most 0.003% of the top speed (3D cases). Needs one more Thrust include and leaves out floating bodies, divergence cleaning and advanced shifting, whose kernels take more than 10 minutes to compile. A step with 96,112 particles takes about 4 to 5 times as long as with CUDA on the GTX 1650, partly because chipStar keeps divisions exactly rounded when the application asks for fast math ([#3145](https://github.com/CHIP-SPV/chipStar/issues/3145)).
- [libSGM](https://github.com/fixstars/libSGM) CUDA. Native Vulkan (W6400, GTX 1650): all 67 of its own tests pass, and 144 depth maps of generated image pairs (640x480 and 1920x1080) are identical to those of NVIDIA's CUDA. Needs a small patch: `cucc` lacks the SIMD functions such as `__vminu4`, and the tests ask for OpenCV without using it. The OpenCV wrapper and the samples were not built. On the GTX 1650 a 1920x1080 frame takes about 3 to 6 times as long as with CUDA; unrolling the short loops over a local array makes the slowest kernel about as fast as with CUDA. The compiler does that since 2027-01-02 ([#3147](https://github.com/CHIP-SPV/chipStar/issues/3147)); on the W6400 a frame takes 0.055 s with that version, 0.24 s before.
- [SlabHash](https://github.com/owensgroup/SlabHash) CUDA. Native Vulkan (W6400, GTX 1650): its own tests pass, and building, searching, counting, deleting and mixed batches with up to 1,048,576 keys give no wrong answer against a hash table on the host. Needs one small source fix (a default argument repeated outside the class, which clang rejects); the chipStar runs also used a patch that limits the retry loops. On the GTX 1650 the kernels take 1.1 to 1.4 times as long as with CUDA. Nearly full tables were not tested.
- [MVGpuBTree](https://github.com/owensgroup/MVGpuBTree) CUDA. Native Vulkan (W6400, GTX 1650): both of its unit test programs pass with up to 65,536 keys, and bulk building, inserting and looking up 1,000,000 keys give no wrong answer. Needs a patch: its inline PTX is replaced with compiler builtins, `block_tile_memory` and `ballot` on a tile are missing ([#1330](https://github.com/CHIP-SPV/chipStar/issues/1330)), and the two 16-thread tiles of a warp have to take turns, because they wait for each other's locks and chipStar has no independent thread scheduling. The runs also used a limit on the waiting loops. The benchmarks and the slab allocator's own test were not run.
- [BGHT](https://github.com/owensgroup/BGHT) CUDA. Native Vulkan (W6400, GTX 1650): both of its test programs pass (216 and 30 tests), and inserting and looking up 1,000,000 keys in each of its four hash tables gives no wrong answer. Needs a patch, mainly because the tiles of a cooperative group have no `ballot` and `all`, and their `shfl` does not take structs ([#1330](https://github.com/CHIP-SPV/chipStar/issues/1330)), because `cooperative_groups.h` is missing ([#3066](https://github.com/CHIP-SPV/chipStar/issues/3066)), and because the `cuda::atomic` it uses comes from NVIDIA's libcu++, which chipStar does not have; a small replacement header was used. On the GTX 1650 it is slower than with NVIDIA's CUDA. The runs also used a limit on the retry loops, which was never reached.
- [Gunrock](https://github.com/gunrock/gunrock) HIP. Native Vulkan (W6400, GTX 1650): 13 of its graph programs (BFS, shortest paths, PageRank, betweenness centrality, coloring, spanning tree, triangle counting and others) agree with its own CPU check or with NVIDIA's CUDA on graphs with up to 100,000 vertices, and 37 of its unit tests pass. Needs a small patch, because a pointer walking over a `__shared__` array does not compile ([#3170](https://github.com/CHIP-SPV/chipStar/issues/3170)), and hipCUB and rocPRIM with the fix for [#3167](https://github.com/CHIP-SPV/chipStar/issues/3167), without which shortest paths are wrong. Build with `-DNDEBUG`; with asserts the shaders of some programs take over a minute to compile ([#3038](https://github.com/CHIP-SPV/chipStar/issues/3038)). `async_bfs` does not compile ([#2634](https://github.com/CHIP-SPV/chipStar/issues/2634), [#3074](https://github.com/CHIP-SPV/chipStar/issues/3074)), and one unit test that forks was left out ([#2144](https://github.com/CHIP-SPV/chipStar/issues/2144)). On the GTX 1650, BFS, shortest paths and PageRank take about 5 to 8 times as long as with CUDA.
- [cuda_memtest](https://github.com/ComputationalRadiationPhysics/cuda_memtest) CUDA. Native Vulkan (W6400, GTX 1650): ten of its eleven memory tests pass on 256 MB, and with a deliberately corrupted word per test it reports the same number of errors as with NVIDIA's CUDA. Needs a one-line patch ([#3149](https://github.com/CHIP-SPV/chipStar/issues/3149)) and a build without NVML. The 90 minute test and the stress mode were not run.
- [mixbench](https://github.com/ekondis/mixbench) HIP and CUDA. Native Vulkan (W6400, GTX 1650): both versions run, with a small patch each ([#3150](https://github.com/CHIP-SPV/chipStar/issues/3150), [#1873](https://github.com/CHIP-SPV/chipStar/issues/1873)). On the GTX 1650 integer speed is about the same as with NVIDIA's CUDA, but `float` and `double` arithmetic in the CUDA version reaches only about half, because chipStar does not turn `a*b+c` into one fused instruction. That is fixed since ([#3152](https://github.com/CHIP-SPV/chipStar/issues/3152)): on the W6400 both are about twice as fast as before (3240 instead of 1680 GFLOPS for `float`). Time only later launches, since the first one includes compiling the kernel.
- [gtensor](https://github.com/wdmapp/gtensor) HIP, unpatched. Native Vulkan (W6400, GTX 1650): all 349 of its own tests that build for HIP pass on both, with the fixes for https://github.com/CHIP-SPV/chipStar/issues/3083, https://github.com/CHIP-SPV/chipStar/issues/3085 and https://github.com/CHIP-SPV/chipStar/issues/3087.
- [sputniPIC](https://github.com/KTH-HPC/sputniPIC) CUDA. Native Vulkan (W6400, GTX 1650): in reduced 2D and 3D reconnection runs, fields, densities, energies and particles differ from NVIDIA's CUDA by no more than two CUDA runs differ from each other. On the GTX 1650 a cycle takes about 1.6 times as long as with CUDA; slow float atomics (https://github.com/CHIP-SPV/chipStar/issues/3082) may be part of that. Needs two small source fixes.
- [ADEPT](https://github.com/mgawan/ADEPT) CUDA. Native Vulkan (W6400, GTX 1650): all alignments of its DNA and protein data sets match the expected results, and the output is identical to NVIDIA's CUDA. On the GTX 1650 it runs about 1.1 times slower than with CUDA. Needs `__activemask` replaced in two lines (#3074).
- [Arbor](https://github.com/arbor-sim/arbor) HIP. Native Vulkan (W6400, GTX 1650): 1219 of 1221 unit tests pass; the other two are one test that reads freed device memory and a second one that fails after it. The ring and busyring examples give the same spikes as the CPU and voltages within 2e-10 mV. Two lines of source changes: `fma` with mixed `float` and `double` arguments (#1623) and an unused `__activemask` (#3074). These small models run 4 to 50 times slower than on the CPU.
- [Rodinia](https://github.com/yuhc/gpu-rodinia) CUDA. Native Vulkan (W6400, GTX 1650): 18 of the 23 programs run; 17 match the OpenMP version, an independent CPU calculation or NVIDIA's CUDA, and particlefilter, which varies from run to run also with CUDA, comes within a pixel. Needs source changes: kmeans without texture references (#81), a shift by 32 bits in huffman, string buffers that are too short in b+tree and dwt2d, and `cudaThreadSynchronize` (#2817). hybridsort, mummergpu and leukocyte use texture references; heartwall and myocyte build, but their input is not in the repository.
- [Parallel Research Kernels](https://github.com/ParRes/Kernels) HIP and CUDA. Native Vulkan (W6400, GTX 1650): nstream, stencil and transpose pass their own checks in all block and tile variants tested. On the GTX 1650 nstream and transpose run as fast as with NVIDIA's CUDA and stencil 1.15 times slower; nstream on managed memory is over 100 times slower, because managed memory stays in host memory. p2p needs a cooperative launch (#1330). The HIP programs need hipBLAS guarded in a header; the dgemm programs need hipBLAS or cuBLAS, and the Thrust programs were not run.
- [LBPM](https://github.com/OPM/LBPM) CUDA. Native Vulkan (W6400, GTX 1650): single-phase flow (1000 steps) and two-phase color model (50 steps) runs are bit-identical to the CPU build. TestMembrane fails, and it fails the same way with NVIDIA's CUDA. Needs small patches for `cooperative_groups.h`, `cuda_profiler_api.h` (#2681), `cucc` options (#3060) and pinned host buffers for MPI. The HIP backend is out of date: its color model gives wrong results because the kernels do not take the arguments the code passes. Greyscale, ion transport and Poisson models were not run.
- [SHOC](https://github.com/vetter/shoc) CUDA. Native Vulkan (W6400, GTX 1650): Triad, Scan, Sort, Stencil2D, BFS, MD5Hash and S3D match their CPU checks, in float and double where both exist. Reduction needs a barrier after each step of its last loop on the GTX 1650, because it assumes that the threads of a warp run in lockstep (#275). Spmv passes on the GTX 1650 with its texture references replaced by pointers (#81). MD was built but not run. FFT, GEMM and NeuralNet need cuFFT or CUBLAS, and QTC and DeviceMemory need 2D texture references.
- [su3_bench](https://gitlab.com/NERSC/nersc-proxies/su3_bench) HIP and CUDA. Native Vulkan (W6400, GTX 1650): no source changes, and the results are bit-identical to the CPU build for float and double. The CUDA version needs `-DMILC_COMPLEX`, or a rocThrust with CHIP-SPV/rocThrust#5, because `cucc` cannot compile Thrust without it (#3052).
- [SPH-EXA](https://github.com/sphexa-org/sphexa) HIP. Native Vulkan (W6400, GTX 1650): the 20-step Sedov test matches the CPU build, with the rocThrust fix in https://github.com/CHIP-SPV/rocThrust/pull/4 (#2954) and an app patch: rocThrust first on the include path (#1429), 32-wide warps and `__syncwarp` in cstone's `syncWarp()` on SPIR-V, a CAS loop for signed 64-bit `atomicMin`/`atomicMax` (#2799), scalar reductions for the conserved quantities, and skipping the supercluster sort (#1740).
- [CoMD-CUDA](https://github.com/NVIDIA/CoMD-CUDA) CUDA. Native Vulkan (W6400, GTX 1650) matches the CPU reference for LJ and EAM with app patches (inline PTX, the cub scan) and `-D__CUDA_ARCH__=750` (#2692), with the EAM `thread_atom`, `warp_atom` and `cta_cell` kernels.
- [SU2](https://github.com/su2code/SU2) CUDA linear solver, built as HIP with a meson patch. Native Vulkan (W6400, GTX 1650) and Level Zero abort on #1867 (an executable graph that outlives its source graph); a native Vulkan run that got past it matched the single-thread CPU run of NACA0012 to every printed digit.
- [rocHPCG](https://github.com/ROCm/rocHPCG) HIP. Native Vulkan on the GTX 1650 gives a VALID result, with `hipMallocManaged` for the arrays the host reads directly; on the W6400 its rocPRIM radix sort comes back wrong (#2853).
- [hipBone](https://github.com/paranumal/hipBone) HIP through OCCA, with OCCA's unknown architecture check removed. Native Vulkan (W6400, GTX 1650) gives the same CG residual on both GPUs; on the GTX 1650 the process can segfault at exit after the results (https://github.com/CHIP-SPV/chipStar/issues/3039).
- [libParanumal](https://github.com/paranumal/libparanumal) HIP through OCCA, with OCCA's architecture check adapted. Native Vulkan (W6400, GTX 1650): small runs of the elliptic, advection, acoustics, compressible and incompressible flow, Fokker-Planck, Boltzmann and lattice-Boltzmann solvers give the same solution norms as OCCA Serial (Boltzmann to 4e-12, the others to all printed digits). Start each run with an empty `OCCA_CACHE_DIR`: OCCA can recurse endlessly when it reuses its kernel cache. On the GTX 1650 every run segfaults at exit, after the results (https://github.com/CHIP-SPV/chipStar/issues/3039).
- [Neko](https://github.com/ExtremeFLOW/neko) HIP, unpatched. Native Vulkan (W6400, GTX 1650): a Taylor-Green vortex gives the same kinetic energy and enstrophy as the CPU build to all printed digits, and the flow over a hemisphere matches it to 2e-7 or better with tight solver tolerances, bit-identical between the two GPUs; a lid-driven cavity also runs. The nine unit test programs run on the GTX 1650 pass. Link a `libamdhip64.so` symlink to `libCHIP.so` and build with `-DNEKO_WAVE_SIZE=32 -DunsafeAtomicAdd=atomicAdd` (#1425).
- [Comb](https://github.com/LLNL/Comb) HIP, without RAJA. Native Vulkan: halo exchanges with device and managed meshes on 1 to 4 ranks, and with pinned meshes (one rank on the W6400), pass Comb's own check of every exchanged value on the W6400, and on the GTX 1650 for power-of-two mesh sizes. Other sizes fail that check on the GTX 1650, because `%` of a negative integer is wrong there (#3045); the exchange itself is correct. MPI buffers must stay in pinned host memory, there is no device-aware MPI. Needs a small patch for the missing `roctx` and `hipExtMallocWithFlags` (#3046).
- [HOOMD-blue](https://github.com/glotzerlab/hoomd-blue) HIP. Native Vulkan on the GTX 1650 matches the CPU on a Lennard-Jones run with the pending Vulkan fixes and an app patch (no PPPM, four rocThrust calls disabled, one file at `-O0` for #1741). The W6400 also matches, with Mesa 25.2.8 only with PR [#3105](https://github.com/CHIP-SPV/chipStar/pull/3105) (#2853).
- [MCX](https://github.com/fangq/mcx) CUDA. Native Vulkan on the W6400 and the GTX 1650: the built-in benchmarks cube60, cube60b, cube60planar, cubesph60b and spherebox agree between the two GPUs, including refractive-index mismatch; skinvessel and sphshells need #2950.
- [LULESH](https://github.com/Vedant2005goyal/LULESH-CUDA) CUDA (a fork of NVIDIA's LULESH-CUDA). Native Vulkan (W6400, GTX 1650) with an app patch that replaces its Thrust vectors and drops `cudaDeviceSetLimit` (#2924): at sizes 30 and 45 the iteration count and final origin energy equal the CPU reference.
- [HPGMG-FV](https://github.com/PointKernel/hpgmg-cuda) CUDA (a mirror of NVIDIA's hpgmg-cuda). Native Vulkan (W6400, GTX 1650) with an app patch that replaces its bundled CUB reduction: the multigrid residual and error norms at sizes 32^3, 64^3 and 128^3 match the host path to 1e-9 relative or better.
- [SW4lite](https://github.com/geodynamics/sw4lite) CUDA (`Makefile.cuda`). Native Vulkan (W6400, GTX 1650) with an app patch that replaces device function pointer calls with a switch (#2947): the pointsource test's error norms equal the CPU build's to 12 digits. Its `-dc` objects must be linked with `-rdc=true` (#893).
- [SimpleMOC-kernel](https://github.com/ANL-CESAR/SimpleMOC-kernel) CUDA, with a small cuRAND stand-in header. Native Vulkan on the W6400 and the GTX 1650: the default problem runs, and the two GPUs agree on the flux sum to 1e-6. The app has no deterministic check (random inputs per thread block), so the result matches the CPU version only statistically.
- [minisweep](https://github.com/wdj/minisweep) CUDA. Native Vulkan on the W6400 and the GTX 1650: the README example 4 sweep matches the CPU build bit for bit, and the CUDA tester passes 1000 of 1000 with 4 MPI ranks. Needs `#undef __CUDA_ARCH__` in the host pass (#2960).
- [ChaNGa](https://github.com/N-BodyShop/changa) CUDA, with Charm++ v8.1.3. Native Vulkan (W6400, GTX 1650): accelerations on a 36000-particle King sphere match the CPU build to 6e-8 (relative rms), and velocities after four steps to 1e-6. A periodic box of 110592 particles matches to 7e-4, the size expected from single precision in the Ewald sum. Needs small build patches for `cucc` options (#3060), `cudaIpc` names (#3061) and `enum cudaMemcpyKind` (#3062). The local tree walk on the GPU and gas physics were not tested.
- [GAMER](https://github.com/gamer-project/gamer) CUDA. Native Vulkan (W6400, GTX 1650): the Sod shock tube (`example/test_problem/Hydro/Riemann`) matches the CPU build, bit for bit on the W6400 and to 1e-4 on the GTX 1650 (one extra AMR step). It needs device function pointers (#2947); until #2962 and #2963 merge the machine config drops `-Xptxas`/`-prec-div` and the source uses `cudaDevAttrAsyncEngineCount`, and `GPU_COMPUTE_CAPABILITY` is set to 200 to match what chipStar reports.
- [Castro](https://github.com/AMReX-Astro/Castro) HIP through AMReX. Native Vulkan does not build yet: its runtime parameters are `__managed__` globals, which chipStar does not register (#2138).
- [Nyx](https://github.com/AMReX-astro/Nyx) HIP through AMReX. Native Vulkan (W6400, GTX 1650): the HydroTests Sedov problem (32^3, 5 steps) matches the CPU build exactly, final plotfile included, and MiniSB (Santa Barbara, 32^3, gravity with MLMG and 32686 dark-matter particles) matches it to 1e-11 or better in every field, with the same dt and MLMG iteration counts. Uses the Castro AMReX patch plus guards that drop AMReX's rocSPARSE paths; the HeatCool/SUNDIALS problems are not tested yet.
- [PeleC](https://github.com/AMReX-Combustion/PeleC) HIP through AMReX and PelePhysics. Native Vulkan (W6400, GTX 1650): the Sod regression test without chemistry (32x8x8, 20 steps, also with two AMR levels) gives plotfile data identical to the CPU build. On the W6400 the per-box maxima AMReX writes into the plotfile headers can be wrong with Mesa 25.2.8 because of an ACO bug (#2853); use `ACO_DEBUG=novn` or Mesa 25.3.5. Uses the Nyx AMReX patch and a one-line SUNDIALS warp-size patch; reacting cases are not tested yet.
- [AMR-Wind](https://github.com/Exawind/amr-wind) (now Kynema-SGF) HIP through AMReX. Native Vulkan (W6400, GTX 1650): the Taylor-Green vortex (`tgv_godunov`, 32^3, 5 steps) gives the same kinetic energy and enstrophy as the CPU build to all printed digits, and plotfile fields agree to 1e-12. Uses the PeleC AMReX patch plus CMake changes that skip rocSPARSE and the `-mllvm -amdgpu-*` flags. On the GTX 1650 run with `amrex.the_arena_init_size=1073741824`: with AMReX's default 3.2 GB arena two diagnostic kernels run 300x slower (#2992).
- [ERF](https://github.com/erf-model/ERF) HIP through AMReX. Native Vulkan (W6400, GTX 1650): scalar advection (32x32x8) and Taylor-Green vortex (32^3) runs of 10 steps match the CPU build to 1.4e-11 or better. Needs an AMReX patch and a source workaround for dynamic indexing of captured `GpuArray`s in the boundary-condition kernels (#2835). Cut cells and AMReX's algebraic multigrid (#2997) and two-stream radiation do not compile yet. Run with `amrex.fpe_trap_invalid=0`.
- [IAMR](https://github.com/AMReX-Fluids/IAMR) HIP through AMReX. Native Vulkan (W6400, GTX 1650): Taylor-Green vortex (32^3, with and without a refined level) and lid-driven cavity (32^3) runs of 10 steps match the CPU build to 4e-13. Needs an AMReX patch that, among others, splits the 12-edge tensor boundary kernel, which crashes the shader compiler of Mesa 25.2.8 (#3034), and works around `hipStreamIsCapturing` (#2861). On the W6400 run with `ACO_DEBUG=novn` (#2853); Mesa 25.3.5 needs neither that nor the split. On the GTX 1650 run with `amrex.the_arena_init_size=1073741824` (#2992). Shader compilation makes the first step take minutes.
- [incflo](https://github.com/AMReX-Fluids/incflo) HIP through AMReX, built without embedded boundaries. Native Vulkan (W6400, GTX 1650): Taylor-Green vortex and double shear layer (32x32x8, 10 steps) match the CPU build to 6e-12, bit-identical between the two GPUs; a Rayleigh-Taylor run (16x16x32, 6 steps) matches to 8e-11 on both, and with a refined level on the GTX 1650. Uses the IAMR AMReX patch; incflo itself is unpatched. The embedded boundary build aborts at the first projection (#2997). On the GTX 1650 run with `amrex.the_arena_init_size=1073741824` (#2992); initialization there takes minutes.
- [Quokka](https://github.com/quokka-astro/quokka) HIP through AMReX. Native Vulkan (W6400, GTX 1650): the Sod shock tube (1D, 1024 cells, AMR, full length) passes Quokka's own exact-solution check, and a 3D Sedov blast (32^3, 20 steps, with and without AMR) gives plotfile data identical to the CPU build. On the W6400 the maxima in plotfile headers can be wrong with Mesa 25.2.8 because of an ACO bug (#2853); use `ACO_DEBUG=novn` or Mesa 25.3.5. Uses an AMReX patch and build changes for no-MPI, `hipcc --version` and rocSPARSE. Radiation, MHD and self-gravity are untested. On the GTX 1650 run with `amrex.the_arena_init_size=1073741824` (#2992).
- [Kokkos](https://github.com/kokkos/kokkos) HIP backend. Native Vulkan (W6400, GTX 1650): all selected core unit tests pass on both cards: ViewAPI 40, RangePolicy 9, Atomics 15, DeepCopy 17, Reduce 17, Scan 5 and TeamPolicy 25 (24 on the W6400, where one takes about a minute); the 3 UniqueToken tests pass on the W6400 and have not run on the GTX 1650. Left out: one team scratch test that does not compile yet (#2987), one that takes over a minute, and the tests that are meant to abort. Container unit tests without UnorderedSet: 76 of 77 pass on the GTX 1650 and 75 on the W6400, where `scatterview` with 10 million items resets the GPU. Needs a small patch (+9/-5) that adds `__syncwarp()` to its scan, which otherwise assumes that all 32 threads of a warp run in lockstep, as on AMD GPUs (part of it also goes wrong with NVIDIA's CUDA, #2983), and replaces `__syncwarp(mask)` (#2634).
- [Kokkos Kernels](https://github.com/kokkos/kokkos-kernels) Kokkos HIP backend (5.3.1, unchanged; double precision, needs the Kokkos patch above). Native Vulkan: 89 selected unit tests pass on the GTX 1650 and the W6400 (common 12, BLAS 1 44, BLAS 2 8, BLAS 3 2, team level 23). On the W6400 48 of 49 selected sparse tests pass too (matrix vector products, sums, format conversions, sorting, clustering, Gauss-Seidel, GMRES, incomplete LU); the other one, `spmv_mv`, makes over 81000 tiny launches and does not finish in 60 seconds (#1556, #3073). The first run of `replaceSumIntoLonger` compiles for about a minute (#3193). The sparse tests have not run on the GTX 1650 yet. Do not run the `common_AlignPtrTo_0` to `_3` tests: a shared memory address stored as an integer comes back as a global address, which reset the W6400 (#3180). `gemm` does not compile yet (#2987), nor do six sparse files, among them the matrix product (#3182).
- [LibRETT](https://github.com/victor-anisimov/Librett) HIP and CUDA (tensor transposes, 45e83e1). Native Vulkan (W6400): all permutations of 2 to 6 dimensions, a sample of 7 dimensions and larger tensors match a CPU loop with the HIP version, and seven test groups with the CUDA version. The HIP version needs a 3-line patch: it assumes a warp size of 64 and gives wrong results with 32. The CUDA version needs `cuComplex.h` (#3189) and a small compatibility header. Large tensors (34 to 134 MB) reach 23 to 92 % of the speed of a plain copy on the card, with one slow case (two columns of 4 byte elements, 11 %); below about 2 MB the CPU is often faster. Not run on the GTX 1650 yet.
- [moderngpu](https://github.com/moderngpu/moderngpu) CUDA (version 2, 267cc8d). Native Vulkan (W6400): transform, reduce, scan, compact, bulk insert and remove, merge, search, load balancing search, join and mergesort match a CPU reference at 12 sizes from 1 to 1000000 elements. Needs a patch: the reported PTX version (#3186), `__CUDA_ARCH__` in host code (#2960), `__activemask` (#3074), no PTX assembly, and two errors in moderngpu itself that NVIDIA's hardware may hide: a read across two allocations (#2871) and a missing barrier in `bulk_remove`. Segmented sort, segmented reduce and work creation have not been run, the GTX 1650 neither; the `cities` demo crashes the compiler.
- [stdgpu](https://github.com/stotko/stdgpu) HIP (GPU containers, 1.3.0). Needs a 9-line patch (package version 3.1 and `--amdgpu-target` in CMake, float `atomicMin`/`atomicMax` already defined, two missing `__host__ __device__` in its tests, an old device property, one include) and the rocThrust fixes. Native Vulkan (W6400): 400 tests without contended locks pass. The 45 tests in which threads compete for locks ran in a build that limits the number of retries: 42 pass reliably. In the other three, 100000 threads push to and pop from the same end of one deque; one passed once, the others did not finish within 65536 tries, while the other threads kept making progress. `pop` takes the lock before it looks for an element, so a single thread can wait very long; a kernel that runs for about 10 seconds resets the card. Two threads of one warp must not wait for the same `mutex_array` entry. Five parallel hash map tests take 0.62 s (build with the retry limit) against 1.21 s with stdgpu's OpenMP backend on 24 threads. Not run on the GTX 1650 yet.
- [VkFFT](https://github.com/DTolm/VkFFT) HIP (fast Fourier transforms, 1.3.4, unchanged). It generates its kernels as text and compiles them at run time with hipRTC. Native Vulkan (W6400): 62 of 62 transforms agree with a long double reference on the CPU, forward and back: complex and real input, 1D to 3D, float and double, up to 2 million points, with lengths that are powers of 2, products of 3, 5, 7, 11 and 13, and primes (Rader and Bluestein methods). The relative error is at most 4.1e-7 in float and 5.3e-16 in double. One transform takes 0.52 ms for 1024 x 1024 and 0.75 ms for 128 x 128 x 128 points in float, and 1.3 ms for 128 x 128 x 64 in double. Not run on the GTX 1650 yet.
- [easyWave](https://github.com/christgau/easywave-sycl) CUDA (tsunami simulation by GFZ, the CUDA version kept in this fork, `04394f01`). Needs `(void **)` casts at `cudaMallocPitch` (#3149) and no `--extra-device-vectorization`, which `cucc` rejects; two bugs of its own are patched (a counter array cleared only in half, boundary coefficients read without being set). Native Vulkan (W6400): six simulations on artificial sea floors, up to 1025 x 1025 points, agree with the CPU version in every grid point: wave heights within 1e-6 m, arrival times identical. 241 steps on 2049 x 2049 points take 1.07 s, against 2.46 s for the OpenMP version on 24 threads. Not run on the GTX 1650 yet.
- [WFA-GPU](https://github.com/quim0/WFA-GPU) CUDA (pairwise alignment of DNA sequences, `85acbcf`). Its kernels keep pointers in `__shared__` memory, which native Vulkan does not support (#3195); a patch stores offsets instead. Until #3196 is fixed it also needs a replacement for `sharedMemPerMultiprocessor`, which was reported as 0. Native Vulkan (W6400): 30 of 30 cases are right, with sequences from 1 to 10,000 bases and up to 10 % differences: every score equals that of an independent CPU program, and every alignment was checked on its sequences. The approximate banded mode (`-B`) is not ported. On the W6400 it pays off for long sequences only: 48 pairs of 10,000 bases take 0.21 s (0.66 s on a CPU with 24 threads), 10,000 pairs of 1,000 bases 0.80 s (0.11 s). Not run on the GTX 1650 yet.
- [Scrooge](https://github.com/CMU-SAFARI/Scrooge) CUDA (DNA sequence alignment with the GenASM algorithm, `f478f546`). Needs small patches for gaps in chipStar: `__managed__` variables (#2138), a global pointer kept in `__shared__` memory (#3195), `atomicOr_block` (#2797) and `cudaFuncSetAttribute` (#1432). Two bugs of its own are patched as well (a race on the index of the next pair, a window distance that is never set when the text has run out). On AMD cards it needs chipStar with #3105; without it a small alignment was wrong (#2853). Native Vulkan (W6400): in 11 sets with 1,137 pairs of 1 to 10,000 bases every distance and every alignment equals that of its CPU version, and no distance is above the optimum. Aligning 10,000 pairs of 1,000 bases takes 149 ms on the W6400 and 11 ms on a CPU with 24 threads; the CPU version stops early where the GPU version fills its whole table. Not run on the GTX 1650 yet.
- [HASEonGPU](https://github.com/ComputationalRadiationPhysics/haseongpu) CUDA (light amplification in laser crystals by Monte Carlo ray tracing, release 1.2, the last one with CUDA). chipStar has no cuRAND; a small stand-in for its MTGP32 and XORWOW generators gives the same numbers as NVIDIA's. Also needs rocThrust, `std::max` in one host function (#3200), a workaround for `__CUDA_ARCH__` in host code (#2960) and two patches for bugs of its own (threads that leave a block while others wait at a barrier, a `constexpr` function that clang rejects). Native Vulkan (W6400): four cases with the same random numbers per ray agree with a CPU version of the formulas within 4e-7, and two cases with 128,000 rays per sample within 2 standard errors. MPI is not built. 128 samples with 128,000 rays each take 2.9 s on the W6400, mostly in its double precision kernel, and 0.57 s on a CPU with 24 threads. Not run on the GTX 1650 yet.
- [BEAGLE](https://github.com/beagle-dev/beagle-lib) CUDA (likelihoods of evolutionary trees, used by BEAST and MrBayes; v4.2.0). Needs a one-line patch (it asks for compute capability 3.0, chipStar reports 2.0) and a header with CUDA driver API names that chipStar lacks (#3207), and the `float` form of `sincos` (#3206). Native Vulkan (W6400): 27 of 27 cases are right, with 4 to 256 states, derivatives and the BASTA model. In double precision the likelihoods equal those of its CPU version to all printed digits, one test of derivatives agrees within 1e-6. BASTA needs chipStar with #1883 and #3211, and a fix for a bug of BEAGLE's own (only some threads of a block reach a barrier). 100000 sites with 4 states take 8.1 ms, 25.1 ms on a CPU with 24 threads; 5000 sites with 61 states 38.8 ms and 45.5 ms. BASTA gradients were not tested. Not run on the GTX 1650 yet.
- [cuBool](https://github.com/SparseLinearAlgebra/cuBool) CUDA (sparse Boolean matrices and vectors, used for graph queries). Needs a small patch (two allocators name Thrust's CUDA headers, one `template` keyword is missing), a header that maps `cub/cub.cuh` to hipCUB ([#2687](https://github.com/CHIP-SPV/chipStar/issues/2687)), and a build without `--expt-extended-lambda` ([#3113](https://github.com/CHIP-SPV/chipStar/issues/3113)). Native Vulkan (W6400): the 70 GPU test cases that were run pass, among them matrix product, sum, Kronecker product, transpose and matrix times vector. The remaining large cases and most with managed memory were not run. The tests ran with limits on its waiting loops, which were never reached, and with a fix for a data race of cuBool's own in matrix times vector. Multiplying two matrices of size 100000 with 20 entries per row takes 47 ms, 1.50 s with its sequential CPU version; adding two of size 1000000 takes 33 ms and 0.51 s. Not run on the GTX 1650 yet.
- [warpcore](https://github.com/sleeepyjack/warpcore) CUDA (hash tables on the GPU, header only; `1a2fe03d`). Needs a patch: a header that maps `cub/cub.cuh` to hipCUB ([#2687](https://github.com/CHIP-SPV/chipStar/issues/2687)), a replacement for the vote functions of cooperative groups, and another way to keep its destructors on the host ([#2960](https://github.com/CHIP-SPV/chipStar/issues/2960)). The lock of its bucket list also had to be changed, because its waiting loop relied on the threads of a warp advancing independently. Native Vulkan (W6400): its four test programs, five examples and the cases compared with a CPU reference pass; two of the test programs ran only with an earlier version of the patch. With 839,040 pairs in a table filled to 80 % it inserts in 11 ms and looks up in 5 ms (one CPU thread: 48 and 20 ms). With 8 values per key it inserts in 15 ms and looks up in 7.6 ms (CPU: 27 and 4.2 ms, so lookup is slower than on the CPU). Not run on the GTX 1650 yet.
- [bellhopcuda](https://github.com/A-New-BellHope/bellhopcuda) CUDA (underwater acoustics, ray and beam tracing; `d28b2173`). Needs a few small replacement headers (`cuda/std/complex` and `cuda/std/atomic` do not compile with `cucc`) and no change to its own files. Its `.cpp` files must be compiled with the C++ compiler ([#3220](https://github.com/CHIP-SPV/chipStar/issues/3220)), which its CMake build does. Native Vulkan: on a CPU driver (lavapipe) 180 of 185 generated cases match the CPU version; in the other five one rounded `cos` or `sin` value decides on which side of a grid line a ray lands. On the W6400 11 of 11 cases match. It is slow there: 4.2 s for a case that one CPU thread does in 0.43 s. The larger examples were not run on the W6400, because each is a single launch that could exceed the card's limit of about 10 s. Not run on the GTX 1650 yet.
- [mfaktc](https://github.com/primesearch/mfaktc) CUDA (trial factoring of Mersenne numbers; `a0e80eae`). Needs a patch: C code in place of its PTX assembly, small C declarations of the CUDA functions for its `.c` files ([#3064](https://github.com/CHIP-SPV/chipStar/issues/3064)), and no check of the CUDA version ([#3222](https://github.com/CHIP-SPV/chipStar/issues/3222)). The patch also replaces shifts by more than the width of the type, which give 0 in PTX but are undefined in C; with them the GPU sieve lost about 30 % of the candidates on a CPU driver. Native Vulkan (W6400): all 16 kernels pass their self-test, on a few of its 2,867 cases; the GPU sieve loses no candidate in three configurations; a small search finds two factors, both checked separately. Searching M66362159 from 2^64 to 2^65 takes 19 s (267 GHz-days per day). Not run on the GTX 1650 yet.
- [fdtd3d](https://github.com/zer011b/fdtd3d) CUDA (electromagnetic waves, finite differences in time; `58ce2e70`). Needs a patch: `__CUDA_ARCH__` only in device code ([#2960](https://github.com/CHIP-SPV/chipStar/issues/2960)), and function pointers passed to kernels as integers. Its source and boundary callbacks on the GPU must be switched off: every call through a function pointer brings in about 60 functions, and the kernels become too large. Plane waves, PML and materials work. Native Vulkan (W6400): eight cases in 1D, 2D and 3D match the CPU version or the exact solution (largest difference 4.4e-6 in single precision). 50 steps on a 128^3 grid take 7.8 s (one CPU thread: 69 s). Not run on the GTX 1650 yet.
- [minimod](https://github.com/rsrice/gpa-minimod-artifacts) CUDA (seismic wave propagation, five variants of one stencil kernel; `fd6c6236`). No change to its kernels: `cucc` needs `--ptxas-options` removed ([#2962](https://github.com/CHIP-SPV/chipStar/issues/2962)) and one C file compiled as C++ ([#3064](https://github.com/CHIP-SPV/chipStar/issues/3064)); two fixes for its own bugs were added for the GPU runs. Its optional asynchronous copies do not build (no `cuda_pipeline.h`). Native Vulkan (W6400): the final fields of all five variants on 64^3 and 100^3 grids are identical to a CPU reference written for this test. 50 steps on a 436^3 grid take 2.0 to 2.2 s in the kernels of the 3D variants and 1.5 s in the 2.5D one. Not run on the GTX 1650 yet.
- [qsim](https://github.com/quantumlib/qsim) CUDA (quantum circuit simulator, v0.22.1). Builds with `hipcc` and with `cucc`. Needs a one-line patch for a bug of its own (a kernel reads past the end of its data). Native Vulkan (W6400): 53 cases of its CUDA tests pass, 4 were left out because they take over a minute. The amplitudes of circuits with 20 to 26 qubits differ from those of its CPU version by at most 1.8e-9. A circuit with 26 qubits takes 0.41 s, 1.26 s on a CPU with 24 threads. Not run on the GTX 1650 yet.
- [QuEST](https://github.com/QuEST-Kit/QuEST) HIP (simulator of quantum computers, v4.3.0, unchanged). Native Vulkan (W6400): 267 of its 279 test cases pass in double precision, mostly with 4 to 6 qubits; 12 were not run because they take about a minute or more. 34 selected cases pass in single precision. One case (`setQuregToPauliStrSum`) needs chipStar main of 2027-01-02 or later, before that the AMD driver could not compile its kernel (#3193). A circuit with 22 qubits takes 0.93 s, 1.35 s on a CPU with 24 threads, with equal results. Setting single amplitudes is slow (#3073). Not run on the GTX 1650 yet.
- [TNL](https://gitlab.com/tnl-project/tnl) HIP (Template Numerical Library: arrays, sorting, prefix sums, matrices; `d8dfd292`). Native Vulkan (W6400): 902 cases from 12 of its test programs pass (loops, reductions, prefix sums, bitonic sort and quicksort, dense and sparse matrices). Needs chipStar with #3198, without it a reduction was wrong because `tiled_partition::sync()` did nothing (#1330). Prefix sums, quicksort and one CSR variant ran with added limits for their waiting loops, and quicksort with a fix for a race of its own. Not run: sparse matrix times vector with complex numbers (#2863) and 5 cases that need several GB. Not run on the GTX 1650 yet.
- [ExaMiniMD](https://github.com/ECP-copa/ExaMiniMD) Kokkos HIP backend. Native Vulkan: on the W6400 and GTX 1650 the Lennard-Jones input matches the CPU build exactly at step 100 for all seven force/neighbor variants tested. Two SNAP inputs (64 tantalum and 256 tungsten atoms, 100 steps) match it on both cards: identical temperatures and energies, and positions, velocities and forces of every atom within 1e-12. The GTX 1650 needs a Kokkos patch that adds `__syncwarp()` after each step of `hip_intra_block_reduce_scan`, without which 64-bit-index scans are wrong and the energies are NaN (#2983). Needs a Kokkos 5 API patch, which also moves the buffers of its binary dump to host memory, and leaves out the unused HostSpace kernel instantiations. SNAP needs a compiler with the fix for #2985. On the small tantalum input the W6400 is slower than one CPU core (2.1 to 2.9 s against 1.0 s).
- [SPARTA](https://github.com/sparta/sparta) Kokkos HIP backend, needs the Kokkos patch above and `-pk kokkos gpu/aware no` without a GPU-aware MPI. Native Vulkan (W6400), built with only the kernel variants the inputs use, because compiling all of them needs more than 10 GB of memory: two free molecular flow and two collision inputs agree with the serial build, the collision counts within the spread of different random seeds. The first launch of its two main kernels compiles for 17 and 30 seconds. On a small input (27000 particles) the card is slower than one CPU core; about 2.5 times less GPU time was measured with the proposed changes for #3185 and #3177. Not usable on the GTX 1650 yet: the first run passed the 60 second limit, presumably while compiling.
- [ExaCA](https://github.com/LLNL/ExaCA) HIP through Kokkos, unpatched. Native Vulkan (W6400, GTX 1650): a directional solidification run (100^3 cells, one MPI rank) gives the same number of grains as the CPU and a nucleated fraction within 0.0004. 2.4 to 2.8% of the cells belong to a different grain, because ExaCA's result depends on thread order (1.4% with 8 CPU threads). 21 of 26 unit tests pass; one fails because the test reads device memory on the host, and four that use several MPI ranks crash.
- [Omega_h](https://github.com/SCOREC/omega_h) Kokkos HIP backend. Native Vulkan (W6400, GTX 1650): 36 of its 40 tests were run on both cards and pass, `2d_conserve` only with the accurate `log` of [#3171](https://github.com/CHIP-SPV/chipStar/issues/3171), because its last digit decides ties. The reference meshes for `2d_conserve` and coarsening come from a CPU build with an exactly rounded `cbrt`; with glibc's, the vertex counts differ. Not run: the large `warp`, `aniso` and `rc_field` cases (over a minute) and one test that is meant to abort. Needs a patch that flattens its constant tables of pointers for 3D edge swapping ([#3172](https://github.com/CHIP-SPV/chipStar/issues/3172)), and a compiler with the fix for [#3173](https://github.com/CHIP-SPV/chipStar/issues/3173), without which swapped elements are inverted on the GTX 1650. Compiling the kernels takes most of the time in the mesh test on the GTX 1650 (29 of 31 s). That test (`run_unit_mesh`) later hung the GTX 1650 twice, in runs that used a freshly filled compile cache; the cause is not known yet.
- [AthenaK](https://github.com/IAS-Astrophysics/athenak) Kokkos HIP backend, with its own Kokkos 4.7.2. Native Vulkan (W6400, GTX 1650): Sod and Brio-Wu shock tube output is identical to the CPU build, and the 3D MHD linear wave reports the same error norm. With Mesa 25.2.8 the W6400 needs `ACO_DEBUG=novn`, without which the history file totals are wrong (#2853); Mesa 25.3.5 does not need it. Viscosity, resistivity (#2987), super time stepping, shearing boxes (#3000) and the special-relativistic HLLC solver (#2999) do not compile yet. Needs a Kokkos CMake patch and `Kokkos_ENABLE_ROCTHRUST=OFF`.
- [Parthenon](https://github.com/parthenon-hpc-lab/parthenon) Kokkos HIP backend, with its own Kokkos 5.1.1. Native Vulkan (W6400, GTX 1650): the pi example (five refinement levels) and the Poisson example print the same results as the CPU build. The advection, sparse advection and Burgers examples do not run yet, because their flux kernels do not compile (#3000). Needs `Kokkos_ENABLE_ROCTHRUST=OFF` and, for the advection examples, separate `Min` and `Max` reductions instead of `MinMax` (#1740).
- [Laghos](https://github.com/CEED/Laghos) HIP through MFEM. Native Vulkan with the pending Vulkan fixes and an MFEM patch (no hipSPARSE/hipBLAS; two files left out): the GTX 1650 reproduces the README energies of runs 1 to 4 on one rank; so does the W6400.
- [Remhos](https://github.com/CEED/Remhos) HIP through MFEM. Native Vulkan (W6400, GTX 1650): four 2D remap/transport runs with `-d hip -ho 3 -lo 5 -fct 2` match the CPU run's final mass and mass loss to all printed digits. It uses the Laghos MFEM build; the source needs `std::max`/`std::min` instead of unqualified `max`/`min` in `remhos_lo.cpp`.
- [hypre](https://github.com/hypre-space/hypre) (v3.2.1) HIP, run through [AMG2023](https://github.com/LLNL/AMG2023). Native Vulkan on the W6400 with small patches to both and `ACO_DEBUG=novn`: problem 1 on a 10x10x10 grid converges to 1.7e-13 in 17 iterations (CPU build: 11). Without `ACO_DEBUG=novn` a Mesa ACO bug (#2853) raises that to 65. The GTX 1650 cannot run it yet: a rocPRIM kernel needs more shared memory than its 48 KB limit.
- [PIConGPU](https://github.com/ComputationalRadiationPhysics/picongpu) HIP through alpaka. The alpaka examples run on native Vulkan (W6400, GTX 1650) with a patch; PIConGPU's LWFA example (64x192x64 cells, 100 steps) runs on both, and the field energy, particle energy and macro-particle counts agree between the two GPUs to 3e-8 or better.
- [AMReX](https://github.com/AMReX-Codes/amrex) HIP. Native Vulkan (W6400, GTX 1650) on chipStar main with an app patch: HeatEquation matches the CPU and the particle tests pass except NeighborParticlesPureSoA (wrong on the GTX 1650) and DenseBins (at full size one kernel runs past the W6400's 10 s GPU timeout; 16 million items pass); WarpX builds and links, but its particle kernels make indirect calls that native Vulkan cannot run (#2947).
- [SeisSol](https://github.com/SeisSol/SeisSol) HIP. Native Vulkan (W6400, GTX 1650) runs elastic and plasticity test cases to the CPU result (within 4e-13); the dynamic rupture kernels do not load yet (#2864).
- [RAJAPerf](https://github.com/LLNL/RAJAPerf) HIP, configured with `-DRAJA_HIP_WAVESIZE=32`. Native Vulkan (W6400, GTX 1650) with a patch and https://github.com/CHIP-SPV/rocPRIM/pull/9: all 80 kernels build; 77 match the CPU checksums on both GPUs. The three offset view kernels are wrong (#2871).
- [Grid](https://github.com/paboyle/Grid) (lattice QCD) HIP. Native Vulkan (W6400, GTX 1650): eight programs on 8^4 lattices (plaquette, shifts, reunitarisation, Wilson and clover operators, Wilson solver) and two domain wall programs on 4^4 lattices match the CPU build; both solvers take the same number of iterations (16 and 112) to the same residual. Needs a small patch (+8/-5) that sets the warp size to 32, waits in `reduceBlock` for the other threads and makes one host-only function host-only, and stub headers for hipBLAS and hipFFT. Five library files with lexicographic Wilson or domain wall operators are not usable: four exceed SPIR-V's limit on result ids (67 to 175 MB per module) and one takes over ten minutes to compile, so the domain wall programs use a cut-down operator file without the propagator contractions. Wilson Dslash in double precision: on 16^4 the kernel takes 1.52 ms on the GTX 1650 against 1.50 ms with native CUDA; on 8^4 the time spent per launch outside the kernel dominates, 16.6 against 43.0 Gflop/s (W6400: 23.3 on 8^4, 72 to 76 on 16^4).
- [QUDA](https://github.com/lattice/quda) HIP. Native Vulkan does not build yet: 12 of 122 kernel files crash the compiler (#1740, #1741, #1739, #2877), and its math library dependencies have to be patched out.

## Getting Started

Quickest way to get started is by using a prebuilt Docker container. Please refer to [Docker README](docker/docker.md)
If you want to build everything yourself, you can follow a detailed [Getting Started](docs/Getting_Started.md)

## Development Status and Maturity

While chipStar 1.4 can already be used to run various large HPC applications successfully, it is still heavily in development mode with plenty of known issues and unimplemented features. There are also known low-performance optimizations that are still to be done. However, we consider chipStar ready for wider-range testing and welcome community contributions in form of reproducible bug reports and good quality pull requests.

Release notes for [1.4](docs/release_notes/chipStar_1.4.rst), [1.3](docs/release_notes/chipStar_1.3.rst), [1.2](docs/release_notes/chipStar_1.2.rst), [1.1](docs/release_notes/chipStar_1.1.rst), [1.0](docs/release_notes/chipStar_1.0.rst) and [0.9](docs/release_notes/release-0.9.txt).

## Prerequisites

* Cmake >= 3.20.0
* Clang and LLVM 21, 22, 23 (plus an experimental `latest` option tracking the maintained [chipStar-llvm-23](https://github.com/CHIP-SPV/llvm-project/tree/chipStar-llvm-23) branch)
  * Can be installed, for example, by adding the [LLVM's Debian/Ubuntu repository](https://apt.llvm.org/) and installing packages 'clang-21 llvm-21 clang-tools-21'.
  * For the best results, build Clang/LLVM with the chipStar patches applied (from `llvm-patches/llvm-<version>/`). See below for a scripted way to build and install the patched versions.
* SPIRV-LLVM-Translator from a branch matching the LLVM major version:
  (e.g. llvm\_release\_210 for LLVM 21, llvm\_release\_220 for LLVM 22)
,  [llvm-spirv](https://github.com/KhronosGroup/SPIRV-LLVM-Translator).
  * Make sure the built llvm-spirv binary is installed into the same path as clang binary, otherwise clang might find and use a different llvm-spirv, leading to errors.
* SPIRV-Tools and SPIRV-Headers:
  * If available on the system, the system installation will be used
  * If not found, the submodules will be automatically initialized and built when needed

### Compiling Clang, LLVM and SPIRV-LLVM-Translator

It's recommended to build LLVM with the chipStar patches applied (a few fixes not yet in the upstream release branches).
For this you can use a script included in the chipStar repository:

```bash
./scripts/configure_llvm.sh
Usage: ./scripts/configure_llvm.sh --version <version> --install-dir <dir> --link-type static/dynamic(default) [--variant translator|native] [--with-binutils [path]] [--configure-only] [-N]
--version: LLVM version 21, 22, 23, or latest (experimental, tracks the maintained chipStar-llvm-23 branch, no patches)
--install-dir: installation directory
--link-type: static or dynamic (default: dynamic)

./scripts/configure_llvm.sh --version 22 --install-dir /opt/install/llvm/22.0
cd llvm-project/llvm/build_22
make -j 16
<sudo> make install
```

Or you can do the steps manually (clone the release branches, apply the patches from `llvm-patches/llvm-<version>/`, then build):

```bash
git clone --depth 1 https://github.com/llvm/llvm-project.git -b release/22.x
cd llvm-project
for p in /path/to/chipStar/llvm-patches/llvm-22/llvm/*.patch; do git apply "$p"; done
cd llvm/projects
git clone --depth 1 https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git -b llvm_release_220
cd SPIRV-LLVM-Translator
for p in /path/to/chipStar/llvm-patches/llvm-22/spirv-translator/*.patch; do git apply "$p"; done
cd ../../..

# DLLVM_ENABLE_PROJECTS="clang;openmp" OpenMP is optional but many apps use it
# DLLVM_TARGETS_TO_BUILD Speed up compilation by building only the necessary CPU host target
# CMAKE_INSTALL_PREFIX Where to install LLVM

cmake -S llvm -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="clang;openmp" \
  -DLLVM_TARGETS_TO_BUILD=X86 \
  -DCMAKE_INSTALL_PREFIX=$HOME/local/llvm-22
make -C build -j8 all install
```

### OpenCL Backend

  * An OpenCL 2.0 or 3.0 driver with at least the following features supported:
    * Coarse-grained buffer shared virtual memory (SVM)
    * SPIR-V input
    * Generic address space
    * Program scope variables
  * Further OpenCL extensions or features might be needed depending on the compiled CUDA/HIP application. For example, to support warp-primitives, the OpenCL driver should support also additional subgroup features such as shuffles, ballots and [cl_intel_required_subgroup_size]( https://registry.khronos.org/OpenCL/extensions/intel,/cl_intel_required_subgroup_size.html).

### Level Zero Backend

  * [Intel Compute Runtime](https://github.com/intel/compute-runtime) or [oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html)
  * [oneAPI Level Zero Loader](https://github.com/oneapi-src/level-zero/releases)
* For HIP-SYCL and HIP-MKL Interoperability: [oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html)

### Vulkan Backend

The native Vulkan backend (`-DCHIP_USE_NATIVE_VULKAN_SPIRV=ON`, LLVM 24+, a Vulkan 1.3 driver) needs libclc built for `spirv64-unknown-vulkan` and installed into the LLVM prefix as `share/clc/spirv64-unknown-vulkan/libclc.bc`. With `P` set to the LLVM install prefix:

```bash
cmake -S llvm-project/libclc -B build-libclc-vk -G Ninja \
  -DLLVM_DIR="$P/lib/cmake/llvm" \
  -DLLVM_DEFAULT_TARGET_TRIPLE=spirv64-unknown-vulkan \
  -DCMAKE_CLC_COMPILER="$P/bin/clang" \
  -DCMAKE_AR="$P/bin/llvm-ar" -DCMAKE_RANLIB="$P/bin/llvm-ranlib" \
  -DCMAKE_INSTALL_PREFIX="$P"
ninja -C build-libclc-vk install
```

`CMAKE_AR`/`CMAKE_RANLIB` are required on macOS, where Apple's `ar` drops the bitcode members and the build silently installs an empty `libclc.bc` (about 2 KB instead of about 3 MB). This is temporary until libclc picks LLVM's archiver itself ([llvm-project#236409](https://github.com/llvm/llvm-project/issues/236409)).

## Downloading Sources

You can download and unpack the latest released source package or clone the development branch via git. We aim to keep the `main` development branch stable, but it might have stability issues during the development cycle.

To clone the sources from Github:

```bash
git clone https://github.com/CHIP-SPV/chipStar.git
cd chipStar
git submodule update --init --recursive
```

## Building and Installing

```bash
mkdir build && cd build

# LLVM_CONFIG_BIN is optional if LLVM can be found in PATH or if not using a version-sufficed
# binary (for example, llvm-config-19)

cmake .. \
    -DLLVM_CONFIG_BIN=/path/to/llvm-config
    -DCMAKE_INSTALL_PREFIX=/path/to/install
make all build_tests install -j8
```

NOTE: If you don't have libOpenCL.so (for example from the `ocl-icd-opencl-dev` package), but only libOpenCL.so.1 installed, CMake fails to find it and disables the OpenCL backend. This [issue](https://github.com/CHIP-SPV/chipStar/issues/542) describes a workaround.

### Build Options

#### `CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS` (default: `ON`)

Controls whether chipStar emits program-scope (SPIR-V `CrossWorkgroup`) global
variables for device-side features that require them:

* device-side dynamic memory allocation (`malloc`/`free`, backed by the
  `__chipspv_device_heap` global), and
* `clock()` / `clock64()` / `wall_clock()` / `wall_clock64()` (backed by the
  `__chip_clk_counter` global).

Program-scope globals are initialized at module load through shadow kernels, and
some OpenCL drivers (for example rusticl/radeonsi) cannot consume them at all
([#1279](https://github.com/CHIP-SPV/chipStar/issues/1279)). Disabling this
option omits those globals, which avoids their per-module initialization
overhead ([#582](https://github.com/CHIP-SPV/chipStar/issues/582)) and restores
compatibility with such drivers, at the following cost:

* device-side `malloc`/`free` become unavailable, and
* `clock*` / `wall_clock*` remain callable but return `0`.

To build with these features disabled:

```bash
cmake .. -DCHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS=OFF ...
```

### Building on ARM + Mali

To build chipStar for use with an ARM Mali G52 GPU, use these steps:

1) build LLVM and SPIRV-LLVM-Translator as described above

2) build chipStar with -DCHIP_MALI_GPU_WORKAROUNDS=ON cmake option

There are some limitations - kernels using double type will not work,
and kernels using subgroups may not work.

Note that chipStar relies on the proprietary OpenCL implementation
provided by ARM. We have successfully managed to compile and run
chipStar with an Odroid N2 device, using Ubuntu 22.04.2 LTS,
with driver version OpenCL 3.0 v1.r40p0-01eac0.

### Building on RISC-V + PowerVR

To build chipStar for use with a PowerVR GPU, the default steps can be followed.
There is an automatic workaround applied for an [issue](https://github.com/CHIP-SPV/chipStar/pull/828) in PowerVR's OpenCL implementation.

There are some limitations: kernels using double type will not work,
kernels using subgroups may not work, you may also run into unexpected
OpenCL errors like CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST and
other issues.

Note that chipStar relies on the proprietary OpenCL implementation
provided by Imagination Technologies. We have successfully managed to
compile and run chipStar with a VisionFive2 device, using VisionFive2's
pre-built Debian image 202403, driver version 1.19. Other SBCs may require
additional workarounds.

## Running Unit Tests

There's a script `check.py` which can be used to run unit tests and which filters out known failing tests for different platforms. Its usage is as follows.

```bash
BUILD_DIR={path to build directory. Make sure that build_tests target has been built}

BACKEND={opencl/level0}
^ Which backend/driver/platform you wish to test:
"opencl" = Intel OpenCL runtime, "level0" = Intel LevelZero runtime 

DEVICE={cpu,igpu,dgpu,pocl}         # What kind of device to test.
^ This selects the expected test pass lists.
  'igpu' is a Intel Iris Xe iGPU, 'dgpu' a typical recent Intel dGPU such as Data Center GPU Max series or an Arc.

export CHIP_PLATFORM=N         # If there are multiple OpenCL platforms present on the system, selects which one to use.

You can always verify which device is being used by chipStar by:
CHIP_LOGLEVEL=info ./build/hipInfo
```

```
python3 $SOURCE_DIR/scripts/check.py $BUILD_DIR $DEVICE $BACKEND
```

Please refer to the [user documentation](docs/Using.md) for instructions on how to use the installed chipStar to build CUDA/HIP programs.

## Tools

chipStar includes several utility tools for working with SPIR-V binaries and OpenCL compilation. These tools are built as part of the chipStar build process and installed in the `bin` directory.

### SPIR-V Extractor Tool

The `spirv-extractor` tool extracts and validates SPIR-V binaries from HIP fatbinaries.

#### Usage

```bash
spirv-extractor [--check-for-doubles] [--validate] [-o <output_filename>] [-h] <fatbinary_path> [<additional_args>...]
```

#### Options

- `--check-for-doubles`: Check if SPIR-V uses double precision and skip test if so
- `--validate`: Perform comprehensive SPIR-V verification (syntax) and validation (spec compliance)
- `-o <filename>`: Output SPIR-V to specified file (both binary .spv and text .txt formats)
- `-h`: Show help message

#### Examples

Extract SPIR-V from a fatbinary and display as text:
```bash
./build/bin/spirv-extractor my_kernel.fatbin
```

Extract and save SPIR-V to files:
```bash
./build/bin/spirv-extractor -o kernel.spv my_kernel.fatbin
```

Validate SPIR-V compliance:
```bash
./build/bin/spirv-extractor --validate my_kernel.fatbin
```

Check for double precision usage (used internally by test framework):
```bash
./build/bin/spirv-extractor --check-for-doubles my_kernel.fatbin
```

The validation feature performs both SPIR-V specification validation and HIP-specific constraint checking, including verification of memory models, execution models, capabilities, and other requirements for HIP kernel compatibility.

### OpenCL SPIR-V Compiler Tool

The `opencl-spirv-compiler` tool compiles SPIR-V binaries or assembly files using the OpenCL runtime to generate device-specific binaries.

#### Usage

```bash
opencl-spirv-compiler <file(s) or directory>
```

#### Features

- Accepts both SPIR-V binary files (.spv) and SPIR-V assembly files (.spvasm)
- Automatically detects file type using the `file` command
- Can process individual files or entire directories recursively
- Generates device-specific binary files with `_device.bin` suffix
- Provides detailed error messages including OpenCL build logs

#### Examples

Compile a single SPIR-V binary:
```bash
./build/bin/opencl-spirv-compiler kernel.spv
```

Compile a SPIR-V assembly file:
```bash
./build/bin/opencl-spirv-compiler kernel.spvasm
```

Process all SPIR-V files in a directory:
```bash
./build/bin/opencl-spirv-compiler /path/to/spirv/files/
```

The tool will create output files with the naming pattern `<input_filename>_device.bin` containing the compiled device-specific binary code.

## Environment Variables

```bash
CHIP_BE=<opencl/level0>                         # Selects the backend to use. If both Level Zero and OpenCL are available, Level Zero is used by default
CHIP_PLATFORM=<N>                               # If there are multiple platforms present on the system, selects which one to use. Defaults to 0
CHIP_DEVICE=<N>                                 # If there are multiple devices present on the system, selects which one to use. Defaults to 0
CHIP_DEVICE_TYPE=<gpu/cpu/accel/fpga/pocl> or empty  # Selects which type of device to use. Cannot be used with CHIP_PLATFORM/CHIP_DEVICE. Defaults to empty.
CHIP_LOGLEVEL=<trace/debug/info/warn/err/crit>  # Sets the log level. trace/debug need a Debug build; other builds default to warn
CHIP_DUMP_SPIRV=<ON/OFF(default)>               # Dumps the generated SPIR-V code to a file
CHIP_DUMP_PROCESSED_SPIRV=/path/to/dir          # Dumps processed SPIR-V binaries to the given directory (for debugging)
CHIP_JIT_FLAGS=<flags>                          # Additional JIT flags
CHIP_L0_COLLECT_EVENTS_TIMEOUT=<N(30s default)> # Timeout in seconds for collecting Level Zero events
CHIP_L0_EVENT_TIMEOUT=<N(0 default)             # Timeout in seconds for how long Level Zero should wait on an event before timing out
CHIP_SKIP_UNINIT=<ON/OFF(default)>              # If enabled, skips chipStar's exit handling at program termination
CHIP_FAST_SHUFFLE=<ON(default)/OFF>             # Lowers __shfl, __shfl_up and __shfl_down by a constant lane offset to register-move shuffles on Level Zero and on OpenCL GPUs with cl_intel_subgroups and cl_khr_subgroup_non_uniform_vote. OFF, and every other device, keeps the indexed shuffle
CHIP_MODULE_CACHE_DIR=/path/to/desired/dir      # Module/Program cache dir. Defaults to $HOME/.cache/chipStar, if caching is undesired, set to empty string i.e. export CHIP_MODULE_CACHE_DIR=
CHIP_VERIFY_MODE=<off/failures/all>             # Controls LLVM IR and SPIR-V verification output during compilation. 'off' disables verification, 'failures' (default) shows table only when SPIR-V validation fails, 'all' always shows the verification table
```

Example:
```bash
╭─pvelesko@cupcake ~
╰─$ clinfo -l
Platform #0: Intel(R) OpenCL Graphics
 `-- Device #0: Intel(R) Arc(TM) A380 Graphics
Platform #1: Intel(R) OpenCL Graphics
 `-- Device #0: Intel(R) UHD Graphics 770
```

Based on these values, if we want to run on OpenCL iGPU:
```bash
export CHIP_BE=opencl
export CHIP_PLATFORM=1
export CHIP_DEVICE=0
```

*NOTE: Level Zero doesn't have a clinfo equivalent. Normally if you have more than one Level Zero device, there will only be a single platform so set CHIP_PLATFORM=0 and then CHIP_DEVICE to the device you want to use.*
*You can check the name of the device by running a sample which prints the name such as `build/samples/0_MatrixMultiply/MatrixMultiply`

### Module Cache

Compiled device binaries are cached under `CHIP_MODULE_CACHE_DIR` (default
`$HOME/.cache/chipStar`). The cache key covers the SPIR-V, the option strings
the driver receives, the linked device-library modules, device identity, the
set of libraries the runtime loaded during initialization (so upgrading or
`LD_LIBRARY_PATH`-swapping the driver or the Intel Graphics Compiler
invalidates entries, even when the driver version string does not change),
and compiler-relevant environment variables. Known limitations:

* Intel Compute Runtime settings supplied through an `igdrcl.config` /
  `neo.config` file in the working directory are **not** part of the key.
  Note NEO reads that file *instead of* the environment when it exists, so
  the same variable set via the file and via the environment produce
  different driver behavior with the file route invisible to the cache. If
  you use these files, disable the cache or clear it when changing them.
* Library observation uses `/proc/self/maps` (Linux only), and only sees
  libraries loaded during chipStar's backend initialization. If the
  application initializes OpenCL or Level Zero itself before the first HIP
  call, the compiler identity degrades to a fixed token and a
  compiler-only upgrade will not invalidate the cache (a warning is logged).

## Troubleshooting

### Clang++ Cannot Find libstdc++ When Building chipStar

This occurs often when the latest installed GCC version doesn't include libstdc++, and Clang++ by default chooses the latest found one regardless, and ends up failing to link C++ programs. The problem is discussed [here](https://discourse.llvm.org/t/add-gcc-install-dir-deprecate-gcc-toolchain-and-remove-gcc-install-prefix/65091/14).

The issue can be resolved by defining a Clang++ [configuration file](https://clang.llvm.org/docs/UsersManual.html#configuration-files) which forces the GCC to what we want. Example:

```bash
echo --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 > ~/local/llvm-19/bin/x86_64-unknown-linux-gnu-clang++.cfg
```

### Missing Double Precision Support

When running the tests on OpenCL devices which do not support double precision floats,
there will be multiple tests that will error out.

It might be possible to enable software emulation of double precision floats for
Intel iGPUs by setting [two environment variables](https://github.com/intel/compute-runtime/blob/master/opencl/doc/FAQ.md#feature-double-precision-emulation-fp64) to make kernels using doubles work but with the major
overhead of software emulation:

```bash
export IGC_EnableDPEmulation=1
export OverrideDefaultFP64Settings=1
```

If you device does not support emulation, you can skip these tests providing `-DSKIP_TESTS_WITH_DOUBLES=ON` option at cmake configure time.
