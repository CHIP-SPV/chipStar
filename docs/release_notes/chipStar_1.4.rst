********************************
 Release Notes for chipStar 1.4
********************************

========
Overview
========

v1.4 is a major release with approximately 1200 commits (about 450 merged pull requests) since v1.3.0. The headline is a new, experimental Vulkan backend that targets GPUs from every vendor: Apple Silicon on macOS, AMD, Intel and NVIDIA. Most of the other work in this release was driven by running real applications on chipStar: OpenMM, Kokkos, Zero-RK, OpenSn and libCEED, plus the HeCBench benchmark suite. The other main changes are LLVM 23 support, managed memory backed by shared USM on Level Zero and OpenCL, a large round of device library and warp intrinsic correctness fixes, and much more robust runtime startup and shutdown.

===========================
Experimental Vulkan Backend
===========================

The new Vulkan backend lets chipStar target GPUs from every vendor: Apple Silicon on macOS, AMD, Intel and NVIDIA.

The Vulkan backend is experimental. It is not part of the default chipStar build:

- It needs a custom LLVM compiler, a fork with Vulkan SPIR-V backend changes that are not upstream yet: `pvelesko/llvm-project <https://github.com/pvelesko/llvm-project/tree/vulkan-main-recommit-2026-10-macos>`__, branch ``vulkan-main-recommit-2026-10-macos``. It does not work with a stock LLVM release
- It is a separate chipStar build, configured with ``-DCHIP_USE_NATIVE_VULKAN_SPIRV=ON`` against that compiler. That build compiles device code for Vulkan only, so Level Zero and OpenCL users keep using a regular build
- It needs a Vulkan 1.3 driver and libclc built for ``spirv64-unknown-vulkan`` (see the README)

What works today:

- Runs on Apple M4 (KosmicKrisp), AMD Radeon W6400, Intel Arc B570 and NVIDIA GTX 1650, selected with ``CHIP_BE=vulkan``
- The HIP unit test suite (about 1500 tests per GPU) runs in CI on all four GPUs. Only 5 to 6 tests are excluded specifically for Vulkan on the Linux GPUs, and 30 on the Apple M4
- Real workloads run: of the 425 `HeCBench <https://github.com/zjin-lcf/HeCBench>`__ HIP benchmarks, 298 build and pass their own result checks on the AMD W6400, 319 on the Intel Arc B570 and 323 on the NVIDIA GTX 1650. These counts are from a sweep on 2026-11-09; many Vulkan fixes have landed since
- Managed memory, stream callbacks, ``hipStreamWaitEvent`` on the GPU, device ``printf`` and ``assert``, ``clock64()`` and graphs
- Large grids are launched in several submits so long kernels do not trip driver watchdogs, and a lost device is reported as an error instead of hanging

Expect missing features, performance gaps and bugs. Please report them as issues.

===================
Application Support
===================

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
OpenMM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Upstream `OpenMM <https://github.com/openmm/openmm>`__ runs on chipStar through its HIP platform, with no chipStar-specific changes. Its full test suite passes in single, mixed and double precision on Intel Arc B570, and it runs on Aurora (Intel Data Center GPU Max)
- Fixes that came from OpenMM: HIPRTC accepts separated ``-D NAME`` / ``-I DIR`` and ``-ffp-contract=<mode>``, the HIPRTC cache is keyed on the full compile command, ``hipFuncGetAttribute`` is implemented, device ``std::is_convertible`` matches the host, ``==``/``!=`` on rank-1 HIP vectors, accurate ``__sinf`` unless ``CHIP_FAST_MATH``, and a workaround for ``sitofp i1`` being lowered to +1.0 by both SPIR-V producers

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Kokkos
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Fixes for the `Kokkos <https://github.com/kokkos/kokkos>`__ HIP backend, driven by the Trilinos STK port: HIP graph fixes needed by ``Kokkos::Graph``, managed memory backed by shared USM, device-side assertion messages reported on stderr, and correct ``hipHostGetDevicePointer`` offsets

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Zero-RK
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- `Zero-RK <https://github.com/llnl/zero-rk>`__ (LLNL chemical kinetics) is built and tested on every Intel GPU CI run and on Aurora. CI runs five of its GPU code paths and compares them against the CPU reference

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
OpenSn
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- `OpenSn <https://github.com/Open-Sn/opensn>`__ (radiation transport) builds with its HIP backend and runs its strong-scaling case in Intel GPU CI and on Aurora

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
libCEED
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- `libCEED <https://github.com/CEED/libCEED>`__ is now built from upstream instead of the CHIP-SPV fork, with its HIP backends tested in CI

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
HeCBench
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- `HeCBench <https://github.com/zjin-lcf/HeCBench>`__ was used to find and fix many Vulkan backend bugs in this release; see the Vulkan section for how many of its benchmarks run

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Porting CUDA and CMake projects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- New ``cucc`` compiler wrapper lets CMake projects that use the CUDA language build on chipStar, including separable compilation
- New `chipStdPar <https://github.com/CHIP-SPV/chipStdPar>`__ runs C++17 parallel STL algorithms on the GPU through rocThrust, without ``clang --hipstdpar``
- New `chipRCCL <https://github.com/CHIP-SPV/chipRCCL>`__ provides the NCCL/RCCL API for single-process applications

====================
New Platform Support
====================

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
macOS GPUs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Apple Silicon GPUs run through the experimental Vulkan backend on the KosmicKrisp driver (Mesa on Metal)
- CI now tests macOS on the GPU, in addition to PoCL on the CPU
- Apple's OpenCL.framework is no longer picked up as the OpenCL library

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
RISC-V
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- chipStar runs on RISC-V CPUs through PoCL. CI runs the unit tests on a SpacemiT K3 board (8 X100 rv64gcv cores) with LLVM 23

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
ARM Mali / Yocto
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Yocto cross compilation support
- Default warp size of 8 for Mali builds (``CHIP_MALI_GPU_WORKAROUNDS``), portable KHR subgroup shuffles

===================
Supported Libraries
===================

``install_chipstar.py`` installs chipStar together with supported CHIP-SPV library ports. New in this release are `chipRCCL <https://github.com/CHIP-SPV/chipRCCL>`__ and `chipStdPar <https://github.com/CHIP-SPV/chipStdPar>`__. The libraries from v1.3 (rocPRIM, hipCUB, rocThrust, rocRAND, hipRAND, rocSPARSE, hipSPARSE, hipMM and the H4I MKL-based hipBLAS, hipFFT and hipSOLVER) remain supported.

==========================
LLVM and HIP Compatibility
==========================

- Added support for LLVM 23; dropped LLVM 20
- User device code targets SPIR-V 1.3 on LLVM 23
- LLVM patches are organized per LLVM version, and the LLVM 23 build is pinned to ``llvmorg-23.1.2``
- Passes adapted to LLVM 24 API removals
- chipStar no longer emits broken device debug info
- Several upstream SPIR-V producer bugs are worked around with chipStar LLVM passes instead of LLVM patches (duplicate phi predecessors, ``sitofp i1``, ``llvm.memmove``, ``llvm.{u,s}mul.with.overflow``, ``llvm.llround``/``llvm.llrint``, 8 and 16 bit atomics, ``atomicrmw fmin``/``fmax``)

=============================
Build and Project Integration
=============================

- ``cmake --install --prefix`` and ``DESTDIR`` install everything under the given prefix
- Loader-relative install RPATHs for samples and ``libhiprtc``
- ``hip-config.cmake`` resolves ``hipcc`` statically, finds Vulkan when built with it, and exports ``hiprtc::hiprtc``
- A ``libhiprtc.so`` stub and ``rocm_version.h`` are installed for HIP 7 consumers
- ``hipcc`` supports install prefixes containing spaces and routes ``-fopenmp-simd`` to the host compile only
- Incremental builds now rebuild exactly what changed: all build inputs are declared, and the commit hash is no longer baked into ``hip_version.h``
- SPIRV-Tools is pinned to a commit instead of ``main``

=============================
New Features and API Coverage
=============================

- Implemented ``hipModuleLoad`` (file-based loader), the occupancy queries and ``hipFuncGetAttribute``
- ``hipModuleGetGlobal`` prepares device variables, returns ``hipErrorNotFound`` and fills the size
- ``hipHostRegister`` allocates lazily and supports Level Zero external pointer import
- Device cache config get/set round-trips
- ``hipDeviceAttributeHostNativeAtomicSupported`` is exposed
- Opt-in over-cap single allocations with ``CHIP_UNRESTRICTED_ALLOC_SIZE``
- Device-side assertion messages are reported on stderr

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Managed Memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Level Zero and OpenCL back ``hipMallocManaged`` with shared USM
- ``hipMemRangeGetAttribute`` answers the coherency mode for every tracked allocation

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Device Globals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Device globals can be lowered to kernel arguments, so programs no longer need program-scope globals (``CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS`` gates the old path)
- Program-scope variable initialization is consolidated into one kernel and parallelized

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Warp and Subgroup Intrinsics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Device ``warpSize`` is the run-time subgroup width
- Width-parameterized and masked warp shuffles, ``__half``/``__half2`` shuffle overloads
- ``__all``, ``__ballot`` and ``__shfl_xor`` fixes for partial and 64-wide warps
- ``__syncwarp`` and ``__syncthreads`` now order local and global memory

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
HIP Graphs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Fixes needed by ``Kokkos::Graph``, capture of work forked onto other streams, unschedulable graphs rejected at instantiation
- ``hipGraphDestroyNode`` removes the node and its edges; ``hipGraphGetEdges`` honours the array capacity

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
HIPRTC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Compilation cache keyed on the compiler version, preprocessed sources, toolchain files and environment overrides
- Accepts ``-ffast-math``, ``-munsafe-fp-atomics``, ``-ffp-contract=<mode>`` and separated ``-D NAME`` / ``-I DIR``

===========
Performance
===========

- Level Zero: one immediate command list per hardware queue, cached indirect access, small device allocations kept out of NEO's USM pools
- OpenCL: O(1) idle-stream launch path
- ``findQueue`` is O(1); ``__byte_perm`` is inlined

=================
Notable Bug Fixes
=================

- Device math: dozens of fixes, including ``__funnelshift_*``, ``__urhadd``, ``__sad``/``__usad``, ``norm``/``rnorm``, ``__float2half_rd``, ``cyl_bessel_i1``, ``__sinf`` precision, OCML class tests, ``atomicInc``/``atomicDec``, ``atomicMax<unsigned>``, and fp16/bf16 comparison NaN handling
- Device library adds long double math, integral overloads required by C++, and the missing ``<cmath>`` C libcalls
- Default stream semantics: ``hipStreamSynchronize(0)`` waits for other blocking streams, and legacy and per-thread default streams are ordered against each other
- ``hipMemset`` fixes for offsets inside allocations, registered host memory and mapped host allocations
- Runtime startup and shutdown: no more double deletes, heap corruption or crashes at exit; failed initialization and failed module builds now return errors instead of crashing
- Level Zero and OpenCL event, marker and command list lifetime fixes (``hipEventDestroy`` leak, event re-record crash, ``hipStreamQuery`` polling)
- ``hipcc`` static-library RDC kernels link (drops ``--offload-arch`` for SPIR-V)

=================
Submodule Updates
=================

- HIP: restore ``hipPointerAttribute_t::memoryType``, ``HIP_CLANG_PATH`` export guard
- HIPCC: SPIR-V offload fixes, ``-fopenmp-simd`` routing, compiler path decoupled from ``HIP_CLANG_PATH``, escaped include paths
- hip-tests: many MathsTest reference and test robustness fixes; MathsTest cases are registered with ctest (``check.py --math-tests``)
- ROCm-Device-Libs: class-test and ``i1`` Bessel fixes, correct incremental rebuilds

==============
Full Changelog
==============

For the complete list of changes, see:

::

  git log v1.3.0..v1.4.0
