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

#ifndef HIP_COMMON_HH
#define HIP_COMMON_HH

#include "chipStarConfig.hh"
#include "SPIRVFuncInfo.hh"

#include <map>
#include <set>
#include <vector>
#include <stdint.h>
#include <string>
#include <memory>
#include <unordered_set>
#include <utility>
#include <sstream>
#include <algorithm>
#include <iostream>
#include <mutex>
#include <queue>
#include <stack>

using SPVFunctionInfoMap = std::map<std::string, std::shared_ptr<SPVFuncInfo>>;

struct SPVModuleInfo {
  SPVFunctionInfoMap FuncInfoMap;

  /// Set to true if the module is known not to have indirect global
  /// buffer accesses (IGBA) in any kernel.
  bool HasNoIGBAs = false;

  /// Why the device compiler could not compile a kernel of the module, which
  /// then fails to load (Vulkan: "__hipspv_error: <message>" entry points).
  std::string BuildError;
};

// Processing done before analysis.
bool preprocessSPIRV(const char *Bytes, size_t NumBytes,
                     bool PreventNameDemangling, std::vector<uint32_t> &Dst);
bool analyzeSPIRV(uint32_t *Stream, size_t NumWords, SPVModuleInfo &ModuleInfo);
// Processing done after analysis.
bool postprocessSPIRV(std::vector<uint32_t> &Binary);

/// A prefix given to lowered global scope device variables. No shadow kernel
/// name may start with it.
constexpr char ChipVarPrefix[] = "__chip_var_addr_";
/// A prefix used for a shadow kernel used for querying device
/// variable properties.
constexpr char ChipVarInfoPrefix[] = "__chip_var_info_";
/// A prefix used for a shadow kernel used for binding storage to
/// device variables.
constexpr char ChipVarBindPrefix[] = "__chip_var_bind_";
/// A prefix used for a shadow kernel used for initializing device
/// variables.
constexpr char ChipVarInitPrefix[] = "__chip_var_init_";
/// The name of a single combined shadow kernel that initializes ALL
/// host-accessible program-scope variables in one launch. Emitted (in the
/// program-scope-globals lowering) instead of per-variable init kernels to
/// avoid O(N) single-work-item kernel launches. See issue #582.
constexpr char ChipVarInitAllName[] = "__chip_var_init_all";
/// A structure to where properties of a device variable are written.
/// CHIPVarInfo[0]: Size in bytes.
/// CHIPVarInfo[1]: Requested alignment.
/// CHIPVarInfo[2]: Zero if variable has no initializer. Otherwise
/// ChipVarInitGridStride if its init kernel runs on any 1-D launch geometry,
/// ChipVarInitHostFill if the runtime zeroes it instead of the init kernel, or
/// another non-zero value if it must run on a single work item.
using CHIPVarInfo = int64_t[3];
constexpr int64_t ChipVarInitGridStride = 2;
constexpr int64_t ChipVarInitHostFill = 3;
/// Zero initializers at least this large are filled by the runtime.
constexpr uint64_t ChipVarFillThreshold = 64 * 1024 * 1024;

/// The name of the shadow kernel responsible for resetting host-inaccessible
/// global device variables (e.g. static local variables in device code).
constexpr char ChipNonSymbolResetKernelName[] = "__chip_reset_non_symbols";

/// The prefix for global-scope variables in SPIR-V modules for carrying
/// information about "spilled" arguments
///
/// see HipKernelArgSpiller.cpp for details. Full name of such
/// variables is '<ChipSpilledArgsVarPrefix><kernel-name>'
constexpr char ChipSpilledArgsVarPrefix[] = "__chip_spilled_args_";

/// The prefix for global-scope annotation variables recording which device
/// globals feed a kernel's implicit trailing DeviceGlobal arguments
/// (globals-as-kernel-args lowering, used when program-scope globals are
/// disabled). The variable '<ChipGVarArgPrefix><kernel-name>' holds the
/// NUL-separated original global names in trailing-argument order. See
/// HipGlobalVariables.cpp for details.
constexpr char ChipGVarArgPrefix[] = "__chip_gvararg_";

/// The prefix for global-scope annotation variables describing the image and
/// sampler kernel arguments that HipTextureLowering appends for texture handles
/// stored in byval struct arguments. The i32 array '<ChipTexByvalPrefix>
/// <kernel-name>' holds (image arg index, byval arg index, byte offset)
/// triples; the sampler argument follows its image argument.
constexpr char ChipTexByvalPrefix[] = "__chip_texbyval_";
/// Name prefix of those arguments, followed by the global's name; the Vulkan
/// runtime reads it back from the storage buffer names.
constexpr char ChipDevGlobalArgPrefix[] = "__chip_dg_";
/// Name prefix of the Vulkan kernel arguments carrying a pointer field of a
/// by-value argument: "<prefix><argument number>_<byte offset>".
constexpr char ChipArgFieldPrefix[] = "__chip_argfield_";
/// Name prefix of the hidden Vulkan kernel argument holding the large private
/// arrays moved out of the kernel: "<prefix><bytes per invocation>".
constexpr char ChipVulkanLocalMemPrefix[] = "__chip_localmem_";
/// Name of the hidden Vulkan kernel argument describing the slice of the grid
/// a dispatch runs: first block x, y, z, then grid size x, y, z.
constexpr char ChipVulkanSliceArg[] = "__chip_slice";
/// A kernel whose private arrays total more than this has those of at least
/// ChipVulkanLocalMemMinArrayBytes moved (the Intel ANV scratch budget is 8 KB
/// per invocation).
constexpr unsigned ChipVulkanLocalMemTriggerBytes = 4096;
constexpr unsigned ChipVulkanLocalMemMinArrayBytes = 1024;
/// Nothing moves above this many bytes per invocation.
constexpr unsigned ChipVulkanLocalMemMaxBytes = 64 * 1024;
/// A launch of a kernel with moved arrays is split so that the arrays of one
/// submit's threads fit in this many bytes.
constexpr unsigned ChipVulkanLocalMemSubmitBytes = 256u << 20;
/// A Vulkan launch of more threads than this starts out split into submits of
/// this many.
constexpr unsigned ChipVulkanMaxThreadsPerSubmit = 1 << 16;
/// Threads of the slice a kernel's first Vulkan launch times.
constexpr unsigned ChipVulkanProbeThreads = 1 << 10;
/// Compile-time size of each `extern __shared__` array in Vulkan kernels; the
/// runtime resizes it per launch with a specialization constant.
constexpr unsigned ChipVulkanDynSharedBytes = 64 * 1024;
/// Name prefix of the Vulkan `extern __shared__` array; HipVulkanRetypeArrays
/// appends the kernel name.
constexpr char ChipVulkanDynSharedName[] = "__chip_dyn_shared";

/// The name of a global variable which indicates, when non-zero, if
/// the abort() function was called by a kernel.
constexpr char ChipDeviceAbortFlagName[] = "__chipspv_abort_called";

/// The name of a global variable which holds the message of a failed
/// device-side assertion (__chipspv_abort_msg in include/hip/spirv_hip.hh),
/// and the byte offset of its NUL-terminated text: the bytes before the text
/// hold the claim word with which the device picks a single writer.
constexpr char ChipDeviceAbortMsgName[] = "__chipspv_abort_msg";
constexpr size_t ChipDeviceAbortMsgTextOffset = sizeof(int);

/// The name of a global variable which is the device heap.
constexpr char ChipDeviceHeapName[] = "__chipspv_device_heap";

#endif
