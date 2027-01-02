//===- HipGlobalVariables.cpp ---------------------------------------------===//
//
// Part of the chipStar Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// In HIP, __constant__ global scope variables in the device code can be accessed
// via a host API. Features and capabilities include:
//
// * Reading and writing the variables,
// * querying their size,
// * taking addresses of them and
// * passing the taken addresses to kernels (Note: HIP exclusive)
//
// This API can be implemented in Level Zero with zeModuleGetGlobalPointer API function.
// However, OpenCL does not have a corresponding API function. There is a non-public Intel extension,
// clGetDeviceGlobalVariablePointerINTEL, which brings the functionality of zeModuleGetGlobalPointer,
// but an address acquired by this API extension and being passed to kernels was tested to not work
// (possibly a bug in Intel’s OpenCL implementation). Nonetheless, use of the vendor extension would
// not be portable. Our implementation is designed such that it does not rely on vendor extensions
// and thus making it portable to various OpenCL drivers in addition to LZ. The implementation
// requires the OpenCL 2.0 coarse grained SVM capability from the OpenCL implementation.
//
// In OpenCL, constant objects in global scope are immutable in contrast to HIP and CUDA where they
// can be modified. Using constant global scope objects would block us from modifying them. This
// aspect has been already covered in the upstreamed HIP-Clang by mapping HIP/CUDA __constant__
// address space objects to global address space in OpenCL, or more specifically
// - the CrossWorkGroup address space of the SPIR-V specification.
//
// (c) 2022 Parmance for Argonne National Laboratory
// (c) 2023 chipStar developers
//===----------------------------------------------------------------------===//




#include "HipGlobalVariables.h"

#include "LLVMSPIRV.h"
#include "../src/common.hh"

#include "llvm/IR/InstIterator.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include "PassPluginCompat.h"

#define DEBUG_TYPE "hip-lower-gv"

using namespace llvm;

namespace {

using GVarMapT = std::map<GlobalVariable *, GlobalVariable *>;
using Const2InstMapT = std::map<Constant *, Instruction *>;

// SPIR-V address spaces.
constexpr unsigned SpirvCrossWorkGroupAS = SPIRV_CROSSWORKGROUP_AS;
constexpr unsigned SpirvUniformConstantAS = SPIRV_UNIFORMCONSTANT_AS;
constexpr unsigned SpirvWorkgroupAS = SPIRV_WORKGROUP_AS;

// Create kernel function stub, returns its return instruction.
static Instruction *createKernelStub(Module &M, StringRef Name,
                                     ArrayRef<Type *> ArgTypes = {}) {
  Function *F = cast<Function>(
      M.getOrInsertFunction(
           Name,
           FunctionType::get(Type::getVoidTy(M.getContext()), ArgTypes, false))
          .getCallee());
  // If this is a new function, set it up; otherwise, reuse the existing stub.
  if (F->empty()) {
    F->setCallingConv(CallingConv::SPIR_KERNEL);
    // HIP-CLang marks kernels hidden. Do the same here for consistency.
    F->setVisibility(GlobalValue::HiddenVisibility);
    // Mark the function as externally used to prevent it from being removed by GlobalDCEPass
    F->setLinkage(GlobalValue::ExternalLinkage);
    BasicBlock *BB = BasicBlock::Create(M.getContext(), "entry", F);
    IRBuilder<> B(BB);
    return B.CreateRetVoid();
  }
  // Reuse existing function: insert before its return instruction.
  BasicBlock &entry = F->getEntryBlock();
  if (auto *ret = dyn_cast<ReturnInst>(entry.getTerminator()))
    return ret;
  // No return found: append one at end.
  IRBuilder<> B(&entry);
  return B.CreateRetVoid();
}

/// True if the runtime zeroes GVar instead of the init kernel.
static bool isHostFilled(const GlobalVariable *GVar) {
  return GVar->hasInitializer() && GVar->getInitializer()->isNullValue() &&
         GVar->getParent()->getDataLayout().getTypeStoreSize(
             GVar->getValueType()) >= ChipVarFillThreshold;
}

// Emit a shadow kernel for relaying properties about the original variable.
static void emitGlobalVarInfoShadowKernel(Module &M,
                                          const GlobalVariable *GVar) {
  // For original global variable in pseudo code:
  //
  //   SomeType Foo = SomeInit;
  //
  // Emit the following shadow kernel in pseudo code:
  //
  //   SomeType* <ChipVarPrefix>Foo; // *1
  //   void <ChipVarInfoPrefix>Foo(int64_t *info) {
  //     info[0] = sizeof(Foo);      // In bytes.
  //     info[1] = alignof(Foo);     // In bytes.
  //     info[2] = 0, ChipVarInitGridStride or ChipVarInitHostFill;
  //   }
  //
  // *1: Emitted by emitIndirectGlobalVariable().

  auto Name = std::string(ChipVarInfoPrefix) + GVar->getName().str();
  IRBuilder<> Builder(createKernelStub(
#if LLVM_VERSION_MAJOR > 17
      M, Name, {PointerType::get(M.getContext(), SpirvCrossWorkGroupAS)}));
#else
      M, Name, {Type::getInt64PtrTy(M.getContext(), SpirvCrossWorkGroupAS)}));
#endif

  const auto &DL = M.getDataLayout();
  auto *InfoArg = Builder.GetInsertBlock()->getParent()->getArg(0);

  // info[0] = sizeof(Foo);
  auto Size = DL.getTypeStoreSize(GVar->getValueType());
  Builder.CreateStore(Builder.getInt64(Size), InfoArg);

  // info[1] = alignof(Foo);
  uint64_t Alignment = GVar->getAlign().valueOrOne().value();
  Value *Ptr =
      Builder.CreateConstInBoundsGEP1_64(Builder.getInt64Ty(), InfoArg, 1);
  Builder.CreateStore(Builder.getInt64(Alignment), Ptr);

  // info[2] = 0, ChipVarInitGridStride or ChipVarInitHostFill;
  int64_t InitKind = !GVar->hasInitializer() ? 0
                     : isHostFilled(GVar)    ? ChipVarInitHostFill
                                             : ChipVarInitGridStride;
  Ptr = Builder.CreateConstInBoundsGEP1_64(Builder.getInt64Ty(), InfoArg, 2);
  Builder.CreateStore(Builder.getInt64(InitKind), Ptr);
}

// Emit a shadow kernel for setting the transformed global variable to point to
// the actual allocation.
static void emitGlobalVarBindShadowKernel(Module &M, GlobalVariable *GVar,
                                          const GlobalVariable *OriginalGVar) {
  // For original global variable in pseudo code:
  //
  //   SomeType Foo = SomeInit;
  //
  // Emit the following shadow kernel in pseudo code:
  //
  //   SomeType* <ChipVarPrefix>Foo; // *1
  //   void<ChipVarBindPrefix><GVar-name>(void *buffer) {
  //     <ChipVarPrefix>Foo = (SomeType *)buffer;
  //   }
  //
  // *1: Emitted by emitIndirectGlobalVariable().

  auto Name = std::string(ChipVarBindPrefix) + OriginalGVar->getName().str();
  IRBuilder<> Builder(createKernelStub(
#if LLVM_VERSION_MAJOR > 17
      M, Name, {PointerType::get(M.getContext(), SpirvCrossWorkGroupAS)}));
#else
      M, Name, {Type::getInt8PtrTy(M.getContext(), SpirvCrossWorkGroupAS)}));
#endif

  Value *BindArg = Builder.GetInsertBlock()->getParent()->getArg(0);
  // GVar is now i64; convert the pointer argument to i64 before storing.
  Value *AddrAsInt = Builder.CreatePtrToInt(BindArg,
                                            Type::getInt64Ty(M.getContext()));
  Builder.CreateStore(AddrAsInt, GVar);
}

/// get_global_id(0) and get_global_size(0) of an init kernel.
struct WorkItemIds {
  Value *Gid;
  Value *Gsz;
};

static Value *emitWorkItemCall(Module &M, IRBuilder<> &B, StringRef Name) {
  auto *FTy = FunctionType::get(B.getInt64Ty(), {B.getInt32Ty()}, false);
  auto *F = dyn_cast<Function>(M.getOrInsertFunction(Name, FTy).getCallee());
  if (!F || F->getFunctionType() != FTy)
    report_fatal_error(Twine(Name) + " is not declared as i64(i32)",
                       /*GenCrashDiag=*/false);
  F->setCallingConv(CallingConv::SPIR_FUNC);
  CallInst *Call = B.CreateCall(F, {B.getInt32(0)});
  Call->setCallingConv(CallingConv::SPIR_FUNC);
  return Call;
}

/// Emit at the start of the kernel so the ids dominate every init loop.
static WorkItemIds emitWorkItemIds(Module &M, IRBuilder<> &B) {
  return {emitWorkItemCall(M, B, "_Z13get_global_idj"),
          emitWorkItemCall(M, B, "_Z15get_global_sizej")};
}

/// The widest integer the init loop can copy a Size byte variable in.
static IntegerType *getInitElemType(LLVMContext &C, uint64_t Size,
                                    uint64_t Alignment) {
  if (Size % 8 == 0 && Alignment >= 8)
    return Type::getInt64Ty(C);
  if (Size % 4 == 0 && Alignment >= 4)
    return Type::getInt32Ty(C);
  return Type::getInt8Ty(C);
}

/// Emit `for (i = gid; i < N; i += gsize) Dst[i] = Src ? Src[i] : 0;`.
static void emitGridStrideInitLoop(IRBuilder<> &Builder, const WorkItemIds &Ids,
                                   Value *Dst, GlobalVariable *Src,
                                   uint64_t Size, uint64_t Alignment) {
  Type *ElemTy = getInitElemType(Builder.getContext(), Size, Alignment);
  uint64_t ElemSize = ElemTy->getIntegerBitWidth() / 8;

  BasicBlock *Pre = Builder.GetInsertBlock();
  Function *F = Pre->getParent();
  BasicBlock *Cont =
      Pre->splitBasicBlock(Builder.GetInsertPoint(), "gvinit.cont");
  Pre->getTerminator()->eraseFromParent();
  BasicBlock *Check =
      BasicBlock::Create(F->getContext(), "gvinit.check", F, Cont);
  BasicBlock *Body =
      BasicBlock::Create(F->getContext(), "gvinit.body", F, Cont);

  IRBuilder<> B(Pre);
  B.CreateBr(Check);
  B.SetInsertPoint(Check);
  PHINode *Idx = B.CreatePHI(B.getInt64Ty(), 2, "gvinit.i");
  Idx->addIncoming(Ids.Gid, Pre);
  B.CreateCondBr(B.CreateICmpULT(Idx, B.getInt64(Size / ElemSize)), Body, Cont);

  B.SetInsertPoint(Body);
  Value *Val = Constant::getNullValue(ElemTy);
  if (Src) {
    Type *ArrTy = ArrayType::get(ElemTy, Size / ElemSize);
    Value *P = Src->getValueType() == ArrTy
                   ? B.CreateInBoundsGEP(ArrTy, Src, {B.getInt64(0), Idx})
                   : B.CreateGEP(ElemTy, Src, Idx);
    Val = B.CreateAlignedLoad(ElemTy, P, Align(ElemSize));
  }
  B.CreateAlignedStore(Val, B.CreateGEP(ElemTy, Dst, Idx), Align(ElemSize));
  Idx->addIncoming(B.CreateAdd(Idx, Ids.Gsz, "gvinit.next"), Body);
  B.CreateBr(Check);

  Builder.SetInsertPoint(Cont, Cont->getFirstInsertionPt());
}

// Returns a constant expression rewritten as instructions if needed.
//
// Global variable references found in the GVarMap are replaced with a load from
// the mapped pointer value.  New instructions will be added at Builder's
// current insertion point.
static Value *expandConstant(Constant *C, GVarMapT &GVarMap,
                             IRBuilder<> &Builder, Const2InstMapT &InsnCache) {
  if (InsnCache.count(C)) return InsnCache[C];

  if (isa<ConstantData>(C)) return C;

  if (auto *CA = dyn_cast<ConstantAggregate>(C)) {
    SmallVector<Value *, 4> Ops;
    bool AnyOpExpanded = false;
    for (Value *Op : CA->operand_values()) {
      Value *V =
          expandConstant(cast<Constant>(Op), GVarMap, Builder, InsnCache);
      Ops.push_back(V);
      AnyOpExpanded |= !isa<Constant>(V);
    }

    if (!AnyOpExpanded) return CA;

    // Rebuild the aggregate element by element from the expanded operands.
    Value *Agg = PoisonValue::get(CA->getType());
    for (unsigned I = 0; I < Ops.size(); ++I)
      Agg = isa<VectorType>(CA->getType())
                ? Builder.CreateInsertElement(Agg, Ops[I], I)
                : Builder.CreateInsertValue(Agg, Ops[I], I);
    InsnCache[CA] = cast<Instruction>(Agg);
    return Agg;
  }

  if (auto *GVar = dyn_cast<GlobalVariable>(C)) {
    if (GVarMap.count(GVar)) {
      // Replace with i64 load + inttoptr. The new GVar stores a device
      // address as i64.
      auto *NewGVar = GVarMap[GVar];
      auto *LD = Builder.CreateLoad(NewGVar->getValueType(), NewGVar);
      auto *PtrAS = PointerType::get(C->getContext(), SpirvCrossWorkGroupAS);
      auto *AsPtr = cast<Instruction>(Builder.CreateIntToPtr(LD, PtrAS));
      InsnCache[GVar] = AsPtr;
      return AsPtr;
    }
    return GVar;
  }

  if (auto *CE = dyn_cast<ConstantExpr>(C)) {
    SmallVector<Value *, 4> Ops;  // Collect potentially expanded operands.
    bool AnyOpExpanded = false;
    for (Value *Op : CE->operand_values()) {
      Value *V =
          expandConstant(cast<Constant>(Op), GVarMap, Builder, InsnCache);
      Ops.push_back(V);
      AnyOpExpanded |= !isa<Constant>(V);
    }

    if (!AnyOpExpanded) return CE;

    auto *AsInsn = Builder.Insert(CE->getAsInstruction());
    // Replace constant operands with expanded ones.
    for (auto &U : AsInsn->operands()) U.set(Ops[U.getOperandNo()]);
    InsnCache[CE] = AsInsn;
    return AsInsn;
  }

  llvm_unreachable("Unexpected constant kind.");
}

/// Create initializer value for emitGlobalVarInitShadowKernel that can be
/// used as the source (a pointer) of the initializing copy: an array of the
/// elements the init loop copies.
static GlobalVariable *createCopyableValue(Module &M, Constant *Initializer,
                                           uint64_t Size,
                                           MaybeAlign Alignment) {
  Type *ElemTy = getInitElemType(M.getContext(), Size,
                                 Alignment.valueOrOne().value());
  uint64_t ElemSize = ElemTy->getIntegerBitWidth() / 8;
  // Vulkan reads the source as typed elements; other targets keep the bytes.
  if (Triple(M.getTargetTriple()).getEnvironmentName() == "shadervulkan") {
    SmallVector<Constant *> Elems;
    for (uint64_t I = 0; I < Size / ElemSize; ++I)
      Elems.push_back(ConstantFoldLoadFromConst(
          Initializer, ElemTy, APInt(64, I * ElemSize), M.getDataLayout()));
    if (!is_contained(Elems, nullptr))
      Initializer =
          ConstantArray::get(ArrayType::get(ElemTy, Elems.size()), Elems);
  }
  // Name does not really matter but having <ChipVarPrefix> prefix in it we can
  // distinguish chipStar emitted values from source code originated ones and
  // handle them correctly.
  auto Name = std::string(ChipVarPrefix) + "_initializer";
  auto *InitValue = new GlobalVariable(
      M, Initializer->getType(), /* IsConstant = */ true,
      GlobalValue::PrivateLinkage, Initializer, Name, nullptr,
      GlobalValue::NotThreadLocal, SpirvUniformConstantAS);
  // The destination's alignment, so the copy loop can read wide elements.
  InitValue->setAlignment(Alignment);
  return InitValue;
}

static bool hasNoRuntimeConstants(Constant *C, const GVarMapT &GVarMap) {
  if (auto *GVar = dyn_cast<GlobalVariable>(C))
    // Is it a global variable to be lowered here?
    return GVarMap.count(GVar) == 0;

  if (C->isManifestConstant())
    return true;

  if (auto *CE = dyn_cast<ConstantExpr>(C)) {
    for (Value *Op : CE->operand_values())
      if (!hasNoRuntimeConstants(cast<Constant>(Op), GVarMap))
        return false;
    return true;
  }

  if (auto *CA = dyn_cast<ConstantAggregate>(C)) {
    for (Value *Op : CA->operand_values())
      if (!hasNoRuntimeConstants(cast<Constant>(Op), GVarMap))
        return false;
    return true;
  }

  return false; // Default answer if we can't fully analyze the constant.
}

// Emit the initialization IR for a single global variable at the Builder's
// current insertion point (inside a shadow kernel body). See #582: this body
// is shared by the per-variable init shadow kernel and the single combined
// init kernel.
static void emitGlobalVarInitBody(Module &M, IRBuilder<> &Builder,
                                  const WorkItemIds &Ids, GlobalVariable *GVar,
                                  GlobalVariable *OriginalGVar,
                                  GVarMapT &GVarMap) {
  // For original global variable in pseudo code:
  //
  //   SomeType Foo = SomeInit;
  //
  // A) Emit a loop partitioned across the work items of the launch:
  //     for (i = gid; i < sizeof(SomeType) / sizeof(E); i += gsize)
  //       ((E *)<ChipVarPrefix>Foo)[i] = SomeInit is zero ? 0 : ((E *)&Foo)[i];
  //
  // B) Emit (fallback for initializers referencing other lowered variables
  //    whose addresses are resolved at runtime):
  //     *<ChipVarPrefix>Foo = SomeInit;
  //    This alternative should be avoided as it may lead to bad native
  //    code-gen.
  //
  // <ChipVarPrefix>Foo (i.e. GVar) is emitted by emitIndirectGlobalVariable().

  assert(GVar->getValueType()->isIntegerTy(64));
  assert(OriginalGVar->hasInitializer());

  // Nothing to write, and Vulkan cannot store an undef struct holding a pointer.
  if (isa<UndefValue>(OriginalGVar->getInitializer()))
    return;

  // GVar is i64; load and convert to pointer.
  auto *PtrAS = PointerType::get(M.getContext(), SpirvCrossWorkGroupAS);

  if (hasNoRuntimeConstants(OriginalGVar->getInitializer(), GVarMap)) {
    // Emit A)
    // <ChipVarPrefix>Foo
    Value *AddrInt = Builder.CreateLoad(GVar->getValueType(), GVar);
    Value *Ptr = Builder.CreateIntToPtr(AddrInt, PtrAS);

    auto Alignment = OriginalGVar->getAlign();
    auto Size =
        M.getDataLayout().getTypeStoreSize(OriginalGVar->getValueType());
    // Mesa compiles a byte table copy in time quadratic in the element count;
    // the buffer behind a Vulkan variable is aligned for words.
    if (Triple(M.getTargetTriple()).getEnvironmentName() == "shadervulkan" &&
        Size % 4 == 0)
      Alignment = std::max(Alignment.valueOrOne(), Align(Size % 8 ? 4 : 8));
    Constant *Init = OriginalGVar->getInitializer();
    GlobalVariable *InitSrc =
        Init->isNullValue() ? nullptr
                            : createCopyableValue(M, Init, Size, Alignment);
    emitGridStrideInitLoop(Builder, Ids, Ptr, InitSrc, Size,
                           Alignment.valueOrOne().value());
    return;
  }

  // Emit B)

  // Initializers are constant expressions.  If they have references to a global
  // variables we are going to replace with load instructions so we need to
  // rewrite the constant expression as a sequence of instructions.
  LLVM_DEBUG(dbgs() << "May have runtime constants: " << *OriginalGVar << "\n");

  // B) stores the whole value, so only work item 0 runs it.
  Instruction *Rest = &*Builder.GetInsertPoint();
  Builder.SetInsertPoint(SplitBlockAndInsertIfThen(
      Builder.CreateICmpEQ(Ids.Gid, Builder.getInt64(0)), Rest, false));
  Const2InstMapT Cache;
  Value *Init =
      expandConstant(OriginalGVar->getInitializer(), GVarMap, Builder, Cache);

  // *<ChipVarPrefix>Foo
  Value *AddrInt = Builder.CreateLoad(GVar->getValueType(), GVar);
  Value *Ptr = Builder.CreateIntToPtr(AddrInt, PtrAS);

  // *<ChipVarPrefix>Foo = SomeInit;
  Builder.CreateStore(Init, Ptr);
  Builder.SetInsertPoint(Rest);
}

// Emit a per-variable shadow kernel for initializing the global variable.
// Emitted in the globals-as-kernel-args (rusticl) lowering, where each init
// kernel is later reworked to take the storage address as an argument.
static void emitGlobalVarInitShadowKernel(Module &M, GlobalVariable *GVar,
                                          GlobalVariable *OriginalGVar,
                                          GVarMapT GVarMap) {
  auto Name = std::string(ChipVarInitPrefix) + OriginalGVar->getName().str();
  IRBuilder<> Builder(createKernelStub(M, Name, {}));
  WorkItemIds Ids = emitWorkItemIds(M, Builder);
  emitGlobalVarInitBody(M, Builder, Ids, GVar, OriginalGVar, GVarMap);
}

// Emit a single combined shadow kernel that initializes ALL host-accessible
// program-scope variables in one kernel launch. This avoids the O(N) launch
// overhead of launching one single-work-item init kernel per variable (#582).
// The InitVars are (lowered-i64-GVar, original-GVar) pairs; the caller has
// already filtered out variables without initializers, the host-filled ones
// and the special device-heap-null case. Returns true if a kernel was emitted.
static bool emitCombinedGlobalVarInitKernel(
    Module &M,
    ArrayRef<std::pair<GlobalVariable *, GlobalVariable *>> InitVars,
    GVarMapT &GVarMap) {
  if (InitVars.empty())
    return false;
  IRBuilder<> Builder(createKernelStub(M, ChipVarInitAllName, {}));
  WorkItemIds Ids = emitWorkItemIds(M, Builder);
  for (auto &Pair : InitVars)
    emitGlobalVarInitBody(M, Builder, Ids, Pair.first, Pair.second, GVarMap);
  return true;
}

static bool shouldLower(const GlobalVariable &GVar) {
  if (!GVar.hasName()) return false;

#if LLVM_VERSION_MAJOR < 19
  if (GVar.getName().startswith(ChipVarPrefix))
#else
  if (GVar.getName().starts_with(ChipVarPrefix))
#endif
    return false;  // Already lowered.

  // __chipspv_device_heap is a pointer-typed global from the device malloc
  // bitcode. It may not be externally_initialized (the bitcode defines it as a
  // regular global), but we still need to lower it to i64 so clspv can handle
  // it. Accept it by name regardless of externally_initialized.
  bool IsDeviceHeap = (GVar.getName() == ChipDeviceHeapName);

  // All host accessible global device variables are marked to be externally
  // initialized. For templated variables, we allow COMDAT linkage.
  if (!IsDeviceHeap && !GVar.isExternallyInitialized()) {
    LLVM_DEBUG(dbgs() << "Skipping variable " << GVar.getName()
                      << " - not externally initialized\n");
    return false;
  }

  // String literals get an unnamed_addr attribute, we know by it to
  // skip them. The device heap may also get local_unnamed_addr from -O3
  // when it has no users in the module, but we still need to lower it.
  if (!IsDeviceHeap && GVar.hasAtLeastLocalUnnamedAddr()) {
    LLVM_DEBUG(dbgs() << "Skipping variable " << GVar.getName()
                      << " - has unnamed_addr\n");
    return false;
  }

  // Only objects in cross-workgroup address space are considered. LLVM IR
  // straight out from the HIP-Clang does not have objects in constant address
  // space so we don't look for them.
  if (GVar.getAddressSpace() != SpirvCrossWorkGroupAS) {
    LLVM_DEBUG(dbgs() << "Skipping variable " << GVar.getName() 
                      << " - wrong address space: " << GVar.getAddressSpace() << "\n");
    return false;
  }

  // Catch globals with unexpected attributes.
  assert(!GVar.isThreadLocal());

  LLVM_DEBUG(dbgs() << "Lowering variable " << GVar.getName() 
                    << " - hasInitializer=" << GVar.hasInitializer() << "\n");
  return true;
}

static void findInstructionUsesImpl(Use &U, std::vector<Use *> &Uses,
                                    std::set<Use *> &Visited) {
  if (Visited.count(&U))
    return;
  Visited.insert(&U);

  assert(isa<Constant>(*U));
  if (isa<Instruction>(U.getUser())) {
    Uses.push_back(&U);
    return;
  }
  if (isa<Constant>(U.getUser())) {
    for (auto &U : U.getUser()->uses())
      findInstructionUsesImpl(U, Uses, Visited);
    return;
  }

  // Catch other user kinds - we may need to process them (somewhere but not
  // here).
  llvm_unreachable("Unexpected user kind.");
}

// Return list of non-constant leaf use edges whose users are instructions.
static std::vector<Use *> findInstructionUses(GlobalVariable *GVar) {
  std::vector<Use *> Uses;
  std::set<Use *> Visited;
  for (auto &U : GVar->uses())
    findInstructionUsesImpl(U, Uses, Visited);
  return Uses;
}

static void replaceGlobalVariableUses(GVarMapT &GVarMap) {
  std::map<Function *, Const2InstMapT> Fn2InsnCache;
  std::map<Function *, std::unique_ptr<IRBuilder<>>> Fn2Builder;

  auto getBuilder = [&Fn2Builder](Function *F) -> IRBuilder<> & {
    auto &BuilderPtr = Fn2Builder[F];
    if (!BuilderPtr) {
      auto &E = F->getEntryBlock();
      auto InsPt = E.getFirstInsertionPt();
      // Put insertion point after allocas. SPIRV-LLVM translator panics (or at
      // least used to) if all allocas are not put in the entry block as the
      // first instructions.
      while (isa<AllocaInst>(*InsPt)) InsPt = std::next(InsPt);
      BuilderPtr = std::make_unique<IRBuilder<>>(&E, InsPt);
    }
    return *BuilderPtr;
  };

  for (auto pair : GVarMap) {
    GlobalVariable *Old = pair.first;
    GlobalVariable *New = pair.second;
    LLVM_DEBUG(dbgs() << "Replace: " << Old->getName() << "\n";
               dbgs() << "   with: load from" << New->getName() << "\n";);
    for (auto *U : findInstructionUses(Old)) {
      auto *IUser = cast<Instruction>(U->getUser());
      auto *FnUser = IUser->getParent()->getParent();
      auto &Builder = getBuilder(FnUser);
      auto &Cache = Fn2InsnCache[FnUser];
      LLVM_DEBUG(dbgs() << "in user: "; IUser->print(dbgs()); dbgs() << "\n";);
      Value *V = expandConstant(cast<Constant>(*U), GVarMap, Builder, Cache);
      U->set(V);
    }
  }
}

static void eraseMappedGlobalVariables(GVarMapT &GVarMap) {
  for (auto &pair : GVarMap) {
    auto *OldGVar = pair.first;
    if (OldGVar->hasNUses(0) ||
        // There might still be constantExpr users but no instructions should
        // depend on them.
        findInstructionUses(OldGVar).size() == 0) {
      removeFromUsedLists(*OldGVar->getParent(),
                          [&](Constant *C) { return C == OldGVar; });
      OldGVar->replaceAllUsesWith(PoisonValue::get(OldGVar->getType()));
      OldGVar->eraseFromParent();
    } else
      // A non-instruction and non-constantExpr user?
      llvm_unreachable("Original variable still has uses!");
  }
}

static GlobalVariable *emitIndirectGlobalVariable(Module &M,
                                                  GlobalVariable *GVar) {
  // Create new global variable as i64 (stores a device address).
  // Using i64 instead of pointer avoids issues with clspv's SPIR-V generation
  // for cross-workgroup pointers. The i64 value is converted to/from pointer
  // via inttoptr/ptrtoint at use sites.
  assert(GVar->hasName());
  auto NewGVarName = std::string(ChipVarPrefix) + GVar->getName().str();
  auto *I64Ty = Type::getInt64Ty(M.getContext());
  GlobalVariable *NewGVar = new GlobalVariable(
      M, I64Ty, /*isConstant=*/false, GVar->getLinkage(),
      ConstantInt::get(I64Ty, 0), NewGVarName, (GlobalVariable *)nullptr,
      GVar->getThreadLocalMode(), SpirvCrossWorkGroupAS,
      /*isExternallyInitialized=*/true);
  // Mirror HIP-Clang's hidden visibility; LLVM requires default on local
  // linkage.
  if (!NewGVar->hasLocalLinkage())
    NewGVar->setVisibility(GlobalValue::HiddenVisibility);

  // Transfer debug info.
  SmallVector<DIGlobalVariableExpression *, 1> DIExprs;
  GVar->getDebugInfo(DIExprs);
  for (auto *DI : DIExprs) NewGVar->addDebugInfo(DI);

  return NewGVar;
}

static GVarMapT emitIndirectGlobalVariables(Module &M) {
  GVarMapT GVarMap;
  for (GlobalVariable &GVar : M.globals())
    if (shouldLower(GVar)) {
      auto *NewGVar = emitIndirectGlobalVariable(M, &GVar);
      GVarMap.insert(std::make_pair(&GVar, NewGVar));
    }
  return GVarMap;
}

// Returns true if C takes the address of a global variable in GVarMap.
static bool refersToLoweredGlobal(Constant *C, const GVarMapT &GVarMap) {
  if (auto *GVar = dyn_cast<GlobalVariable>(C))
    return GVarMap.count(GVar);
  if (!isa<ConstantExpr>(C) && !isa<ConstantAggregate>(C))
    return false;
  return any_of(C->operand_values(), [&](Value *Op) {
    return refersToLoweredGlobal(cast<Constant>(Op), GVarMap);
  });
}

// Find global device variables that are not host accessible but which should be
// reinitialized on hipDeviceReset() call - for example, static local variables.
static std::vector<GlobalVariable *>
findResettableNonSymbolGVs(Module &M, const GVarMapT &GVarMap) {
  std::vector<GlobalVariable *> Result;
  for (GlobalVariable &GV : M.globals()) {
    if (GV.hasSection()) // Non-user defined variable - e.g. llvm.used
                         // intrinsic.
      continue;
    if (GVarMap.count(&GV))
      continue;
    // So far, all host-inaccessible global device variables either has a COMDAT
    // section or lacks the externally_initialized attribute.
    if (GV.isExternallyInitialized() && !GV.hasComdat())
      continue;
    if (!GV.hasInitializer() || isa<UndefValue>(GV.getInitializer()))
      continue;
    // A constant needs the reset kernel only to learn a lowered global's address.
    if (GV.isConstant() && !refersToLoweredGlobal(GV.getInitializer(), GVarMap))
      continue;
    if (GV.getAddressSpace() == SpirvWorkgroupAS)
      continue;
    LLVM_DEBUG(dbgs() << "Host-inaccessible resettable GV: " << GV);
    Result.push_back(&GV);
  }
  return Result;
}

// Emit a kernel for resetting GVs back to their initialization value.
// Returns true if any code emitted and false otherwise.
bool emitNonSymbolInitializerKernel(const std::vector<GlobalVariable *> GVs,
                                    Module &M, const GVarMapT &GVarMap) {
  if (GVs.empty())
    return false;
  IRBuilder<> Builder(createKernelStub(M, ChipNonSymbolResetKernelName));
  for (auto *GV : GVs) {
    assert(GV->hasInitializer());
    Builder.CreateStore(GV->getInitializer(), GV);
    // A lowered global's address is known only at runtime, via the store above.
    if (refersToLoweredGlobal(GV->getInitializer(), GVarMap)) {
      GV->setInitializer(Constant::getNullValue(GV->getValueType()));
      GV->setConstant(false);
    }
  }
  return true;
}

// ===========================================================================
// rusticl/radeonsi path: lower device globals to implicit kernel arguments.
//
// Some OpenCL drivers (rusticl/radeonsi on Mesa/ACO) cannot consume
// program-scope CrossWorkgroup globals. The default lowering above leaves an
// i64 `__chip_var_addr_<name>` address holder which trips them. Here we run a
// post-transform that removes those globals and instead passes each global's
// device address as an implicit trailing kernel pointer argument:
//
//   * every kernel that loads `__chip_var_addr_<G>` gets a trailing
//     `i8 addrspace(1)*` parameter per distinct G it uses; the load is replaced
//     by ptrtoint(param).
//   * a `__chip_gvararg_<kernel>` annotation (NUL-separated original global
//     names, in parameter order) tells the runtime which global feeds each
//     trailing arg. spirv.cc strips this annotation before the driver sees it.
//   * the `__chip_var_init_<G>` shadow kernel is reworked to take the storage
//     address as its argument (instead of reading the global), and the
//     `__chip_var_bind_<G>` shadow kernel (which only stored into the global)
//     is removed. `__chip_var_info_<G>` is left intact.
//
// The appended args must remain the TRAILING kernel args: the runtime marks
// the last N args as DeviceGlobal by position. HipKernelArgSpiller — the only
// later pass modifying kernel parameter lists — replaces args in place
// without changing their count or positions.
// ===========================================================================

// Replace, inside function F, all LoadInst that load `GV` with ptrtoint(NewPtr).
static void replaceGlobalLoadsWith(Function &F, GlobalVariable *GV,
                                   Value *NewPtr) {
  IRBuilder<> B(F.getContext());
  SmallVector<LoadInst *, 4> Loads;
  for (User *U : GV->users())
    if (auto *LD = dyn_cast<LoadInst>(U))
      if (LD->getFunction() == &F)
        Loads.push_back(LD);
  for (auto *LD : Loads) {
    B.SetInsertPoint(LD);
    Value *AsInt = B.CreatePtrToInt(NewPtr, LD->getType());
    LD->replaceAllUsesWith(AsInt);
    LD->eraseFromParent();
  }
}

// Clone F into a new function with `NumExtra` extra trailing i8 addrspace(1)*
// parameters, moving the body over. Returns the new function (old one erased).
// The caller is responsible for wiring the extra args.
static Function *appendPtrArgs(Function *F, unsigned NumExtra) {
  LLVMContext &C = F->getContext();
  auto *PtrTy = PointerType::get(C, SpirvCrossWorkGroupAS);
  SmallVector<Type *> ArgTys;
  for (auto &A : F->args())
    ArgTys.push_back(A.getType());
  for (unsigned i = 0; i < NumExtra; ++i)
    ArgTys.push_back(PtrTy);
  auto *NewFT = FunctionType::get(F->getReturnType(), ArgTys, F->isVarArg());
  auto *NF = Function::Create(NewFT, F->getLinkage(), F->getAddressSpace(), "",
                              F->getParent());
  NF->setCallingConv(F->getCallingConv());
  NF->setVisibility(F->getVisibility());
  NF->setAttributes(F->getAttributes()); // function + existing-arg attributes
  NF->copyMetadata(F, 0); // function-level metadata (!dbg, !reqd_* etc.)
  NF->takeName(F);
  // Move the body across and rewire the original arguments.
  NF->splice(NF->begin(), F);
  for (unsigned i = 0; i < F->arg_size(); ++i) {
    F->getArg(i)->replaceAllUsesWith(NF->getArg(i));
    NF->getArg(i)->takeName(F->getArg(i));
  }
  F->replaceAllUsesWith(NF);
  F->eraseFromParent();
  return NF;
}

// Emit the `__chip_gvararg_<kernel>` annotation: a constant i8 array holding the
// NUL-separated original global names in trailing-argument order.
static void emitGVarArgAnnotation(Module &M, StringRef KernelName,
                                  ArrayRef<std::string> GlobalNames) {
  std::string Buf;
  for (auto &N : GlobalNames) {
    Buf += N;
    Buf += '\0';
  }
  auto *Init = ConstantDataArray::getString(M.getContext(), Buf,
                                             /*AddNull=*/false);
  auto Name = (Twine(ChipGVarArgPrefix) + KernelName).str();
  new GlobalVariable(M, Init->getType(), /*isConstant=*/true,
                     GlobalValue::ExternalLinkage, Init, Name, nullptr,
                     GlobalValue::NotThreadLocal, SpirvCrossWorkGroupAS);
}

// Original device-global name from a `__chip_var_addr_<name>` address holder.
static std::string originalNameOf(const GlobalVariable *NewGV) {
  StringRef N = NewGV->getName();
  N.consume_front(ChipVarPrefix);
  return N.str();
}

// Returns true if F is a chipStar-generated shadow kernel (info/bind/init or
// the non-symbol reset kernel).
static bool isShadowKernel(const Function &F) {
  StringRef N = F.getName();
  return N.starts_with(ChipVarInfoPrefix) || N.starts_with(ChipVarBindPrefix) ||
         N.starts_with(ChipVarInitPrefix) || N == ChipNonSymbolResetKernelName;
}

// A lowered address-holder global can be safely converted to kernel arguments
// only if every use is either a load inside a user (SPIR_KERNEL) kernel, a load
// inside its OWN init shadow kernel, or the store inside its OWN bind shadow
// kernel. Anything else — the address taken (ptrtoint/GEP/constexpr), a load in
// a non-kernel device function, or a cross-reference from another global's init
// kernel (e.g. mutually-referencing pointers `Foo=&Bar; Bar=&Foo`) — cannot be
// expressed as a per-global trailing argument, so we leave such globals as
// program-scope (which still works on drivers that support them).
static bool isConvertibleGlobal(GlobalVariable *GV) {
  std::string OrigName = originalNameOf(GV);
  std::string OwnInit = (Twine(ChipVarInitPrefix) + OrigName).str();
  std::string OwnBind = (Twine(ChipVarBindPrefix) + OrigName).str();
  for (User *U : GV->users()) {
    auto *I = dyn_cast<Instruction>(U);
    if (!I)
      return false; // constant expression use, etc.
    Function *F = I->getFunction();
    StringRef FN = F->getName();
    if (isa<LoadInst>(I)) {
      if (FN == OwnInit)
        continue;
      if (F->getCallingConv() == CallingConv::SPIR_KERNEL && !isShadowKernel(*F))
        continue; // load in a user kernel
      return false; // cross-ref init, or load in a non-kernel function
    }
    if (isa<StoreInst>(I)) {
      if (FN == OwnBind)
        continue; // own bind kernel's store
      return false;
    }
    return false; // any other use kind
  }
  return true;
}

static bool lowerGlobalsToKernelArgs(Module &M, GVarMapT &GVarMap) {
  if (GVarMap.empty())
    return false;

  // The lowered address-holder globals we can safely convert to kernel args.
  // Non-convertible ones are left as program-scope globals (driver fallback).
  SmallVector<GlobalVariable *, 8> GVs;
  for (auto &Kv : GVarMap)
    if (isConvertibleGlobal(Kv.second))
      GVs.push_back(Kv.second);
  if (GVs.empty())
    return false;

  // 1) Rework each `__chip_var_init_<G>` shadow kernel to take the storage
  //    address as a trailing pointer arg instead of loading the global.
  for (auto *GV : GVs) {
    std::string OrigName = originalNameOf(GV);
    auto *InitF = M.getFunction((Twine(ChipVarInitPrefix) + OrigName).str());
    if (!InitF || InitF->isDeclaration())
      continue;
    Function *NInit = appendPtrArgs(InitF, 1);
    replaceGlobalLoadsWith(*NInit, GV, NInit->getArg(NInit->arg_size() - 1));
  }

  // 2) Transform user kernels: append a pointer arg per global they load.
  SmallVector<Function *, 16> UserKernels;
  for (auto &F : M)
    if (F.getCallingConv() == CallingConv::SPIR_KERNEL && !F.isDeclaration() &&
        !isShadowKernel(F))
      UserKernels.push_back(&F);

  for (Function *F : UserKernels) {
    // Collect, in deterministic order, the globals this kernel loads (GVs is
    // duplicate-free, so Used is too).
    SmallVector<GlobalVariable *, 4> Used;
    for (auto *GV : GVs)
      for (User *U : GV->users())
        if (auto *LD = dyn_cast<LoadInst>(U))
          if (LD->getFunction() == F) {
            Used.push_back(GV);
            break;
          }
    if (Used.empty())
      continue;

    Function *NF = appendPtrArgs(F, Used.size());
    unsigned Base = NF->arg_size() - Used.size();
    std::vector<std::string> Names;
    for (unsigned j = 0; j < Used.size(); ++j) {
      replaceGlobalLoadsWith(*NF, Used[j], NF->getArg(Base + j));
      NF->getArg(Base + j)->setName(ChipDevGlobalArgPrefix +
                                    originalNameOf(Used[j]));
      Names.push_back(originalNameOf(Used[j]));
    }
    emitGVarArgAnnotation(M, NF->getName(), Names);
  }

  // 3) Remove the `__chip_var_bind_<G>` shadow kernels (now pointless) and the
  //    address-holder globals themselves. Erasing the bind kernel first drops
  //    the only remaining use of the global.
  for (auto *GV : GVs) {
    std::string OrigName = originalNameOf(GV);
    if (auto *BindF = M.getFunction((Twine(ChipVarBindPrefix) + OrigName).str()))
      BindF->eraseFromParent();
    GV->replaceAllUsesWith(PoisonValue::get(GV->getType()));
    GV->eraseFromParent();
  }
  return true;
}

static bool callsItself(const Function &F) {
  SmallPtrSet<const Function *, 16> Seen;
  SmallVector<const Function *, 16> Work{&F};
  while (!Work.empty())
    for (const Instruction &I : instructions(*Work.pop_back_val()))
      if (auto *CB = dyn_cast<CallBase>(&I))
        if (const Function *C = CB->getCalledFunction()) {
          if (C == &F)
            return true;
          if (Seen.insert(C).second)
            Work.push_back(C);
        }
  return false;
}

// A helper function cannot take the kernel's argument, so inline the helpers
// that read a variable's address. Vulkan has no recursion to stop on.
static void inlineGlobalReaders(GVarMapT &GVarMap) {
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (auto &Kv : GVarMap) {
      SmallSetVector<Function *, 8> Readers;
      for (User *U : Kv.second->users())
        if (auto *LD = dyn_cast<LoadInst>(U);
            LD && LD->getFunction()->getCallingConv() != CallingConv::SPIR_KERNEL)
          Readers.insert(LD->getFunction());
      for (Function *F : Readers) {
        // Inlining a recursive function would never end.
        if (callsItself(*F))
          continue;
        SmallSetVector<CallInst *, 8> Calls;
        for (User *U : F->users())
          if (auto *CB = dyn_cast<CallInst>(U); CB && CB->getCalledFunction() == F)
            Calls.insert(CB);
        for (CallInst *CB : Calls) {
          InlineFunctionInfo IFI;
          Changed |= InlineFunction(*CB, IFI).isSuccess();
        }
        // Its own read would still keep the variable from becoming an argument.
        if (F->use_empty()) {
          F->eraseFromParent();
          Changed = true;
        }
      }
    }
  }
}

// Vulkan has no program-scope storage buffers.
static bool globalsAsKernelArgs(const Module &M) {
#ifdef CHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS
  return Triple(M.getTargetTriple()).getEnvironmentName() == "shadervulkan";
#else
  return true;
#endif
}

static bool lowerGlobalVariables(Module &M) {
  bool Changed = false;

  // Lower host accessible global device variables.
  GVarMapT GVarMap = emitIndirectGlobalVariables(M);

  // Lower global device variables which are not accessible by the host but
  // should be reset on hipDeviceReset() call. For example: static function
  // local variables. First, so the replacement below rewrites what it stores.
  auto NonSymbolGVs = findResettableNonSymbolGVs(M, GVarMap);
  Changed |= emitNonSymbolInitializerKernel(NonSymbolGVs, M, GVarMap);

  if (!GVarMap.empty()) {
    // Collect (lowered-i64-GVar, original-GVar) pairs that need initialization,
    // in a deterministic order, for the combined init kernel (#582).
    std::vector<std::pair<GlobalVariable *, GlobalVariable *>> InitVars;
    for (auto Kv : GVarMap) {
      emitGlobalVarInfoShadowKernel(M, Kv.first);
      emitGlobalVarBindShadowKernel(M, Kv.second, Kv.first);
      if (Kv.first->hasInitializer()) {
        // Skip init for __chipspv_device_heap which has a pointer-typed
        // null initializer that clspv cannot handle.
        bool IsDeviceHeapNull =
            Kv.first->getName() == ChipDeviceHeapName &&
            Kv.first->getInitializer()->isNullValue();
        if (!IsDeviceHeapNull && !isHostFilled(Kv.first))
          InitVars.push_back(std::make_pair(Kv.second, Kv.first));
      }
    }
    if (!globalsAsKernelArgs(M))
      // Program-scope-globals path (default): initialize all variables from a
      // single combined shadow kernel launched once, instead of one
      // single-work-item init kernel launch per variable (#582).
      emitCombinedGlobalVarInitKernel(M, InitVars, GVarMap);
    else
      // Globals-as-kernel-args (rusticl) path: keep per-variable init kernels;
      // lowerGlobalsToKernelArgs() reworks each to take the storage address as
      // an argument.
      for (auto &Pair : InitVars)
        emitGlobalVarInitShadowKernel(M, Pair.first, Pair.second, GVarMap);
    replaceGlobalVariableUses(GVarMap);
    eraseMappedGlobalVariables(GVarMap);
    if (Triple(M.getTargetTriple()).getEnvironmentName() == "shadervulkan")
      inlineGlobalReaders(GVarMap);
    Changed |= true;
    // rusticl path: convert the lowered address-holder globals to implicit
    // kernel arguments (the globals themselves are removed here).
    if (globalsAsKernelArgs(M))
      lowerGlobalsToKernelArgs(M, GVarMap);
  }

  // Keep the reset kernel last: JIT caches key on the module's function order.
  if (auto *ResetKernel = M.getFunction(ChipNonSymbolResetKernelName)) {
    ResetKernel->removeFromParent();
    M.getFunctionList().push_back(ResetKernel);
  }

  return Changed;
}
}  // namespace

PreservedAnalyses HipGlobalVariablesPass::run(Module &M,
                                              ModuleAnalysisManager &AM) {
  return lowerGlobalVariables(M) ? PreservedAnalyses::none()
                                 : PreservedAnalyses::all();
}

#ifndef CHIP_COMBINED_PASS_PLUGIN
extern "C" ::llvm::PassPluginLibraryInfo LLVM_ATTRIBUTE_WEAK
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "hip-lower-gv", LLVM_VERSION_STRING,
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == "hip-lower-gv") {
                    MPM.addPass(HipGlobalVariablesPass());
                    return true;
                  }
                  return false;
                });
          }};
}
#endif // CHIP_COMBINED_PASS_PLUGIN
