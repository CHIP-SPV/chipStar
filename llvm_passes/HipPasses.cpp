//===- HipPasses.cpp ------------------------------------------------------===//
//
// Part of the chipStar Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Define a pass plugin that runs a collection of HIP passes.
//
// (c) 2021 Parmance for Argonne National Laboratory and
// (c) 2022 Pekka Jääskeläinen / Intel
// (c) 2023 chipStar developers
// (c) 2024 Henry Linjamäki / Intel
//===----------------------------------------------------------------------===//

#include "HipAbort.h"
#include "HipCleanup.h"
#include "HipDefrost.h"
#include "HipDynMem.h"
#include "HipStripDebugInfo.h"
#include "HipStripUsedIntrinsics.h"
#include "HipWarps.h"
#include "HipPrintf.h"
#include "HipGlobalVariables.h"
#include "HipTextureLowering.h"
#include "../src/common.hh"
#include "HipEmitLoweredNames.h"
#include "HipKernelArgSpiller.h"
#include "HipLowerZeroLengthArrays.h"
#include "HipSanityChecks.h"
#include "LLVMSPIRV.h"
#include "HipLowerSwitch.h"
#include "HipLowerMemset.h"
#include "HipLowerHintIntrinsics.h"
#include "HipLowerFPAtomicMinMax.h"
#include "HipLowerRoundIntrinsics.h"
#include "HipLowerSubwordAtomics.h"
#include "HipLowerVolatileAccesses.h"
#include "HipIGBADetector.h"
#include "HipFunctionPointerAS.h"
#include "HipPromoteInts.h"
#include "HipLowerOverflowIntrinsics.h"
#include "HipLowerPointerVectors.h"
#include "HipSpirvFunctionReorderPass.h"
#include "HipVerify.h"
#include "HipCanonicalizeGEP.h"
#include "HipCoalesceDuplicatePhiPreds.h"

#include "llvm/Analysis/VectorUtils.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/TypeFinder.h"
#include "llvm/Passes/PassBuilder.h"
#include "PassPluginCompat.h"
#include "chipStarConfig.hh"
#include "llvm/Transforms/IPO/Inliner.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LowerAtomic.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/Utils/Local.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/DeadStoreElimination.h"
#include "llvm/Transforms/Scalar/StructurizeCFG.h"
#include "llvm/Transforms/Utils/FixIrreducible.h"
#include "llvm/Transforms/Utils/UnifyLoopExits.h"
#include "llvm/Transforms/Utils/LowerSwitch.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Scalar/InferAddressSpaces.h"
#include "llvm/Transforms/IPO/Internalize.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"
#include "llvm/TargetParser/Triple.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>

using namespace llvm;

// A predicate for internalize pass. Returning true means preserve GV.
//
// Internalizes all non-kernel functions so unused ones get removed by DCE
// pass, and the Itanium vtable family (_ZTV vtable, _ZTT VTT, _ZTC construction
// vtable). Clang emits those for every polymorphic class that appears in device
// code, and an explicit instantiation gives them weak_odr linkage, which
// GlobalDCE alone must keep. A device module is self-contained, so nothing can
// link against them and the unreferenced ones can go; left in, a dead table
// whose virtual base offsets are inttoptr constants aborts llvm-spirv
// (CHIP-SPV/chipStar#1382).
static bool preserveDuringInternalize(const GlobalValue &GV) {
  if (isa<GlobalVariable>(GV)) {
    StringRef Name = GV.getName();
    return !(Name.starts_with("_ZTV") || Name.starts_with("_ZTT") ||
             Name.starts_with("_ZTC"));
  }
  const auto *F = dyn_cast_or_null<Function>(GV.getAliaseeObject());
  return !(F && F->getCallingConv() == CallingConv::SPIR_FUNC);
}

// Strip compiler-generated optnone+noinline pairs (debug builds) but
// preserve user-annotated __attribute__((noinline)) so it propagates
// to SPIR-V FunctionControl=DontInline.  When both optnone and
// noinline are present, they came from the compiler; noinline alone
// means the user asked for it explicitly.
class RemoveNoInlineOptNoneAttrsPass
    : public HipRequiredPassInfoMixin<RemoveNoInlineOptNoneAttrsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    for (auto &F : M) {
      if (F.hasFnAttribute(Attribute::OptimizeNone)) {
        F.removeFnAttr(Attribute::NoInline);
        F.removeFnAttr(Attribute::OptimizeNone);
      }
    }
    return PreservedAnalyses::none();
  }
  static bool isRequired() { return true; }
};

// A texture call outside a kernel is never lowered; a kernel's own are reported
// by HipTextureLoweringPass.
class HipUnloweredTexturePass
    : public HipRequiredPassInfoMixin<HipUnloweredTexturePass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    for (Function &F : M) {
      if (!F.getName().starts_with("_chip_tex"))
        continue;
      for (User *U : F.users()) {
        auto *CI = dyn_cast<CallInst>(U);
        if (!CI || CI->getFunction()->getCallingConv() == CallingConv::SPIR_KERNEL)
          continue;
        M.getContext().emitError(
            "unsupported HIP texture function call in " +
            CI->getFunction()->getName() +
            ": a texture function must be inlined into a kernel");
      }
    }
    return PreservedAnalyses::all();
  }
};

// LLVM commit 15a1769631ff0b2b3e830b03e51ae5f54f08a0ab introduces
// 'opencl.ocl.version' module metadata into device code. This triggers an
// assertion in SPIRV-LLVM Translator if the HIP device code and linked device
// bitcode has mixed OpenCL version metadata. The commit in question inserts
// OpenCL version 0.0 in HIP compilation mode (in CUDA mode it is 2.0).
//
// This pass works around the issue until some fix is introduced in Clang. The
// issue is fixed by setting OpenCL version to the same as bitcode library
// (2.0).
class HipFixOpenCLMDPass : public HipRequiredPassInfoMixin<HipFixOpenCLMDPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    constexpr auto OCLVersionMDName = "opencl.ocl.version";
    if (auto *OCLVersionMD = M.getNamedMetadata(OCLVersionMDName)) {
      auto &Ctx = M.getContext();
      auto *Int32Ty = IntegerType::get(Ctx, 32);
      M.eraseNamedMetadata(OCLVersionMD);
      Metadata *OCLVerElts[] = {
          ConstantAsMetadata::get(ConstantInt::get(Int32Ty, 2)),
          ConstantAsMetadata::get(ConstantInt::get(Int32Ty, 0))};
      OCLVersionMD = M.getOrInsertNamedMetadata(OCLVersionMDName);
      OCLVersionMD->addOperand(MDNode::get(Ctx, OCLVerElts));
    }
    // Altering OpenCL metadata probably does not invalidate any analyses.
    return PreservedAnalyses::all();
  }

  static bool isRequired() { return true; }
};

// WORKAROUND(CHIP-SPV/chipStar#1691, llvm/llvm-project#198078): clang hoists a
// local aggregate initializer taking __shared__ addresses into a constant
// global, where IGC reads them as null and PoCL aborts. Remove when a clang fix
// that initializes such locals in the function lands.
class HipSharedAddrLocalInitPass
    : public HipRequiredPassInfoMixin<HipSharedAddrLocalInitPass> {
  static bool refersToShared(const Value *V) {
    if (const auto *GV = dyn_cast<GlobalValue>(V))
      return GV->getAddressSpace() == SPIRV_WORKGROUP_AS;
    const auto *C = dyn_cast<Constant>(V);
    return C && any_of(C->operands(),
                       [](const Use &Op) { return refersToShared(Op.get()); });
  }

  // Stores C to Ptr, element by element where it refers to shared memory.
  static void storeInit(Constant *C, AllocaInst *Ptr,
                        SmallVectorImpl<Value *> &Idx, IRBuilder<> &B) {
    if (refersToShared(C) &&
        (isa<ConstantArray>(C) || isa<ConstantStruct>(C))) {
      for (unsigned I = 0; I < C->getNumOperands(); ++I) {
        Idx.push_back(B.getInt32(I));
        storeInit(C->getAggregateElement(I), Ptr, Idx, B);
        Idx.pop_back();
      }
      return;
    }
    Type *Ty = Ptr->getAllocatedType();
    uint64_t Off =
        Ptr->getModule()->getDataLayout().getIndexedOffsetInType(Ty, Idx);
    B.CreateAlignedStore(C, B.CreateInBoundsGEP(Ty, Ptr, Idx),
                         commonAlignment(Ptr->getAlign(), Off));
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    const DataLayout &DL = M.getDataLayout();
    SmallSetVector<GlobalVariable *, 4> Inits;
    for (Function &F : M)
      for (Instruction &I : make_early_inc_range(instructions(F))) {
        auto *Copy = dyn_cast<MemCpyInst>(&I);
        if (!Copy)
          continue;
        Value *Src = Copy->getRawSource();
        APInt Off(DL.getIndexTypeSizeInBits(Src->getType()), 0);
        auto *GV = dyn_cast<GlobalVariable>(
            Src->stripAndAccumulateConstantOffsets(DL, Off, true));
        if (!GV || !GV->isConstant() || !GV->hasDefinitiveInitializer() ||
            !refersToShared(GV->getInitializer()))
          continue;
        // Copy from a function-local instance of the initializer instead.
        IRBuilder<> B(&F.getEntryBlock(),
                      F.getEntryBlock().getFirstInsertionPt());
        AllocaInst *Init = B.CreateAlloca(GV->getValueType());
        B.SetInsertPoint(Copy);
        SmallVector<Value *, 4> Idx{B.getInt32(0)};
        storeInit(GV->getInitializer(), Init, Idx, B);
        Value *NewSrc = B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Init,
                                                     Off.getZExtValue());
        B.CreateMemCpy(Copy->getRawDest(), Copy->getDestAlign(), NewSrc,
                       commonAlignment(Init->getAlign(), Off.getZExtValue()),
                       Copy->getLength(), Copy->isVolatile());
        Copy->eraseFromParent();
        Inits.insert(GV);
      }
    for (GlobalVariable *GV : Inits) {
      GV->removeDeadConstantUsers();
      if (GV->use_empty() && GV->hasLocalLinkage())
        GV->eraseFromParent();
    }
    return Inits.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
  static bool isRequired() { return true; }
};

#ifdef CHIP_LLVM_USE_INTERGRATED_SPIRV
// WORKAROUND(CHIP-SPV/chipStar#1654, llvm/llvm-project#206404): the in-tree
// backend puts ContractionOff on every kernel unless opencl.enable.FP_CONTRACT
// is present, llvm-spirv only on kernels reaching an op that forbids
// contraction. Remove when the backend's default decides from the operations.
class HipFPContractPass : public HipRequiredPassInfoMixin<HipFPContractPass> {
  // What makes llvm-spirv disable contraction for the enclosing function.
  static bool forbidsContraction(const Instruction &I) {
    if (auto *B = dyn_cast<BinaryOperator>(&I))
      return (B->getOpcode() == Instruction::FAdd ||
              B->getOpcode() == Instruction::FSub) &&
             !B->hasAllowContract();
    auto *CI = dyn_cast<CallInst>(&I);
    if (!CI || isa<IntrinsicInst>(CI))
      return false;
    const Function *Callee = CI->getCalledFunction();
    if (!Callee)
      return true;
    if (!Callee->isDeclaration())
      return false;
    // Builtins are named printf, __spirv_*, or mangled as _Z<len><name>.
    StringRef Name = Callee->getName();
    if (Name.size() > 2 && Name.starts_with("_Z") && isDigit(Name[2]))
      Name = Name.drop_front(2).ltrim("0123456789");
    else if (Name != "printf" && !Name.starts_with("__spirv_"))
      return true;
    // Any other __ name is a chipStar runtime helper, not a builtin.
    return Name.starts_with("__") && !Name.starts_with("__spirv_");
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    for (const Function &F : M)
      for (const Instruction &I : instructions(F))
        if (forbidsContraction(I))
          return PreservedAnalyses::all();
    M.getOrInsertNamedMetadata("opencl.enable.FP_CONTRACT");
    return PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// WORKAROUND(CHIP-SPV/chipStar#1958, llvm/llvm-project (not yet reported)): the
// in-tree backend emits llvm.memmove as OpCopyMemorySized, which consumers read
// as memcpy. Remove when the SPIR-V backend lowers memmove itself.
class HipLowerMemmovePass
    : public HipRequiredPassInfoMixin<HipLowerMemmovePass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    SmallVector<MemMoveInst *, 4> MemMoves;
    for (Instruction &I : instructions(F))
      if (auto *MemMove = dyn_cast<MemMoveInst>(&I))
        MemMoves.push_back(MemMove);
    const TargetTransformInfo &TTI = AM.getResult<TargetIRAnalysis>(F);
    bool Changed = false;
    for (MemMoveInst *MemMove : MemMoves) {
      unsigned DstAS = MemMove->getDestAddressSpace();
      unsigned SrcAS = MemMove->getSourceAddressSpace();
      // Compare mixed address spaces as generic; constant memory cannot overlap.
      if (DstAS != SrcAS && DstAS != 2 && SrcAS != 2) {
        IRBuilder<> B(MemMove);
        Type *Generic = B.getPtrTy(4);
        auto *Copy = cast<MemMoveInst>(B.CreateMemMove(
            B.CreateAddrSpaceCast(MemMove->getRawDest(), Generic),
            MemMove->getDestAlign(),
            B.CreateAddrSpaceCast(MemMove->getRawSource(), Generic),
            MemMove->getSourceAlign(), MemMove->getLength(),
            MemMove->isVolatile()));
        MemMove->eraseFromParent();
        MemMove = Copy;
        Changed = true;
      }
      if (expandMemMoveAsLoop(MemMove, TTI)) {
        MemMove->eraseFromParent();
        Changed = true;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};
#endif

// WORKAROUND(CHIP-SPV/chipStar#1891, KhronosGroup/SPIRV-LLVM-Translator#3918): translator lowers sitofp i1 true to +1.0. Remove when the fix is in the translator release branch chipStar builds.
// WORKAROUND(CHIP-SPV/chipStar#1891, llvm/llvm-project#209232): the in-tree
// backend does the same. Remove when the fix is in the LLVM release chipStar
// builds. Delete the pass only once CanarySitofpI1Translator and
// CanarySitofpI1Backend both fire for every supported LLVM version.
// Rewrites sitofp i1 %c into select %c, -1.0, 0.0.
class HipLowerSitofpI1Pass
    : public HipRequiredPassInfoMixin<HipLowerSitofpI1Pass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *Cast = dyn_cast<SIToFPInst>(&I);
      if (!Cast || !Cast->getSrcTy()->isIntOrIntVectorTy(1))
        continue;
      Type *Ty = Cast->getType();
      auto *Sel = SelectInst::Create(Cast->getOperand(0),
                                     ConstantFP::get(Ty, -1.0),
                                     ConstantFP::get(Ty, 0.0), "",
                                     Cast->getIterator());
      Sel->takeName(Cast);
      Cast->replaceAllUsesWith(Sel);
      Cast->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// WORKAROUND(CHIP-SPV/chipStar#1896, intel/intel-graphics-compiler (not yet reported)): IGC aliases int views of a float in SIMD32 shuffles. Remove when IGC fixes emitSimdShuffle.
// Rewrites sub_group_shuffle{,_xor}(bitcast float %f to i32) as the float
// shuffle of %f.
class HipFloatShufflePass
    : public HipRequiredPassInfoMixin<HipFloatShufflePass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    SmallVector<CallInst *, 8> Calls;
    for (Instruction &I : instructions(F))
      if (auto *CI = dyn_cast<CallInst>(&I); CI && CI->getCalledFunction())
        if (StringRef N = CI->getCalledFunction()->getName();
            N == "_Z17sub_group_shuffleij" || N == "_Z17sub_group_shufflejj" ||
            N == "_Z21sub_group_shuffle_xorij" ||
            N == "_Z21sub_group_shuffle_xorjj")
          if (auto *Cast = dyn_cast<BitCastInst>(CI->getArgOperand(0));
              Cast && Cast->getSrcTy()->isFloatTy())
            Calls.push_back(CI);

    for (CallInst *CI : Calls) {
      auto *Cast = cast<BitCastInst>(CI->getArgOperand(0));
      Function *Callee = CI->getCalledFunction();
      Type *FloatTy = Cast->getSrcTy();
      std::string FloatName = (Callee->getName().drop_back(2) + "fj").str();
      Function *FloatFn = F.getParent()->getFunction(FloatName);
      if (!FloatFn) {
        FloatFn = Function::Create(
            FunctionType::get(
                FloatTy, {FloatTy, CI->getArgOperand(1)->getType()}, false),
            Callee->getLinkage(), FloatName, F.getParent());
        FloatFn->copyAttributesFrom(Callee);
      }
      auto *FloatCI = CallInst::Create(
          FloatFn, {Cast->getOperand(0), CI->getArgOperand(1)}, "",
          CI->getIterator());
      FloatCI->setCallingConv(CI->getCallingConv());
      FloatCI->setAttributes(CI->getAttributes());
      FloatCI->takeName(CI);
      for (User *U : make_early_inc_range(CI->users()))
        if (auto *Back = dyn_cast<BitCastInst>(U);
            Back && Back->getDestTy() == FloatTy) {
          Back->replaceAllUsesWith(FloatCI);
          Back->eraseFromParent();
        }
      if (!CI->use_empty())
        CI->replaceAllUsesWith(
            new BitCastInst(FloatCI, CI->getType(), "", CI->getIterator()));
      CI->eraseFromParent();
      if (Cast->use_empty())
        Cast->eraseFromParent();
    }
    return Calls.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
  static bool isRequired() { return true; }
};

// WORKAROUND(CHIP-SPV/chipStar#1978, intel/intel-graphics-compiler: no upstream issue yet): IGC lowers a constant-offset sub_group_shuffle to an a0 indirect gather. Remove when IGC lowers it like a shuffle down.
// Rewrites sub_group_shuffle(v, I) to __chip_sg_shift_<T>(v, I, D) when I is
// proven to be the lane, or the lane plus D, and under a run-time test at the
// function entry otherwise. The rtdevlib defines both per device.
class HipShuffleShiftPass
    : public HipRequiredPassInfoMixin<HipShuffleShiftPass> {
  // An OpenCL work-item query, e.g. _Z12get_local_idj.
  static bool isWorkItemQuery(const Value *V, bool SizeOnly = false) {
    auto *CI = dyn_cast<CallInst>(V);
    Function *F = CI ? CI->getCalledFunction() : nullptr;
    if (!F || !F->isDeclaration() || CI->hasOperandBundles())
      return false;
    StringRef N = F->getName();
    if (!N.consume_front("_Z"))
      return false;
    N = N.drop_while([](char C) { return isDigit(C); });
    if (SizeOnly)
      return N.starts_with("get_") && N.contains("size");
    return N.starts_with("get_global_") || N.starts_with("get_local_") ||
           N.starts_with("get_group_id") || N.starts_with("get_num_groups") ||
           N.starts_with("get_enqueued_local_size") ||
           N.starts_with("get_sub_group_") ||
           N.starts_with("get_max_sub_group_size") ||
           N.starts_with("get_num_sub_groups");
  }

  // True if V can be recomputed at the function entry: it reads only
  // work-item queries, constants and arguments, and cannot divide by zero.
  // Sets D to the first constant added to or subtracted from a value.
  static bool isHoistable(Value *V, int64_t &D, SmallPtrSet<Value *, 16> &Seen,
                          int Depth = 0) {
    if (isa<Constant>(V) || isa<Argument>(V) || Seen.contains(V))
      return true;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 16)
      return false;
    Seen.insert(V);
    if (isa<CallInst>(I))
      return isWorkItemQuery(I) &&
             all_of(cast<CallInst>(I)->args(), [](Value *A) {
               return isa<ConstantInt>(A);
             });
    if (I->isIntDivRem() || I->isShift()) {
      // No division by zero, no shift past the width.
      Value *Op = I->getOperand(1);
      auto *C = dyn_cast<ConstantInt>(Op);
      if (isa<ZExtInst, SExtInst>(Op))
        Op = cast<CastInst>(Op)->getOperand(0);
      bool Signed = I->getOpcode() == Instruction::SDiv ||
                    I->getOpcode() == Instruction::SRem;
      if (I->isShift()
              ? !C || C->getValue().uge(I->getType()->getIntegerBitWidth())
              : !(C && (Signed ? C->getValue().isStrictlyPositive()
                               : !C->isZero())) &&
                    !isWorkItemQuery(Op, true))
        return false;
    } else if (!isa<BinaryOperator, ZExtInst, SExtInst, TruncInst, ICmpInst,
                   SelectInst>(I)) {
      return false;
    }
    if (auto *C = dyn_cast<ConstantInt>(I->getOperand(I->getNumOperands() - 1));
        C && !D && !C->isZero() && C->getValue().getSignificantBits() <= 32 &&
        (I->getOpcode() == Instruction::Add ||
         I->getOpcode() == Instruction::Sub))
      D = I->getOpcode() == Instruction::Add ? C->getSExtValue()
                                             : -C->getSExtValue();
    return all_of(I->operands(), [&](Value *Op) {
      return isHoistable(Op, D, Seen, Depth + 1);
    });
  }

  // Copies a hoistable V to before At, each instruction once.
  static Value *hoist(Value *V, Instruction *At,
                      DenseMap<Value *, Value *> &Copies) {
    auto *I = dyn_cast<Instruction>(V);
    if (!I)
      return V;
    if (Value *Copy = Copies.lookup(I))
      return Copy;
    Instruction *New = I->clone();
    for (Use &Op : New->operands())
      if (!isa<Function>(Op))
        Op = hoist(Op, At, Copies);
    New->insertBefore(At->getIterator());
    return Copies[I] = New;
  }

  // V for sub-group local id L and max sub-group size M, if V depends on
  // nothing else.
  using EvalCache = DenseMap<Value *, std::optional<APInt>>;
  static std::optional<APInt> eval(Value *V, unsigned L, unsigned M,
                                   EvalCache &Cache, int Depth = 0) {
    if (auto *C = dyn_cast<ConstantInt>(V))
      return C->getValue();
    if (auto It = Cache.find(V); It != Cache.end())
      return It->second;
    auto R = evalUncached(V, L, M, Cache, Depth);
    Cache[V] = R;
    return R;
  }
  static std::optional<APInt> evalUncached(Value *V, unsigned L, unsigned M,
                                           EvalCache &Cache, int Depth) {
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 32 || !I->getType()->isIntegerTy())
      return std::nullopt;
    unsigned Bits = I->getType()->getIntegerBitWidth();
    if (auto *CI = dyn_cast<CallInst>(I)) {
      Function *F = CI->getCalledFunction();
      if (!F || CI->hasOperandBundles())
        return std::nullopt;
      if (F->getName() == "_Z22get_sub_group_local_idv")
        return APInt(Bits, L);
      if (F->getName() == "_Z22get_max_sub_group_sizev")
        return APInt(Bits, M);
      return std::nullopt;
    }
    SmallVector<APInt, 3> Ops;
    for (Value *Op : I->operands()) {
      auto A = eval(Op, L, M, Cache, Depth + 1);
      if (!A)
        return std::nullopt;
      Ops.push_back(*A);
    }
    if (isa<SelectInst>(I))
      return Ops[0].isOne() ? Ops[1] : Ops[2];
    if (auto *Cmp = dyn_cast<ICmpInst>(I))
      return APInt(1, ICmpInst::compare(Ops[0], Ops[1], Cmp->getPredicate()));
    switch (I->getOpcode()) {
    case Instruction::ZExt:
      return Ops[0].zext(Bits);
    case Instruction::SExt:
      return Ops[0].sext(Bits);
    case Instruction::Trunc:
      return Ops[0].trunc(Bits);
    case Instruction::Add:
      return Ops[0] + Ops[1];
    case Instruction::Sub:
      return Ops[0] - Ops[1];
    case Instruction::Mul:
      return Ops[0] * Ops[1];
    case Instruction::And:
      return Ops[0] & Ops[1];
    case Instruction::Or:
      return Ops[0] | Ops[1];
    case Instruction::Xor:
      return Ops[0] ^ Ops[1];
    case Instruction::Shl:
      return Ops[1].uge(Bits) ? std::nullopt : std::optional(Ops[0].shl(Ops[1]));
    case Instruction::LShr:
      return Ops[1].uge(Bits) ? std::nullopt : std::optional(Ops[0].lshr(Ops[1]));
    case Instruction::AShr:
      return Ops[1].uge(Bits) ? std::nullopt : std::optional(Ops[0].ashr(Ops[1]));
    case Instruction::UDiv:
      return Ops[1].isZero() ? std::nullopt : std::optional(Ops[0].udiv(Ops[1]));
    case Instruction::URem:
      return Ops[1].isZero() ? std::nullopt : std::optional(Ops[0].urem(Ops[1]));
    case Instruction::SDiv:
      return Ops[1].isZero() ? std::nullopt : std::optional(Ops[0].sdiv(Ops[1]));
    case Instruction::SRem:
      return Ops[1].isZero() ? std::nullopt : std::optional(Ops[0].srem(Ops[1]));
    default:
      return std::nullopt;
    }
  }

  // D if, for every max sub-group size the native module accepts, each lane L
  // reads lane L, L + D, or L + D wrapped by the sub-group size.
  static std::optional<int> provenShift(Value *Idx) {
    std::optional<int> D;
    for (unsigned M : {32u, 8u, 16u, 64u})
      for (unsigned L = 0; L < M; L++) {
        EvalCache Cache;
        auto I = eval(Idx, L, M, Cache);
        if (!I || I->getBitWidth() != 32 || I->uge(4 * M))
          return std::nullopt;
        int Diff = (int)I->getZExtValue() - (int)L;
        if (!D && Diff)
          D = std::abs(Diff - (int)M) < std::abs(Diff) ? Diff - (int)M : Diff;
        if (Diff && Diff != *D && Diff != *D - (int)M && Diff != *D + (int)M)
          return std::nullopt;
      }
    return D;
  }

  static CallInst *call(Module &M, StringRef Name, Type *Ret,
                        ArrayRef<Value *> Args, BasicBlock::iterator At) {
    SmallVector<Type *, 3> Tys;
    for (Value *A : Args)
      Tys.push_back(A->getType());
    FunctionCallee F =
        M.getOrInsertFunction(Name, FunctionType::get(Ret, Tys, false));
    cast<Function>(F.getCallee())->setCallingConv(CallingConv::SPIR_FUNC);
    cast<Function>(F.getCallee())->addFnAttr(Attribute::Convergent);
    auto *CI = CallInst::Create(F, Args, "", At);
    CI->setCallingConv(CallingConv::SPIR_FUNC);
    return CI;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    SmallVector<CallInst *, 8> Sites;
    for (Instruction &I : instructions(F)) {
      // The calls this adds would mix uncontrolled with controlled convergence.
      if (auto *CB = dyn_cast<CallBase>(&I);
          CB && CB->getOperandBundle(LLVMContext::OB_convergencectrl))
        return PreservedAnalyses::all();
      if (auto *CI = dyn_cast<CallInst>(&I); CI && CI->getCalledFunction() &&
                                             !CI->hasOperandBundles() &&
                                             !CI->isMustTailCall())
        if (StringRef N = CI->getCalledFunction()->getName();
            N.size() == 23 && N.starts_with("_Z17sub_group_shuffle") &&
            StringRef("ijlmf").contains(N[21]))
          Sites.push_back(CI);
    }

    Module &M = *F.getParent();
    Type *I32 = Type::getInt32Ty(M.getContext());
    Instruction *Entry = &*F.getEntryBlock().getFirstInsertionPt();
    bool Changed = false;
    for (CallInst *CI : Sites) {
      Type *Ty = CI->getType();
      std::string Name = "__chip_sg_shift_";
      Name += CI->getCalledFunction()->getName()[21];
      // The index is a shift by construction: no test needed.
      if (auto PD = provenShift(CI->getArgOperand(1))) {
        CallInst *Shift =
            call(M, Name, Ty,
                 {CI->getArgOperand(0), CI->getArgOperand(1),
                  ConstantInt::get(I32, *PD, true)},
                 CI->getIterator());
        CI->replaceAllUsesWith(Shift);
        CI->eraseFromParent();
        Changed = true;
        continue;
      }
      int64_t D = 0;
      SmallPtrSet<Value *, 16> Seen;
      if (!isHoistable(CI->getArgOperand(1), D, Seen) || !D || D != (int32_t)D)
        continue;
      DenseMap<Value *, Value *> Copies;
      // Frozen: lanes that never reach the shuffle may compute poison here.
      Value *Idx = new FreezeInst(hoist(CI->getArgOperand(1), Entry, Copies),
                                  "", Entry->getIterator());
      Value *DV = ConstantInt::get(I32, D, true);
      auto *Ok = new ICmpInst(
          Entry->getIterator(), ICmpInst::ICMP_NE,
          call(M, "__chip_sg_shift_ok", I32, {Idx, DV}, Entry->getIterator()),
          ConstantInt::get(I32, 0));
      Instruction *Then, *Else;
      SplitBlockAndInsertIfThenElse(Ok, CI->getIterator(), &Then, &Else);
      BasicBlock *Tail = CI->getParent();
      CI->moveBefore(Else->getIterator());
      CallInst *Fast =
          call(M, Name, Ty, {CI->getArgOperand(0), CI->getArgOperand(1), DV},
               Then->getIterator());
      PHINode *Phi = PHINode::Create(Ty, 2, "", Tail->begin());
      CI->replaceAllUsesWith(Phi);
      Phi->addIncoming(Fast, Then->getParent());
      Phi->addIncoming(CI, Else->getParent());
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// WORKAROUND(CHIP-SPV/chipStar#1703, no upstream report): the SPIR-V backend
// indexes an initializer's byte offset into the global's own type. Remove
// when it offsets by bytes.
static bool retypeToBytes(GlobalVariable &GV) {
  Type *I8 = Type::getInt8Ty(GV.getContext());
  if (auto *Ty = dyn_cast<ArrayType>(GV.getValueType());
      Ty && Ty->getElementType() == I8)
    return true;
  if (!GV.hasLocalLinkage() || !GV.hasDefinitiveInitializer())
    return false;
  const DataLayout &DL = GV.getParent()->getDataLayout();
  Constant *Init = GV.getInitializer();
  auto *Ty = ArrayType::get(I8, DL.getTypeAllocSize(GV.getValueType()));
  Constant *Bytes = ConstantAggregateZero::get(Ty);
  if (!Init->isNullValue()) {
    // The most constituents one OpConstantComposite can hold.
    if (Ty->getNumElements() > 65532)
      return false;
    SmallVector<uint8_t, 64> Data;
    for (uint64_t I = 0; I < Ty->getNumElements(); ++I) {
      // Null for a byte of a pointer or of undef.
      auto *B = dyn_cast_or_null<ConstantInt>(
          ConstantFoldLoadFromConst(Init, I8, APInt(64, I), DL));
      if (!B)
        return false;
      Data.push_back(B->getZExtValue());
    }
    Bytes = ConstantDataArray::get(GV.getContext(), Data);
  }
  if (!GV.getAlign())
    GV.setAlignment(DL.getPreferredAlign(&GV));
  GV.replaceInitializer(Bytes);
  return true;
}

// WORKAROUND(CHIP-SPV/chipStar#1693, CHIP-SPV/chipStar#1695; no upstream
// reports): in a global initializer, the in-tree SPIR-V backend aborts on a
// getelementptr over an addrspacecast of a global, and IGC stores 0 for it.
// Rewrites it as an addrspacecast of the getelementptr. Remove when both
// handle the original and #1703 is fixed.
class HipOffsetBeforeCastPass
    : public HipRequiredPassInfoMixin<HipOffsetBeforeCastPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
    // Literal indices: rewriting one entry then cannot change, and free,
    // another.
    auto IsOffset = [](User *U, User *CE) {
      auto *GEP = dyn_cast<GEPOperator>(U);
      return GEP && isa<ConstantExpr>(U) && GEP->getPointerOperand() == CE &&
             all_of(GEP->indices(),
                    [](Value *Idx) { return isa<ConstantInt>(Idx); });
    };
    auto IsCast = [](User *U) {
      auto *CE = dyn_cast<ConstantExpr>(U);
      return CE && CE->getOpcode() == Instruction::AddrSpaceCast;
    };
    SmallVector<std::pair<GlobalVariable *, GEPOperator *>, 8> Work;
    for (GlobalVariable &GV : M.globals()) {
      GV.removeDeadConstantUsers();
      // Retype GV only if a rewrite below reaches a constant.
      if (none_of(GV.users(), [&](User *CE) {
            return IsCast(CE) && any_of(CE->users(), [&](User *U) {
                     return IsOffset(U, CE) &&
                            !all_of(U->users(), IsaPred<Instruction>);
                   });
          }) ||
          !retypeToBytes(GV))
        continue;
      for (User *CE : GV.users())
        if (IsCast(CE))
          for (User *U : CE->users())
            if (IsOffset(U, CE))
              Work.emplace_back(&GV, cast<GEPOperator>(U));
    }
    for (auto [GV, GEP] : Work) {
      SmallVector<Value *, 4> Idx(GEP->idx_begin(), GEP->idx_end());
      Constant *Offset = ConstantExpr::getGetElementPtr(
          GEP->getSourceElementType(), GV, Idx, GEP->getNoWrapFlags(),
          GEP->getInRange());
      // Direct instruction operands compile fine with the original shape.
      GEP->replaceUsesWithIf(
          ConstantExpr::getAddrSpaceCast(Offset, GEP->getType()),
          [](Use &U) { return !isa<Instruction>(U.getUser()); });
    }
    return Work.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
  static bool isRequired() { return true; }
};

// Insert a helper that adds a pass with HipVerify validation
template <typename PassT>
static void
addPassWithVerification(ModulePassManager &MPM, PassT &&P,
                        const std::string &Name,
                        bool Verify = HipVerifyPass::isVerificationEnabled()) {
  MPM.addPass(std::forward<PassT>(P));
  if (Verify) {
    // Use HipVerify pass with the name of the pass that just ran (no summary printing)
    // This will always run even if the previous pass failed
    MPM.addPass(HipVerifyPass(Name, false));
  }
}

static void addFullLinkTimePasses(ModulePassManager &MPM) {
  MPM.addPass(HipFixOpenCLMDPass()); // must be first or else we get OCL Version mismatch

#ifndef CHIP_KEEP_KERNEL_DEBUG_INFO
  // No SPIR-V producer emits debug information our consumers accept, so drop it
  // up front unless the build opted in (-DCHIP_KEEP_KERNEL_DEBUG_INFO=ON, which
  // only makes sense on Intel Data Center GPU Max). Doing it here also spares
  // the passes below from keeping debug metadata consistent as they erase
  // globals and functions. See HipStripDebugInfo.cpp.
  MPM.addPass(HipStripDebugInfoPass());
#endif

  // Clear any previous results at the start of a new pipeline
  HipVerifyPass::clearResults();

  // Initial verification
  MPM.addPass(HipVerifyPass("Pre-HIP passes", false)); // false = don't print summary yet

  // Use HipVerify for intermediate passes without printing summary
  addPassWithVerification(MPM, HipSanityChecksPass(), "HipSanityChecksPass");

  /// For extracting name expression to lowered name expressions (hiprtc).
  addPassWithVerification(MPM, HipEmitLoweredNamesPass(), "HipEmitLoweredNamesPass");

  // Remove attributes that may prevent the device code from being optimized.
  addPassWithVerification(MPM, RemoveNoInlineOptNoneAttrsPass(), "RemoveNoInlineOptNoneAttrsPass");

  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(HipLowerSwitchPass()), "HipLowerSwitchPass");

  // Before HipDynMem, which cannot rewrite a shared address in an initializer.
  addPassWithVerification(MPM, HipSharedAddrLocalInitPass(),
                          "HipSharedAddrLocalInitPass");

  // Run a collection of passes run at device link time.
  addPassWithVerification(MPM, HipDynMemExternReplaceNewPass(), "HipDynMemExternReplaceNewPass");
  // Should be after the HipDynMemExternReplaceNewPass which relies on detecting
  // dynamic shared memories being modeled as zero length arrays.
  addPassWithVerification(MPM, HipLowerZeroLengthArraysPass(), "HipLowerZeroLengthArraysPass");

  // Prepare device code for texture function lowering which does not yet work
  // on non-inlined code and local variables of hipTextureObject_t type.
  addPassWithVerification(MPM, RemoveNoInlineOptNoneAttrsPass(), "RemoveNoInlineOptNoneAttrsPass-2");
  // Increase getInlineParams argument for more aggressive inlining.
  addPassWithVerification(MPM, ModuleInlinerWrapperPass(getInlineParams(1000)), "ModuleInlinerWrapperPass");
#if LLVM_VERSION_MAJOR < 14
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(SROA()), "SROA");
#elif LLVM_VERSION_MAJOR < 16
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(SROAPass()), "SROAPass");
#else
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(SROAPass(SROAOptions::PreserveCFG)), "SROAPass-PreserveCFG");
#endif

  addPassWithVerification(MPM, HipTextureLoweringPass(), "HipTextureLoweringPass");

  // TODO: Update printf pass for HIP-Clang 14+. It now triggers an assert:
  //
  //  Assertion `isa<X>(Val) && "cast<Ty>() argument of incompatible type!"'
  //  failed.
  addPassWithVerification(MPM, HipPrintfToOpenCLPrintfPass(), "HipPrintfToOpenCLPrintfPass");
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(HipDefrostPass()), "HipDefrostPass");
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(HipLowerMemsetPass()), "HipLowerMemsetPass");
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(HipLowerFPAtomicMinMaxPass()), "HipLowerFPAtomicMinMaxPass");
  // OpenCL SPIR-V consumers implement 32 and 64 bit atomics only; rewrite 8
  // and 16 bit ones onto their containing word. Runs after the fmin / fmax
  // expansion so the i16 cmpxchg it produces for half gets lowered too, and
  // before InferAddressSpaces so the word address it forms with a GEP is
  // still narrowed to the global or local address space.
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(HipLowerSubwordAtomicsPass()), "HipLowerSubwordAtomicsPass");
  addPassWithVerification(MPM, HipLowerRoundIntrinsicsPass(), "HipLowerRoundIntrinsicsPass");
  addPassWithVerification(MPM, HipAbortPass(), "HipAbortPass");
  // This pass must appear after HipDynMemExternReplaceNewPass.
  addPassWithVerification(MPM, HipGlobalVariablesPass(), "HipGlobalVariablesPass");
  addPassWithVerification(MPM, HipOffsetBeforeCastPass(), "HipOffsetBeforeCastPass");

  // This pass must be last one that modifies kernel parameter list.
  addPassWithVerification(MPM, HipKernelArgSpillerPass(), "HipKernelArgSpillerPass");

  // After the spiller, so the pin lands on the kernels it creates.
  addPassWithVerification(MPM, HipWarpsPass(), "HipWarpsPass");

  // After every pass that can create a copy, so a zero length one it emits is
  // erased too, and before the DCE below, so the address computations feeding
  // an erased llvm.prefetch go with it.
  addPassWithVerification(MPM, HipLowerHintIntrinsicsPass(),
                          "HipLowerHintIntrinsicsPass");

  // Remove dead code left over by HIP lowering passes and kept alive by
  // llvm.used and llvm.compiler.used intrinsic variable.
  addPassWithVerification(MPM, HipStripUsedIntrinsicsPass(), "HipStripUsedIntrinsicsPass");

  // Internalize all __device__ functions (spir_kernels) so the follow-up DCE
  // passes cleans-ups the unused ones.
  addPassWithVerification(MPM, InternalizePass(preserveDuringInternalize), "InternalizePass");
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(DCEPass()), "DCEPass");
  addPassWithVerification(MPM, GlobalDCEPass(), "GlobalDCEPass");
  // After GlobalDCE: helpers inlined into every caller are gone by now.
  addPassWithVerification(MPM, HipUnloweredTexturePass(), "HipUnloweredTexturePass");

  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(InferAddressSpacesPass(4u)), "InferAddressSpacesPass");

  // Move vtable function pointers into the generic address space. Runs after
  // inlining and InferAddressSpaces so it only sees the indirect calls that
  // genuinely survive into the SPIR-V module.
  addPassWithVerification(MPM, HipFunctionPointerASPass(), "HipFunctionPointerASPass");

  addPassWithVerification(MPM, HipIGBADetectorPass(), "HipIGBADetectorPass");

  // A volatile global access carries CUDA's ld.volatile / st.volatile meaning
  // (an access that bypasses the core's cache) and SPIR-V's Volatile memory
  // operand does not, so rewrite them into relaxed device-scope atomics, which
  // the SPIR-V producers emit as OpAtomicLoad / OpAtomicStore.
  addPassWithVerification(MPM, createModuleToFunctionPassAdaptor(HipLowerVolatileAccessesPass()), "HipLowerVolatileAccessesPass");

  // Fix InvalidBitWidth errors due to non-standard integer types
  addPassWithVerification(MPM, HipPromoteIntsPass(), "HipPromoteIntsPass");

  // Expand llvm.{u,s}mul.with.overflow, which clang emits for device-side
  // array-new and __builtin_mul_overflow. Left in place, the backend lane
  // emits OpUMulExtended, which IGC rejects with an undefined reference to
  // _Z20__spirv_UMulExtendedll, and the translator lane cannot lower the
  // signed intrinsic at all. Either failure takes down every kernel in the
  // module.
  addPassWithVerification(MPM, HipLowerOverflowIntrinsicsPass(),
                          "HipLowerOverflowIntrinsicsPass");

  // WORKAROUND(CHIP-SPV/chipStar#1577, llvm/llvm-project#217948): LLVM 23's
  // SROA folds a struct of pointers into <N x ptr>, which the in-tree backend
  // asserts on and llvm-spirv will not translate without
  // SPV_INTEL_masked_gather_scatter, an extension current IGC rejects. Carry
  // such values as integer vectors instead. Remove once the SPIR-V path
  // handles <N x ptr> itself.
  addPassWithVerification(MPM, HipLowerPointerVectorsPass(),
                          "HipLowerPointerVectorsPass");

  // Must be last: removes __chip_*/__hip_* globals and stubs their users.
  // Runs after HipIGBADetectorPass which creates __chip_module_has_no_IGBAs.
  addPassWithVerification(MPM, HipCleanupPass(), "HipCleanupPass");

#ifdef CHIP_LLVM_USE_INTERGRATED_SPIRV
  // After every pass that creates or removes FP operations or calls.
  addPassWithVerification(MPM, HipFPContractPass(), "HipFPContractPass");
  // WORKAROUND(CHIP-SPV/chipStar#1958, llvm/llvm-project (not yet reported)): see the pass.
  addPassWithVerification(
      MPM, createModuleToFunctionPassAdaptor(HipLowerMemmovePass()),
      "HipLowerMemmovePass");
#endif

  // Steers SPIR-V emission away from an access chain form IGC miscompiles.
  // Runs last so nothing downstream reintroduces the canonicalized shape.
  addPassWithVerification(MPM, HipCanonicalizeGEPPass(),
                          "HipCanonicalizeGEPPass");

  // WORKAROUND(CHIP-SPV/chipStar#1891, KhronosGroup/SPIRV-LLVM-Translator#3918, llvm/llvm-project#209232): see the pass.
  addPassWithVerification(
      MPM, createModuleToFunctionPassAdaptor(HipLowerSitofpI1Pass()),
      "HipLowerSitofpI1Pass");

  // WORKAROUND(CHIP-SPV/chipStar#1896, intel/intel-graphics-compiler (not yet reported)): see the pass.
  addPassWithVerification(
      MPM, createModuleToFunctionPassAdaptor(HipFloatShufflePass()),
      "HipFloatShufflePass");

#ifndef CHIP_MALI_GPU_WORKAROUNDS
  // WORKAROUND(CHIP-SPV/chipStar#1978, intel/intel-graphics-compiler: no upstream issue yet): see the pass.
  // After HipFloatShufflePass, so float shuffles shift as floats. Not on Mali,
  // whose clLinkProgram cannot link the rtdevlib.
  addPassWithVerification(
      MPM, createModuleToFunctionPassAdaptor(HipShuffleShiftPass()),
      "HipShuffleShiftPass");
#endif

  // WORKAROUND(CHIP-SPV/chipStar#1680, KhronosGroup/SPIRV-LLVM-Translator#3866): llvm-spirv emits one OpPhi entry per LLVM phi entry, duplicating predecessors. Remove when the pinned llvm_release branch includes #3866.
  // Last CFG change before SPIR-V emission, so nothing merges the forwarding blocks back.
  addPassWithVerification(
      MPM, createModuleToFunctionPassAdaptor(HipCoalesceDuplicatePhiPredsPass()),
      "HipCoalesceDuplicatePhiPredsPass");

  // Final verification pass with summary printing
  MPM.addPass(HipVerifyPass("Post-HIP passes", true)); // true = print final summary
}

// The native Vulkan pipeline; it needs LLVM 24's SPIR-V shader intrinsics.
#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
// An integer made into a buffer pointer is an address the client passed: it
// goes through a local slot, since the backend takes addresses only from
// pointers loaded from memory.
class HipVulkanIntToPtrPass
    : public HipRequiredPassInfoMixin<HipVulkanIntToPtrPass> {
  // V is computed from the address of a local or shared variable.
  static bool fromVariable(Value *V, SmallPtrSetImpl<Value *> &Seen) {
    if (!Seen.insert(V).second)
      return false;
    if (auto *P = dyn_cast<PtrToIntOperator>(V)) {
      const Value *O = getUnderlyingObject(P->getPointerOperand());
      return isa<AllocaInst>(O) || isa<GlobalVariable>(O);
    }
    auto *I = dyn_cast<Instruction>(V);
    return I && (isa<BinaryOperator, PHINode, SelectInst, CastInst>(I)) &&
           any_of(I->operands(),
                  [&](Value *Op) { return fromVariable(Op, Seen); });
  }

  // Loads and stores of buffer pointers in a local, each with the GEPs from the
  // local to it. False on any other use.
  struct Access {
    Instruction *I;
    SmallVector<GEPOperator *, 4> Path;
  };
  static bool isBufferArg(const Value *V) {
    auto *A = dyn_cast<Argument>(V);
    if (!A || A->hasByValAttr())
      return false;
    unsigned AS = cast<PointerType>(A->getType())->getAddressSpace();
    return AS == SPIRV_CROSSWORKGROUP_AS || AS == SPIRV_GENERIC_AS;
  }

  static bool accesses(Value *V, Type *&PT, SmallVectorImpl<GEPOperator *> &Path,
                       SmallVectorImpl<Access> &Out,
                       SmallVectorImpl<Instruction *> &Dead) {
    for (User *U : V->users()) {
      auto *I = dyn_cast<Instruction>(U);
      if (!I)
        return false;
      if (auto *G = dyn_cast<GetElementPtrInst>(I)) {
        Path.push_back(cast<GEPOperator>(G));
        bool OK = accesses(G, PT, Path, Out, Dead);
        Path.pop_back();
        if (!OK)
          return false;
        Dead.push_back(G);
      } else if (isa<AddrSpaceCastInst>(I)) {
        if (!accesses(I, PT, Path, Out, Dead))
          return false;
        Dead.push_back(I);
      } else if (I->isLifetimeStartOrEnd()) {
        Dead.push_back(I);
      } else {
        auto *St = dyn_cast<StoreInst>(I);
        if (!isa<LoadInst>(I) && !(St && St->getValueOperand() != V))
          return false;
        auto *T = dyn_cast<PointerType>(getLoadStoreType(I));
        if (!T || (PT && T != PT) ||
            (T->getAddressSpace() != SPIRV_CROSSWORKGROUP_AS &&
             T->getAddressSpace() != SPIRV_GENERIC_AS))
          return false;
        // Only buffers the kernel was given have an address.
        if (St && !isBufferArg(getUnderlyingObject(St->getValueOperand())))
          return false;
        PT = T;
        Out.push_back({I, {Path.begin(), Path.end()}});
      }
    }
    return true;
  }

  // A local holding buffer pointers, read at a run-time offset (rocPRIM's
  // lookback prefix arrays), has no Vulkan form: keep the addresses as integers.
  static bool intTable(AllocaInst &A, const DataLayout &DL) {
    Type *PT = nullptr;
    SmallVector<GEPOperator *, 4> Path;
    SmallVector<Access, 8> Accs;
    SmallVector<Instruction *, 8> Dead;
    if (A.isArrayAllocation() || !A.getAllocatedType()->isAggregateType() ||
        !accesses(&A, PT, Path, Accs, Dead) || !PT ||
        none_of(Accs, [](const Access &X) {
          return any_of(X.Path, [](GEPOperator *G) {
            return !G->hasAllConstantIndices();
          });
        }))
      return false;
    Type *IntTy = DL.getIntPtrType(PT);
    unsigned Size = DL.getTypeStoreSize(IntTy);
    auto *NT = ArrayType::get(
        IntTy, divideCeil(DL.getTypeAllocSize(A.getAllocatedType()), Size));
    auto *NA = new AllocaInst(NT, A.getAddressSpace(), "", A.getIterator());
    for (Access &X : Accs) {
      IRBuilder<> B(X.I);
      Value *Off = B.getInt64(0);
      for (GEPOperator *G : X.Path)
        Off = B.CreateAdd(Off, B.CreateSExtOrTrunc(emitGEPOffset(&B, DL, G),
                                                   B.getInt64Ty()));
      Value *P = B.CreateInBoundsGEP(
          NT, NA, {B.getInt64(0), B.CreateLShr(Off, Log2_32(Size))});
      if (auto *St = dyn_cast<StoreInst>(X.I)) {
        B.CreateStore(B.CreatePtrToInt(St->getValueOperand(), IntTy), P);
      } else {
        X.I->replaceAllUsesWith(
            B.CreateIntToPtr(B.CreateLoad(IntTy, P), PT));
      }
      X.I->eraseFromParent();
    }
    // Recorded after their users.
    for (Instruction *I : Dead)
      I->eraseFromParent();
    A.eraseFromParent();
    return true;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    AllocaInst *Slot = nullptr;
    bool Tables = false;
    SmallVector<AllocaInst *, 8> Locals;
    for (Instruction &I : F.getEntryBlock())
      if (auto *A = dyn_cast<AllocaInst>(&I))
        Locals.push_back(A);
    for (AllocaInst *A : Locals)
      Tables |= intTable(*A, DL);
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *C = dyn_cast<IntToPtrInst>(&I);
      SmallPtrSet<Value *, 8> Seen;
      if (!C || isa<PtrToIntOperator>(C->getOperand(0)) ||
          (C->getAddressSpace() != SPIRV_CROSSWORKGROUP_AS &&
           C->getAddressSpace() != SPIRV_GENERIC_AS) ||
          fromVariable(C->getOperand(0), Seen))
        continue;
      Type *IntTy = DL.getIntPtrType(C->getType());
      if (!Slot)
        Slot = new AllocaInst(IntTy, DL.getAllocaAddrSpace(), "",
                              F.getEntryBlock().getFirstInsertionPt());
      IRBuilder<> B(C);
      B.CreateStore(B.CreateZExtOrTrunc(C->getOperand(0), IntTy), Slot);
      C->replaceAllUsesWith(B.CreateLoad(C->getType(), Slot));
      C->eraseFromParent();
    }
    return Slot || Tables ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};
#endif

#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
// Erases globals nothing uses. chipStar's runtime globals are
// externally_initialized, which keeps Internalize and GlobalDCE off them, and
// Vulkan has no linking to resolve them.
class HipDropUnusedGlobalsPass
    : public HipRequiredPassInfoMixin<HipDropUnusedGlobalsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
      GV.removeDeadConstantUsers();
      if (GV.use_empty() && !GV.getName().starts_with("llvm.")) {
        GV.eraseFromParent();
        Changed = true;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Vulkan allows OpFDiv an error of 2.5 ulp and Mesa's ANV divides through a
// reciprocal; HIP division is correctly rounded unless fast math allows
// otherwise. Devices may flush subnormals, so the operands are split by
// integer operations into significands in [1, 2) and exponents, their quotient
// is refined with FMA residual steps, and the result is assembled, subnormal
// rounding included, from integers.
class HipVulkanPreciseDivPass
    : public HipRequiredPassInfoMixin<HipVulkanPreciseDivPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    auto Arcp = [](Value *V) {
      if (auto *I = dyn_cast<Instruction>(V))
        I->setHasAllowReciprocal(true);
      return V;
    };
    SmallVector<BinaryOperator *, 8> Divs;
    for (Instruction &I : instructions(F))
      if (auto *BO = dyn_cast<BinaryOperator>(&I);
          BO && BO->getOpcode() == Instruction::FDiv &&
          !BO->hasAllowReciprocal() &&
          // OpFDiv's own bound is enough for a division allowed 2.5 ulp.
          cast<FPMathOperator>(BO)->getFPAccuracy() < 2.5f &&
          (BO->getType()->getScalarType()->isFloatTy() ||
           BO->getType()->getScalarType()->isDoubleTy()))
        Divs.push_back(BO);
    for (BinaryOperator *D : Divs) {
      IRBuilder<> B(D);
      Type *T = D->getType();
      bool IsDouble = T->getScalarType()->isDoubleTy();
      unsigned Bits = IsDouble ? 64 : 32, Mant = IsDouble ? 52 : 23;
      uint64_t Bias = IsDouble ? 1023 : 127, MantMask = (1ull << Mant) - 1;
      Type *IT = T->getWithNewType(B.getIntNTy(Bits));
      auto C = [&](double V) { return ConstantFP::get(T, V); };
      auto I = [&](uint64_t V) { return ConstantInt::get(IT, V); };
      auto Fma = [&](Value *X, Value *Y, Value *Z) {
        return B.CreateIntrinsic(Intrinsic::fma, {T}, {X, Y, Z});
      };
      Value *A = D->getOperand(0), *Bv = D->getOperand(1);
      Value *AI = B.CreateBitCast(A, IT), *BI = B.CreateBitCast(Bv, IT);
      Value *Sign =
          B.CreateAnd(B.CreateXor(AI, BI), I(1ull << (Bits - 1)));
      Value *AbsA = B.CreateAnd(AI, I((1ull << (Bits - 1)) - 1)),
            *AbsB = B.CreateAnd(BI, I((1ull << (Bits - 1)) - 1));
      // |x| = M * 2^(E - Bias) with M in [1, 2); a subnormal is converted from
      // its integer significand, which is exact and normal.
      auto Split = [&](Value *Abs, Value *&M, Value *&E) {
        Value *Sub = B.CreateICmpULT(Abs, I(1ull << Mant));
        Value *X = B.CreateSelect(
            Sub, B.CreateBitCast(B.CreateUIToFP(Abs, T), IT), Abs);
        Value *Field = B.CreateLShr(X, I(Mant));
        E = B.CreateSelect(Sub, B.CreateSub(Field, I(Bias + Mant - 1)), Field);
        M = B.CreateBitCast(B.CreateOr(B.CreateAnd(X, I(MantMask)),
                                       I(Bias << Mant)),
                            T);
      };
      Value *MA, *EA, *MB, *EB;
      Split(AbsA, MA, EA);
      Split(AbsB, MB, EB);
      Value *R0 = Arcp(B.CreateFDiv(C(1.0), MB));
      // One Newton step on the reciprocal: the residual step needs it close to
      // decide quotients just past a rounding midpoint.
      Value *R = Fma(Fma(B.CreateFNeg(MB), R0, C(1.0)), R0, R0);
      Value *Q = B.CreateFMul(MA, R);
      for (int Step = 0; Step < (IsDouble ? 2 : 1); ++Step)
        Q = Fma(Fma(B.CreateFNeg(Q), MB, MA), R, Q);
      // The residual of q is exact: if it exceeds half the gap to the
      // neighbour beyond it, or ties on an odd q, q is one ulp off.
      Value *QBits = B.CreateBitCast(Q, IT);
      Value *Res = Fma(B.CreateFNeg(Q), MB, MA);
      Value *Next = B.CreateBitCast(
          B.CreateSelect(B.CreateFCmpOGE(Res, C(0.0)),
                         B.CreateAdd(QBits, I(1)), B.CreateSub(QBits, I(1))),
          T);
      Value *AbsRes = B.CreateUnaryIntrinsic(Intrinsic::fabs, Res);
      Value *Half = B.CreateFMul(
          B.CreateFMul(
              B.CreateUnaryIntrinsic(Intrinsic::fabs, B.CreateFSub(Next, Q)),
              MB),
          C(0.5));
      Value *Off = B.CreateOr(
          B.CreateFCmpOGT(AbsRes, Half),
          B.CreateAnd(B.CreateFCmpOEQ(AbsRes, Half),
                      B.CreateTrunc(QBits, IT->getWithNewType(B.getInt1Ty()))));
      Q = B.CreateSelect(Off, Next, Q);
      QBits = B.CreateBitCast(Q, IT);
      Res = Fma(B.CreateFNeg(Q), MB, MA);
      // The result's biased exponent; q is in (0.5, 2).
      Value *Diff = B.CreateSub(EA, EB);
      Value *EF = B.CreateAdd(B.CreateLShr(QBits, I(Mant)), Diff);
      Value *Normal = B.CreateAdd(QBits, B.CreateShl(Diff, I(Mant)));
      // Subnormal: shift the significand right, rounding to nearest even with
      // the residual as the bits below q.
      Value *Sh = B.CreateBinaryIntrinsic(
          Intrinsic::smin,
          B.CreateBinaryIntrinsic(Intrinsic::smax, B.CreateSub(I(1), EF), I(1)),
          I(Mant + 2));
      Value *Sig = B.CreateOr(B.CreateAnd(QBits, I(MantMask)), I(1ull << Mant));
      Value *Kept = B.CreateLShr(Sig, Sh);
      Value *Rem = B.CreateAnd(Sig, B.CreateSub(B.CreateShl(I(1), Sh), I(1)));
      Value *HalfI = B.CreateShl(I(1), B.CreateSub(Sh, I(1)));
      Value *Up = B.CreateOr(
          B.CreateICmpUGT(Rem, HalfI),
          B.CreateAnd(
              B.CreateICmpEQ(Rem, HalfI),
              B.CreateOr(B.CreateFCmpOGT(Res, C(0.0)),
                         B.CreateAnd(B.CreateFCmpOEQ(Res, C(0.0)),
                                     B.CreateTrunc(Kept, IT->getWithNewType(
                                                             B.getInt1Ty()))))));
      Value *Subnormal = B.CreateAdd(Kept, B.CreateZExt(Up, IT));
      Value *Inf = I((2 * Bias + 1) << Mant);
      Value *Mag = B.CreateSelect(
          B.CreateICmpSGE(EF, I(2 * Bias + 1)), Inf,
          B.CreateSelect(B.CreateICmpSGT(EF, I(0)), Normal, Subnormal));
      // Zeros and infinities by class; NaN from the plain division.
      Value *AZero = B.CreateICmpEQ(AbsA, I(0)),
            *BZero = B.CreateICmpEQ(AbsB, I(0)),
            *AInf = B.CreateICmpEQ(AbsA, Inf), *BInf = B.CreateICmpEQ(AbsB, Inf);
      Mag = B.CreateSelect(B.CreateOr(AInf, BZero), Inf,
                           B.CreateSelect(B.CreateOr(AZero, BInf), I(0), Mag));
      Value *NaN = B.CreateOr(
          B.CreateOr(B.CreateICmpUGT(AbsA, Inf), B.CreateICmpUGT(AbsB, Inf)),
          B.CreateOr(B.CreateAnd(AZero, BZero), B.CreateAnd(AInf, BInf)));
      Q = B.CreateSelect(NaN, Arcp(B.CreateFDiv(A, Bv)),
                         B.CreateBitCast(B.CreateOr(Sign, Mag), T));
      D->replaceAllUsesWith(Q);
      D->eraseFromParent();
    }
    // GLSL Sqrt is 1/inversesqrt; the same split gives a correctly rounded one.
    SmallVector<IntrinsicInst *, 8> Sqrts;
    for (Instruction &I : instructions(F))
      if (auto *II = dyn_cast<IntrinsicInst>(&I);
          II && II->getIntrinsicID() == Intrinsic::sqrt &&
          !II->hasApproxFunc() &&
          (II->getType()->getScalarType()->isFloatTy() ||
           II->getType()->getScalarType()->isDoubleTy()))
        Sqrts.push_back(II);
    for (IntrinsicInst *Sq : Sqrts) {
      IRBuilder<> B(Sq);
      Type *T = Sq->getType();
      bool IsDouble = T->getScalarType()->isDoubleTy();
      unsigned Bits = IsDouble ? 64 : 32, Mant = IsDouble ? 52 : 23;
      uint64_t Bias = IsDouble ? 1023 : 127, MantMask = (1ull << Mant) - 1;
      Type *IT = T->getWithNewType(B.getIntNTy(Bits));
      auto C = [&](double V) { return ConstantFP::get(T, V); };
      auto I = [&](uint64_t V) { return ConstantInt::get(IT, V); };
      auto Fma = [&](Value *X, Value *Y, Value *Z) {
        return B.CreateIntrinsic(Intrinsic::fma, {T}, {X, Y, Z});
      };
      Value *X = Sq->getArgOperand(0);
      Value *XI = B.CreateBitCast(X, IT);
      Value *Abs = B.CreateAnd(XI, I((1ull << (Bits - 1)) - 1));
      // x = M * 2^E with M in [1, 4) and E even.
      Value *Sub = B.CreateICmpULT(Abs, I(1ull << Mant));
      Value *N =
          B.CreateSelect(Sub, B.CreateBitCast(B.CreateUIToFP(Abs, T), IT), Abs);
      Value *Field = B.CreateLShr(N, I(Mant));
      Value *E = B.CreateSub(
          B.CreateSelect(Sub, B.CreateSub(Field, I(Bias + Mant - 1)), Field),
          I(Bias));
      Value *Odd = B.CreateTrunc(E, IT->getWithNewType(B.getInt1Ty()));
      Value *M = B.CreateBitCast(
          B.CreateOr(B.CreateAnd(N, I(MantMask)), I(Bias << Mant)), T);
      M = B.CreateSelect(Odd, B.CreateFMul(M, C(2.0)), M);
      Value *S = B.CreateUnaryIntrinsic(Intrinsic::sqrt, M);
      if (auto *SI = dyn_cast<Instruction>(S))
        SI->setHasApproxFunc(true);
      // Newton steps, then one ulp either way by the exact residual.
      for (int Step = 0; Step < (IsDouble ? 2 : 1); ++Step) {
        Value *H = Arcp(B.CreateFDiv(C(0.5), S));
        S = Fma(Fma(B.CreateFNeg(S), S, M), H, S);
      }
      Value *SBits = B.CreateBitCast(S, IT);
      Value *Down = B.CreateBitCast(B.CreateSub(SBits, I(1)), T);
      Value *Up = B.CreateBitCast(B.CreateAdd(SBits, I(1)), T);
      S = B.CreateSelect(
          B.CreateFCmpOLE(Fma(B.CreateFNeg(Down), S, M), C(0.0)), Down, S);
      S = B.CreateSelect(B.CreateFCmpOGT(Fma(B.CreateFNeg(Up), S, M), C(0.0)),
                         Up, S);
      Value *R = B.CreateBitCast(
          B.CreateAdd(B.CreateBitCast(S, IT),
                      B.CreateShl(B.CreateAShr(E, I(1)), I(Mant))),
          T);
      // Zeros, +inf and NaN are their own root; other negatives have none.
      Value *Inf = I((2 * Bias + 1) << Mant);
      Value *Neg = B.CreateAnd(B.CreateICmpSLT(XI, I(0)),
                               B.CreateAnd(B.CreateICmpNE(Abs, I(0)),
                                           B.CreateICmpULE(Abs, Inf)));
      R = B.CreateSelect(
          Neg, ConstantFP::getNaN(T),
          B.CreateSelect(
              B.CreateOr(B.CreateICmpEQ(Abs, I(0)), B.CreateICmpUGE(Abs, Inf)),
              X, R));
      Sq->replaceAllUsesWith(R);
      Sq->eraseFromParent();
    }
    return Divs.empty() && Sqrts.empty() ? PreservedAnalyses::all()
                                         : PreservedAnalyses::none();
  }
};

// Vulkan memory holds no pointers, so a pointer-valued __device__ variable
// that device code only reads (`__device__ float *P = Buf;`) is replaced by
// its initializer and the variable is erased.
class HipVulkanFoldPointerGlobalsPass
    : public HipRequiredPassInfoMixin<HipVulkanFoldPointerGlobalsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
      if (!GV.getValueType()->isPointerTy() || !GV.hasInitializer() ||
          GV.getInitializer()->isNullValue() ||
          GV.getAddressSpace() != SPIRV_CROSSWORKGROUP_AS)
        continue;
      GV.removeDeadConstantUsers();
      SmallVector<LoadInst *, 4> Loads;
      SmallVector<Instruction *, 4> Casts;
      std::function<bool(Value *)> OnlyLoads = [&](Value *V) {
        return all_of(V->users(), [&](User *U) {
          if (isa<AddrSpaceCastOperator>(U)) {
            if (auto *I = dyn_cast<Instruction>(U))
              Casts.push_back(I);
            return OnlyLoads(U);
          }
          auto *L = dyn_cast<LoadInst>(U);
          return L && !L->isVolatile() && L->getType() == GV.getValueType() &&
                 (Loads.push_back(L), true);
        });
      };
      if (!OnlyLoads(&GV) || Loads.empty())
        continue;
      for (LoadInst *L : Loads) {
        L->replaceAllUsesWith(GV.getInitializer());
        L->eraseFromParent();
      }
      for (Instruction *C : reverse(Casts))
        C->eraseFromParent();
      // No storage left: host symbol access fails instead of going stale.
      GV.removeDeadConstantUsers();
      GV.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Erases the abort flag and message when no kernel can abort, and the printf
// buffer when no kernel prints, which tells the runtime not to read them back.
class HipVulkanDropUnusedAbortFlagPass
    : public HipRequiredPassInfoMixin<HipVulkanDropUnusedAbortFlagPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (const char *Name : {ChipDeviceAbortFlagName, ChipDeviceAbortMsgName,
                             "__hipspv_printf_buf"})
      if (GlobalVariable *GV = M.getGlobalVariable(Name)) {
        GV->removeDeadConstantUsers();
        if (GV->use_empty()) {
          GV->eraseFromParent();
          Changed = true;
        }
      }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Mesa's ANV on Intel Arc has neither shaderSharedFloat{32,64}AtomicAdd nor
// shaderSharedInt64Atomics, so a shared float atomic cannot be native: a float
// becomes a compare-and-swap loop on its bits, and wider or narrower types,
// which have no integer atomic of their width, a work-group lock that one
// elected lane of a subgroup at a time takes.
class HipVulkanLockSharedFloatAtomicsPass
    : public HipRequiredPassInfoMixin<HipVulkanLockSharedFloatAtomicsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    SmallVector<AtomicRMWInst *, 8> Work;
    for (Function &F : M)
      for (Instruction &I : instructions(F))
        if (auto *RMW = dyn_cast<AtomicRMWInst>(&I);
            RMW && RMW->getPointerAddressSpace() == SPIRV_WORKGROUP_AS &&
            RMW->getType()->isFloatingPointTy())
          Work.push_back(RMW);
    if (Work.empty())
      return PreservedAnalyses::all();
    LLVMContext &C = M.getContext();
    Type *I32 = Type::getInt32Ty(C);
    auto *Lock = new GlobalVariable(
        M, I32, false, GlobalValue::InternalLinkage, PoisonValue::get(I32),
        "__chip_fatomic_lock", nullptr, GlobalValue::NotThreadLocal,
        SPIRV_WORKGROUP_AS);
    Lock->setAlignment(Align(4));
    SyncScope::ID WG = C.getOrInsertSyncScopeID("workgroup");
    SmallSetVector<Function *, 4> Kernels;
    for (AtomicRMWInst *RMW : Work) {
      Function *F = RMW->getFunction();
      BasicBlock *Pre = RMW->getParent();
      BasicBlock *Exit = Pre->splitBasicBlock(RMW, "fatomic.exit");
      Pre->getTerminator()->eraseFromParent();
      auto *GV = dyn_cast<GlobalVariable>(
          getUnderlyingObject(RMW->getPointerOperand()));
      // Only storage the retype can make integer: a scalar float or an array.
      if (RMW->getType()->isFloatTy() && GV &&
          (GV->getValueType()->isFloatTy() ||
           isa<ArrayType>(GV->getValueType()))) {
        // Lock free: a lane only retries because another one's swap landed.
        IRBuilder<> B(Pre);
        Value *Ptr = RMW->getPointerOperand();
        Value *Init = B.CreateAlignedLoad(I32, Ptr, RMW->getAlign());
        auto *Loop = BasicBlock::Create(C, "fatomic.cas", F, Exit);
        B.CreateBr(Loop);
        B.SetInsertPoint(Loop);
        PHINode *Cur = B.CreatePHI(I32, 2);
        Value *Old = B.CreateBitCast(Cur, RMW->getType());
        Value *New = B.CreateBitCast(
            buildAtomicRMWValue(RMW->getOperation(), B, Old,
                                RMW->getValOperand()),
            I32);
        Value *Pair = B.CreateAtomicCmpXchg(Ptr, Cur, New, RMW->getAlign(),
                                            RMW->getOrdering(),
                                            AtomicOrdering::Monotonic, WG);
        Cur->addIncoming(Init, Pre);
        Cur->addIncoming(B.CreateExtractValue(Pair, 0), Loop);
        B.CreateCondBr(B.CreateExtractValue(Pair, 1), Exit, Loop);
        RMW->replaceAllUsesWith(Old);
        RMW->eraseFromParent();
        continue;
      }
      Kernels.insert(F);
      auto *Try = BasicBlock::Create(C, "fatomic.try", F, Exit);
      auto *Elected = BasicBlock::Create(C, "fatomic.elected", F, Exit);
      auto *Crit = BasicBlock::Create(C, "fatomic.crit", F, Exit);
      auto *Next = BasicBlock::Create(C, "fatomic.next", F, Exit);
      IRBuilder<> B(Pre);
      B.CreateBr(Try);
      B.SetInsertPoint(Try);
      // One elected lane of a subgroup spins alone, so it never waits on a
      // lane of its own subgroup that holds the lock.
      B.CreateCondBr(B.CreateIntrinsic(Intrinsic::spv_wave_is_first_lane, {}),
                     Elected, Next);
      B.SetInsertPoint(Elected);
      Value *Got = B.CreateExtractValue(
          B.CreateAtomicCmpXchg(Lock, B.getInt32(0), B.getInt32(1), Align(4),
                                AtomicOrdering::Acquire,
                                AtomicOrdering::Monotonic, WG),
          1);
      B.CreateCondBr(Got, Crit, Elected);
      B.SetInsertPoint(Crit);
      Value *Old = B.CreateLoad(RMW->getType(), RMW->getPointerOperand());
      Value *New = buildAtomicRMWValue(RMW->getOperation(), B, Old,
                                       RMW->getValOperand());
      B.CreateStore(New, RMW->getPointerOperand());
      B.CreateAtomicRMW(AtomicRMWInst::Xchg, Lock, B.getInt32(0), Align(4),
                        AtomicOrdering::Release, WG);
      B.CreateBr(Next);
      B.SetInsertPoint(Next);
      PHINode *Done = B.CreatePHI(B.getInt1Ty(), 2);
      Done->addIncoming(B.getTrue(), Crit);
      Done->addIncoming(B.getFalse(), Try);
      PHINode *Res = B.CreatePHI(RMW->getType(), 2);
      Res->addIncoming(Old, Crit);
      Res->addIncoming(PoisonValue::get(RMW->getType()), Try);
      B.CreateCondBr(Done, Exit, Try);
      RMW->replaceAllUsesWith(Res);
      RMW->eraseFromParent();
    }
    if (Kernels.empty())
      Lock->eraseFromParent();
    // The first work item clears the lock before anyone takes it.
    for (Function *F : Kernels) {
      IRBuilder<> B(&*F->getEntryBlock().getFirstInsertionPt());
      Value *Lid =
          B.CreateIntrinsic(I32, Intrinsic::spv_flattened_thread_id_in_group, {});
      Instruction *Then = SplitBlockAndInsertIfThen(
          B.CreateICmpEQ(Lid, B.getInt32(0)), B.GetInsertPoint(), false);
      IRBuilder<>(Then).CreateStore(B.getInt32(0), Lock);
      BasicBlock *After = Then->getSuccessor(0);
      IRBuilder<>(After, After->getFirstNonPHIIt())
          .CreateIntrinsic(Intrinsic::spv_group_memory_barrier_with_group_sync,
                           {});
    }
    return PreservedAnalyses::none();
  }
};

// Sums the i32 V over the work group through a shared counter, at the
// builder's position; every thread of the group must reach it.
static Value *blockSum(Module &M, IRBuilder<> &B, Value *V) {
  Type *I32 = B.getInt32Ty();
  auto *Counter = new GlobalVariable(
      M, I32, false, GlobalValue::InternalLinkage, PoisonValue::get(I32),
      "__chip_block_sum", nullptr, GlobalValue::NotThreadLocal, 3);
  auto Barrier = [&] {
    B.CreateIntrinsic(Intrinsic::spv_group_memory_barrier_with_group_sync, {});
  };
  Value *Lid =
      B.CreateIntrinsic(I32, Intrinsic::spv_flattened_thread_id_in_group, {});
  Barrier();
  Instruction *Then = SplitBlockAndInsertIfThen(
      B.CreateICmpEQ(Lid, B.getInt32(0)), &*B.GetInsertPoint(), false);
  IRBuilder<>(Then).CreateStore(B.getInt32(0), Counter);
  B.SetInsertPoint(&*B.GetInsertPoint());
  Barrier();
  B.CreateAtomicRMW(AtomicRMWInst::Add, Counter, V, MaybeAlign(4),
                    AtomicOrdering::Monotonic,
                    M.getContext().getOrInsertSyncScopeID("workgroup"));
  Barrier();
  Value *N = B.CreateLoad(I32, Counter);
  Barrier();
  return N;
}

// Logical SPIR-V has no function pointers: an address-taken device function
// gets a number, and an indirect call switches over the functions of its type.
class HipVulkanLowerIndirectCallsPass
    : public HipRequiredPassInfoMixin<HipVulkanLowerIndirectCallsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    SmallVector<CallInst *> Calls;
    for (Function &F : M)
      for (Instruction &I : instructions(F))
        if (auto *CI = dyn_cast<CallInst>(&I); CI && CI->isIndirectCall())
          Calls.push_back(CI);

    auto *I64 = Type::getInt64Ty(M.getContext());
    auto TakesAddress = [](Use &U) {
      if (isa<GlobalAlias, BlockAddress>(U.getUser()))
        return false;
      auto *CB = dyn_cast<CallBase>(U.getUser());
      return !CB || !CB->isCallee(&U);
    };
    SmallVector<std::pair<Function *, ConstantInt *>> Targets;
    for (Function &F : M)
      if (!F.isDeclaration() && F.getCallingConv() != CallingConv::SPIR_KERNEL &&
          F.hasAddressTaken(nullptr, false, true, true) &&
          any_of(F.uses(), TakesAddress))
        Targets.push_back({&F, ConstantInt::get(cast<IntegerType>(I64),
                                                Targets.size() + 1)});
    bool Changed = false;
    for (Function &F : make_early_inc_range(M))
      Changed |= passAsIntegers(F);
    SmallVector<LoadInst *> NullChecked;
    for (Function &F : M)
      for (Instruction &I : instructions(F))
        if (auto *LI = dyn_cast<LoadInst>(&I);
            LI && LI->getType()->isPointerTy() &&
            LI->getType()->getPointerAddressSpace() == 0 &&
            any_of(LI->users(), [](User *U) {
              auto *Cmp = dyn_cast<ICmpInst>(U);
              return Cmp && isa<ConstantPointerNull>(Cmp->getOperand(1));
            }))
          NullChecked.push_back(LI);
    if (Calls.empty() && Targets.empty() && NullChecked.empty())
      return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();

    for (auto [F, Id] : Targets)
      F->replaceUsesWithIf(ConstantExpr::getIntToPtr(Id, F->getType()),
                           TakesAddress);

    // A stored function's number is stored as the integer it is loaded as.
    for (Function &F : M)
      for (Instruction &I : make_early_inc_range(instructions(F)))
        if (auto *SI = dyn_cast<StoreInst>(&I))
          if (Value *Int = storedNumber(SI)) {
            Value *Old = SI->getValueOperand();
            SI->setOperand(0, Int);
            if (auto *Sel = dyn_cast<SelectInst>(Old); Sel && Sel->use_empty())
              Sel->eraseFromParent();
            Changed = true;
          }

    for (LoadInst *Load : NullChecked)
      loadAsInteger(Load);

    for (CallInst *CI : Calls) {
      IRBuilder<> B(CI);
      if (auto *Load = dyn_cast<LoadInst>(CI->getCalledOperand()))
        loadAsInteger(Load);
      auto *FromInt = dyn_cast<IntToPtrInst>(CI->getCalledOperand());
      Value *Id = FromInt ? B.CreateZExtOrTrunc(FromInt->getOperand(0), I64)
                          : B.CreatePtrToInt(CI->getCalledOperand(), I64);
      CI->setTailCallKind(CallInst::TCK_None);
      BasicBlock *Head = CI->getParent();
      BasicBlock *Tail = Head->splitBasicBlock(CI);
      auto *None = BasicBlock::Create(M.getContext(), "", Head->getParent(), Tail);
      Head->getTerminator()->eraseFromParent();
      auto *Switch = SwitchInst::Create(Id, None, Targets.size(), Head);

      // A pointer to no function here aborts the launch.
      B.SetInsertPoint(None);
      // The argument is the abort message.
      B.CreateCall(M.getOrInsertFunction("__chipspv_abort", B.getVoidTy(),
                                         B.getPtrTy(4)),
                   ConstantPointerNull::get(B.getPtrTy(4)));
      B.CreateBr(Tail);

      PHINode *Result = nullptr;
      if (!CI->getType()->isVoidTy()) {
        B.SetInsertPoint(Tail, Tail->begin());
        Result = B.CreatePHI(CI->getType(), Targets.size() + 1);
        Result->addIncoming(PoisonValue::get(CI->getType()), None);
      }
      for (auto [F, Num] : Targets) {
        if (F->getFunctionType() != CI->getFunctionType() ||
            any_of(seq(CI->arg_size()), [&, F = F](unsigned I) {
              return F->getParamByValType(I) != CI->getParamByValType(I);
            }))
          continue;
        auto *Case =
            BasicBlock::Create(M.getContext(), "", Head->getParent(), Tail);
        Switch->addCase(Num, Case);
        B.SetInsertPoint(Case);
        auto *Direct = cast<CallInst>(B.Insert(CI->clone()));
        Direct->setCalledFunction(F);
        B.CreateBr(Tail);
        if (Result)
          Result->addIncoming(Direct, Case);
      }
      if (Result)
        CI->replaceAllUsesWith(Result);
      CI->eraseFromParent();
      if (FromInt && FromInt->use_empty())
        FromInt->eraseFromParent();
    }
    return PreservedAnalyses::none();
  }

private:
  // The integer to store when SI stores a function's number, or one of a
  // select's two, else null.
  static Value *storedNumber(StoreInst *SI) {
    auto Number = [](Value *V) -> Constant * {
      if (isa<ConstantPointerNull>(V))
        return ConstantInt::get(Type::getInt64Ty(V->getContext()), 0);
      auto *CE = dyn_cast<ConstantExpr>(V);
      return CE && CE->getOpcode() == Instruction::IntToPtr &&
                     CE->getOperand(0)->getType()->isIntegerTy(64)
                 ? CE->getOperand(0)
                 : nullptr;
    };
    Value *V = SI->getValueOperand();
    if (!V->getType()->isPointerTy() || V->getType()->getPointerAddressSpace())
      return nullptr;
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      Value *T = Sel->getTrueValue(), *F = Sel->getFalseValue();
      Constant *TN = Number(T), *FN = Number(F);
      if (!TN || !FN || (!isa<ConstantExpr>(T) && !isa<ConstantExpr>(F)))
        return nullptr;
      return IRBuilder<>(SI).CreateSelect(Sel->getCondition(), TN, FN);
    }
    return Number(V);
  }

  // Loaded as an integer, a function pointer in a struct or a device variable
  // is not taken for a data pointer by the later passes.
  static void loadAsInteger(LoadInst *Load) {
    IRBuilder<> B(Load);
    Value *Int = B.CreateAlignedLoad(B.getInt64Ty(), Load->getPointerOperand(),
                                     Load->getAlign(), Load->isVolatile());
    for (User *U : make_early_inc_range(Load->users())) {
      auto *Cmp = dyn_cast<ICmpInst>(U);
      if (!Cmp || !isa<ConstantPointerNull>(Cmp->getOperand(1)))
        continue;
      B.SetInsertPoint(Cmp);
      Cmp->replaceAllUsesWith(
          B.CreateICmp(Cmp->getPredicate(), Int, B.getInt64(0)));
      Cmp->eraseFromParent();
    }
    if (!Load->use_empty()) {
      B.SetInsertPoint(Load);
      Load->replaceAllUsesWith(B.CreateIntToPtr(Int, Load->getType()));
    }
    Load->eraseFromParent();
  }

  // A kernel's data pointers are CrossWorkgroup, so a generic one that is not
  // byval points to a function: the kernel takes its number as an integer.
  static bool passAsIntegers(Function &F) {
    if (F.getCallingConv() != CallingConv::SPIR_KERNEL || F.isDeclaration())
      return false;
    auto IsFnPtr = [](Argument &A) {
      return A.getType()->isPointerTy() && !A.hasByValAttr() &&
             A.getType()->getPointerAddressSpace() == 0;
    };
    if (none_of(F.args(), IsFnPtr))
      return false;
    auto *I64 = Type::getInt64Ty(F.getContext());
    SmallVector<Type *> Tys;
    for (Argument &A : F.args())
      Tys.push_back(IsFnPtr(A) ? I64 : A.getType());
    auto *NF = Function::Create(
        FunctionType::get(F.getReturnType(), Tys, false), F.getLinkage(),
        F.getAddressSpace(), "", F.getParent());
    NF->takeName(&F);
    NF->copyAttributesFrom(&F);
    NF->copyMetadata(&F, 0);
    NF->splice(NF->begin(), &F);
    IRBuilder<> B(&NF->getEntryBlock(), NF->getEntryBlock().begin());
    for (auto [Old, New] : zip(F.args(), NF->args())) {
      New.takeName(&Old);
      Value *V = &New;
      if (IsFnPtr(Old)) {
        NF->setAttributes(NF->getAttributes().removeParamAttributes(
            F.getContext(), New.getArgNo()));
        V = B.CreateIntToPtr(&New, Old.getType());
      }
      Old.replaceAllUsesWith(V);
    }
    F.replaceAllUsesWith(NF);
    F.eraseFromParent();
    return true;
  }
};

// SROA packs a struct of pointers (a zip iterator) into <N x ptr>, which Vulkan
// cannot express: store its elements one by one, through an array.
class HipVulkanSplitPointerVectorsPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitPointerVectorsPass> {
  static FixedVectorType *ptrVector(Type *T) {
    auto *VT = dyn_cast<FixedVectorType>(T);
    return VT && VT->getElementType()->isPointerTy() ? VT : nullptr;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    bool Changed = false;
    // Loads first, so that every extract and store below finds scalars.
    SmallVector<WeakTrackingVH> Uses;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (isa<ExtractElementInst, StoreInst>(I))
        Uses.push_back(&I);
      else if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        if (auto *VT = ptrVector(AI->getAllocatedType())) {
          // The same size: <3 x ptr> is padded to four pointers.
          AI->setAllocatedType(ArrayType::get(
              VT->getElementType(),
              DL.getTypeAllocSize(VT) /
                  DL.getTypeStoreSize(VT->getElementType())));
          Changed = true;
        }
      } else if (auto *LI = dyn_cast<LoadInst>(&I)) {
        auto *VT = ptrVector(LI->getType());
        if (!VT || !LI->isSimple())
          continue;
        IRBuilder<> B(LI);
        uint64_t Size = DL.getTypeStoreSize(VT->getElementType());
        Value *Vec = PoisonValue::get(VT);
        for (unsigned E = 0; E < VT->getNumElements(); ++E)
          Vec = B.CreateInsertElement(
              Vec,
              B.CreateAlignedLoad(
                  VT->getElementType(),
                  B.CreateConstInBoundsGEP1_64(B.getInt8Ty(),
                                               LI->getPointerOperand(),
                                               E * Size),
                  commonAlignment(LI->getAlign(), E * Size)),
              E);
        LI->replaceAllUsesWith(Vec);
        LI->eraseFromParent();
        Changed = true;
      }
    }
    for (WeakTrackingVH &H : Uses) {
      if (auto *EE = dyn_cast_or_null<ExtractElementInst>(H)) {
        auto *VT = ptrVector(EE->getVectorOperandType());
        auto *Idx = dyn_cast<ConstantInt>(EE->getIndexOperand());
        if (!VT || !Idx || !Idx->getValue().ult(VT->getNumElements()))
          continue;
        if (Value *V = findScalarElement(EE->getVectorOperand(),
                                         Idx->getZExtValue())) {
          EE->replaceAllUsesWith(V);
          RecursivelyDeleteTriviallyDeadInstructions(EE);
          Changed = true;
        }
      } else if (auto *SI = dyn_cast_or_null<StoreInst>(H)) {
        auto *VT = ptrVector(SI->getValueOperand()->getType());
        if (!VT || !SI->isSimple())
          continue;
        IRBuilder<> B(SI);
        uint64_t Size = DL.getTypeStoreSize(VT->getElementType());
        for (unsigned E = 0; E < VT->getNumElements(); ++E) {
          Value *V = findScalarElement(SI->getValueOperand(), E);
          if (!V)
            V = B.CreateExtractElement(SI->getValueOperand(), E);
          B.CreateAlignedStore(
              V,
              B.CreateConstInBoundsGEP1_64(B.getInt8Ty(),
                                           SI->getPointerOperand(), E * Size),
              commonAlignment(SI->getAlign(), E * Size));
        }
        Value *Vec = SI->getValueOperand();
        SI->eraseFromParent();
        RecursivelyDeleteTriviallyDeadInstructions(Vec);
        Changed = true;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Vulkan has no inline assembly. An empty one only hides a value from the
// optimiser, which is done with it here.
class HipVulkanDropEmptyAsmPass
    : public HipRequiredPassInfoMixin<HipVulkanDropEmptyAsmPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *C = dyn_cast<CallInst>(&I);
      auto *A = C ? dyn_cast<InlineAsm>(C->getCalledOperand()) : nullptr;
      if (!A || !A->getAsmString().empty())
        continue;
      if (!C->getType()->isVoidTy()) {
        // `"+r"(x)` returns its one input unchanged.
        if (C->arg_size() != 1 || C->getArgOperand(0) == C ||
            C->getArgOperand(0)->getType() != C->getType())
          continue;
        C->replaceAllUsesWith(C->getArgOperand(0));
      }
      C->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// WORKAROUND(CHIP-SPV/chipStar#2877): SPIRVPreLegalizer asserts on a constant
// expression over a vector splat. Remove when llc compiles the canary.
class HipVulkanFoldConstantsPass
    : public HipRequiredPassInfoMixin<HipVulkanFoldConstantsPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    bool Changed = false;
    for (Instruction &I : instructions(F))
      for (Use &U : I.operands())
        if (auto *C = dyn_cast<Constant>(U);
            C && isa<ConstantVector, ConstantExpr>(C) &&
            !C->getType()->isPtrOrPtrVectorTy()) {
          Constant *Folded = ConstantFoldConstant(C, DL);
          Changed |= Folded != C;
          U.set(Folded);
        }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Without maintenance8, OpSRem of a negative operand is poison in Vulkan.
class HipVulkanLowerSRemPass
    : public HipRequiredPassInfoMixin<HipVulkanLowerSRemPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (I.getOpcode() != Instruction::SRem)
        continue;
      IRBuilder<> B(&I);
      SimplifyQuery Q(F.getDataLayout(), &I);
      if (isKnownNonNegative(I.getOperand(0), Q) &&
          isKnownNonNegative(I.getOperand(1), Q)) {
        I.replaceAllUsesWith(B.CreateURem(I.getOperand(0), I.getOperand(1)));
        I.eraseFromParent();
        Changed = true;
        continue;
      }
      // The remainder of the magnitudes, with the sign of the dividend. Not
      // L - (L / R) * R: KosmicKrisp then loses atomic updates (#3047).
      // Each operand is used twice and must read the same both times.
      Value *L = B.CreateFreeze(I.getOperand(0));
      Value *R = B.CreateFreeze(I.getOperand(1));
      Value *Zero = Constant::getNullValue(I.getType());
      Value *Neg = B.CreateICmpSLT(L, Zero);
      Value *AbsL = B.CreateSelect(Neg, B.CreateSub(Zero, L), L);
      Value *AbsR = B.CreateSelect(B.CreateICmpSLT(R, Zero),
                                   B.CreateSub(Zero, R), R);
      Value *Rem = B.CreateURem(AbsL, AbsR);
      I.replaceAllUsesWith(B.CreateSelect(Neg, B.CreateSub(Zero, Rem), Rem));
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// WORKAROUND(CHIP-SPV/chipStar#3049, no upstream report): the SPIR-V structurizer
// emits an invalid OpSwitch for an endless empty loop, as Kokkos::abort ends
// with. Reaching one hangs the GPU, so return instead and let the host see the
// abort. Remove when CanaryVulkanEmptyLoop fires.
class HipVulkanRemoveEmptyLoopsPass
    : public HipRequiredPassInfoMixin<HipVulkanRemoveEmptyLoopsPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (BasicBlock &BB : F) {
      Instruction *Br = BB.getTerminator();
      if (Br->getNumSuccessors() != 1 || Br->getSuccessor(0) != &BB ||
          &*BB.getFirstNonPHIOrDbg() != Br)
        continue;
      Type *Ty = F.getReturnType();
      ReturnInst::Create(F.getContext(),
                         Ty->isVoidTy() ? nullptr : PoisonValue::get(Ty),
                         Br->getIterator());
      BB.removePredecessor(&BB);
      Br->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Replaces calls to chipStar's device library helpers that have no Vulkan
// device library implementation with the IR the SPIR-V backend lowers.
class HipVulkanLowerBuiltinsPass
    : public HipRequiredPassInfoMixin<HipVulkanLowerBuiltinsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    LLVMContext &C = M.getContext();
    bool Changed = false;
    auto Replace = [&](StringRef Name, auto Emit) {
      Function *F = M.getFunction(Name);
      if (!F)
        return;
      // The OpenCL device library body uses builtins Vulkan lacks.
      if (!F->isDeclaration())
        F->deleteBody();
      for (User *U : make_early_inc_range(F->users()))
        if (auto *CI = dyn_cast<CallInst>(U); CI && CI->getCalledFunction() == F) {
          IRBuilder<> B(CI);
          if (Value *V = Emit(B, CI))
            CI->replaceAllUsesWith(V);
          CI->eraseFromParent();
          Changed = true;
        }
    };
    // __syncthreads orders all memory, not just shared memory.
    Replace("__chip_syncthreads", [&](IRBuilder<> &B, CallInst *) -> Value * {
      B.CreateIntrinsic(Intrinsic::spv_all_memory_barrier_with_group_sync, {});
      return nullptr;
    });
    Replace("__chip_threadfence_block", [&](IRBuilder<> &B, CallInst *) -> Value * {
      B.CreateFence(AtomicOrdering::SequentiallyConsistent,
                    C.getOrInsertSyncScopeID("workgroup"));
      return nullptr;
    });
    for (StringRef Name : {"__chip_threadfence", "__chip_threadfence_system"})
      Replace(Name, [&](IRBuilder<> &B, CallInst *) -> Value * {
        B.CreateFence(AtomicOrdering::SequentiallyConsistent,
                      C.getOrInsertSyncScopeID("device"));
        return nullptr;
      });
    // Warp shuffles, __shfl[_up|_down|_xor](var, x, width), for every type.
    for (Function &F : make_early_inc_range(M.functions())) {
      StringRef N = F.getName();
      int Kind = N.starts_with("_Z6__shfl")       ? 0
                 : N.starts_with("_Z9__shfl_up")   ? 1
                 : N.starts_with("_Z11__shfl_down") ? 2
                 : N.starts_with("_Z10__shfl_xor") ? 3
                                                    : -1;
      if (Kind < 0 || F.arg_size() != 3)
        continue;
      Replace(N, [&, Kind](IRBuilder<> &B, CallInst *CI) -> Value * {
        Type *I32 = B.getInt32Ty();
        Value *Var = CI->getArgOperand(0);
        Value *X = B.CreateZExtOrTrunc(CI->getArgOperand(1), I32);
        Value *W = B.CreateZExtOrTrunc(CI->getArgOperand(2), I32);
        Value *Lane = B.CreateIntrinsic(
            I32, Intrinsic::spv_subgroup_local_invocation_id, {});
        Value *Mask = B.CreateSub(W, B.getInt32(1));
        Value *Seg = B.CreateAnd(Lane, B.CreateNot(Mask));
        Value *Src;
        if (Kind == 0) {
          Src = B.CreateAdd(Seg, B.CreateAnd(X, Mask));
        } else if (Kind == 1) {
          Value *Up = B.CreateSub(Lane, X);
          Src = B.CreateSelect(B.CreateICmpSLT(Up, Seg), Lane, Up);
        } else if (Kind == 2) {
          Value *Down = B.CreateAdd(Lane, X);
          Src = B.CreateSelect(
              B.CreateICmpUGE(B.CreateAdd(B.CreateAnd(Lane, Mask), X), W), Lane,
              Down);
        } else {
          Value *Xor = B.CreateXor(Lane, X);
          Src = B.CreateSelect(B.CreateICmpUGE(Xor, B.CreateAdd(Seg, W)), Lane,
                               Xor);
        }
        return B.CreateIntrinsic(Var->getType(), Intrinsic::spv_wave_readlane,
                                 {Var, Src});
      });
    }
    // OpenCL builtins clspv provides natively, and chipStar's helpers for them.
    auto Unary = [&](StringRef Name, Intrinsic::ID ID) {
      Replace(Name, [&, ID](IRBuilder<> &B, CallInst *CI) -> Value * {
        return B.CreateUnaryIntrinsic(ID, CI->getArgOperand(0));
      });
    };
    for (StringRef N : {"_Z4sqrtf", "_Z4sqrtd"})
      Unary(N, Intrinsic::sqrt);
    for (StringRef N : {"_Z4fabsf", "_Z4fabsd"})
      Unary(N, Intrinsic::fabs);
    for (StringRef N : {"_Z5rsqrtf", "_Z5rsqrtd"})
      Unary(N, Intrinsic::spv_rsqrt);
    for (StringRef N : {"_Z8copysignff", "_Z8copysigndd"})
      Replace(N, [&](IRBuilder<> &B, CallInst *CI) -> Value * {
        return B.CreateBinaryIntrinsic(Intrinsic::copysign, CI->getArgOperand(0),
                                       CI->getArgOperand(1));
      });
    for (StringRef N : {"_Z3absi", "_Z3absl"})
      Replace(N, [&](IRBuilder<> &B, CallInst *CI) -> Value * {
        return B.CreateBinaryIntrinsic(Intrinsic::abs, CI->getArgOperand(0),
                                       B.getFalse());
      });
    for (StringRef N : {"__chip_lrint_f32", "__chip_lrint_f64"})
      Replace(N, [&](IRBuilder<> &B, CallInst *CI) -> Value * {
        return B.CreateFPToSI(
            B.CreateUnaryIntrinsic(Intrinsic::rint, CI->getArgOperand(0)),
            CI->getType());
      });
    // chipStar's atomic helpers: __chip_atomic_<op>[_system]_<type>. Vulkan
    // has no system scope; device scope is the widest.
    for (Function &F : make_early_inc_range(M.functions())) {
      StringRef N = F.getName();
      if (!N.consume_front("__chip_atomic_"))
        continue;
      StringRef Op = N.take_until([](char Ch) { return Ch == '_'; });
      StringRef Ty = N.substr(N.rfind('_') + 1);
      bool Float = Ty.starts_with("f"), Signed = Ty == "i";
      std::optional<AtomicRMWInst::BinOp> RMW;
      if (Op == "add")
        RMW = Float ? AtomicRMWInst::FAdd : AtomicRMWInst::Add;
      else if (Op == "sub")
        RMW = AtomicRMWInst::Sub;
      else if (Op == "and")
        RMW = AtomicRMWInst::And;
      else if (Op == "or")
        RMW = AtomicRMWInst::Or;
      else if (Op == "xor")
        RMW = AtomicRMWInst::Xor;
      else if (Op == "exch")
        RMW = AtomicRMWInst::Xchg;
      else if (Op == "min")
        RMW = Float ? AtomicRMWInst::FMin
                    : Signed ? AtomicRMWInst::Min : AtomicRMWInst::UMin;
      else if (Op == "max")
        RMW = Float ? AtomicRMWInst::FMax
                    : Signed ? AtomicRMWInst::Max : AtomicRMWInst::UMax;
      else if (Op == "inc2")
        RMW = AtomicRMWInst::UIncWrap;
      else if (Op == "dec2")
        RMW = AtomicRMWInst::UDecWrap;
      else if (Op != "cmpxchg")
        continue;
      SyncScope::ID Device = C.getOrInsertSyncScopeID("device");
      Replace(F.getName(), [&, RMW, Device](IRBuilder<> &B, CallInst *CI) -> Value * {
        Value *Addr = CI->getArgOperand(0);
        if (auto *PTI = dyn_cast<PtrToIntOperator>(Addr))
          Addr = PTI->getPointerOperand();
        else if (!Addr->getType()->isPointerTy())
          Addr = B.CreateIntToPtr(Addr, B.getPtrTy(4));
        if (RMW)
          return B.CreateAtomicRMW(*RMW, Addr, CI->getArgOperand(1), MaybeAlign(),
                                   AtomicOrdering::Monotonic, Device);
        Value *Pair = B.CreateAtomicCmpXchg(
            Addr, CI->getArgOperand(1), CI->getArgOperand(2), MaybeAlign(),
            AtomicOrdering::Monotonic, AtomicOrdering::Monotonic, Device);
        return B.CreateExtractValue(Pair, 0);
      });
    }
    // libclc leaves the builtins clspv provides natively undefined.
    Replace("_Z12__clc_mul_hijj", [&](IRBuilder<> &B, CallInst *CI) -> Value * {
      Value *P = B.CreateMul(B.CreateZExt(CI->getArgOperand(0), B.getInt64Ty()),
                             B.CreateZExt(CI->getArgOperand(1), B.getInt64Ty()));
      return B.CreateTrunc(B.CreateLShr(P, 32), B.getInt32Ty());
    });
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Lowers printf with a constant format to a record appended to
// __hipspv_printf_buf, which the runtime prints when it synchronizes. The
// buffer holds the words used, an unused word, the records and a last word that
// absorbs overflowing writes. A record is [words, format bytes, format words,
// per argument: tag, low word, high word], tags being 1 int, 5 64-bit int,
// 2 double, 3 pointer and 4 constant string, whose words follow.
class HipVulkanLowerPrintfPass
    : public HipRequiredPassInfoMixin<HipVulkanLowerPrintfPass> {
  static std::optional<StringRef> constString(Value *V) {
    auto *GV = dyn_cast<GlobalVariable>(V->stripPointerCasts());
    if (!GV || !GV->isConstant() || !GV->hasDefinitiveInitializer())
      return std::nullopt;
    if (GV->getInitializer()->isNullValue() &&
        GV->getValueType()->isArrayTy() &&
        GV->getValueType()->getArrayElementType()->isIntegerTy(8))
      return StringRef("");
    auto *CDA = dyn_cast<ConstantDataArray>(GV->getInitializer());
    if (!CDA || !CDA->isCString())
      return std::nullopt;
    return CDA->getAsCString();
  }

  // For a pointer that picks one of several string literals at run time (a
  // select, a phi, or a local array of them), an i32 saying which, mirroring
  // the pointer's data flow; Cands collects the strings.
  static Value *stringChoice(Value *V, SmallVectorImpl<StringRef> &Cands,
                             DenseMap<Value *, Value *> &Memo, int Depth = 0) {
    if (Depth > 8)
      return nullptr;
    if (auto It = Memo.find(V); It != Memo.end())
      return It->second;
    Type *I32 = Type::getInt32Ty(V->getContext());
    if (std::optional<StringRef> S = constString(V)) {
      Cands.push_back(*S);
      return Memo[V] = ConstantInt::get(I32, Cands.size() - 1);
    }
    if (auto *Sel = dyn_cast<SelectInst>(V)) {
      Value *T = stringChoice(Sel->getTrueValue(), Cands, Memo, Depth + 1);
      Value *F = stringChoice(Sel->getFalseValue(), Cands, Memo, Depth + 1);
      return T && F ? Memo[V] = SelectInst::Create(Sel->getCondition(), T, F,
                                                   "", Sel->getIterator())
                    : nullptr;
    }
    if (auto *Phi = dyn_cast<PHINode>(V)) {
      auto *NP = PHINode::Create(I32, Phi->getNumIncomingValues(), "",
                                 Phi->getIterator());
      Memo[V] = NP;
      for (auto [In, BB] : zip(Phi->incoming_values(), Phi->blocks())) {
        Value *C = stringChoice(In, Cands, Memo, Depth + 1);
        if (!C) {
          Memo.erase(V);
          NP->replaceAllUsesWith(PoisonValue::get(I32));
          NP->eraseFromParent();
          return nullptr;
        }
        NP->addIncoming(C, BB);
      }
      return NP;
    }
    // A load from a local array of string pointers: an i32 array mirrors it.
    auto *LI = dyn_cast<LoadInst>(V);
    auto *Slot = LI ? dyn_cast<AllocaInst>(getUnderlyingObject(
                          LI->getPointerOperand()))
                    : nullptr;
    if (!Slot)
      return nullptr;
    const DataLayout &DL = LI->getDataLayout();
    uint64_t N = DL.getTypeAllocSize(Slot->getAllocatedType()) / 8;
    if (N == 0 || N > 64)
      return nullptr;
    // Element index of a pointer into the slot.
    auto ElemIdx = [&](Value *P, Instruction *At) -> Value * {
      IRBuilder<> B(At);
      Value *Idx = B.getInt32(0);
      while (P != Slot) {
        if (auto *ASC = dyn_cast<AddrSpaceCastOperator>(P)) {
          P = ASC->getPointerOperand();
          continue;
        }
        auto *G = dyn_cast<GEPOperator>(P);
        if (!G)
          return nullptr;
        Idx = B.CreateAdd(
            Idx, B.CreateTrunc(B.CreateLShr(emitGEPOffset(&B, DL, cast<User>(G)),
                                            3),
                               I32));
        P = G->getPointerOperand();
      }
      return Idx;
    };
    SmallVector<StoreInst *, 4> Stores;
    for (User *U : Slot->users()) {
      SmallVector<User *, 4> Work{U};
      while (!Work.empty()) {
        User *W = Work.pop_back_val();
        if (auto *SI = dyn_cast<StoreInst>(W))
          Stores.push_back(SI);
        else if (isa<GEPOperator, AddrSpaceCastOperator>(W))
          append_range(Work, W->users());
        else if (!isa<LoadInst>(W) &&
                 !(isa<IntrinsicInst>(W) &&
                   cast<IntrinsicInst>(W)->isLifetimeStartOrEnd()))
          return nullptr;
      }
    }
    auto *IdTy = ArrayType::get(I32, N);
    auto *IdSlot =
        new AllocaInst(IdTy, Slot->getAddressSpace(), "", Slot->getIterator());
    for (StoreInst *SI : Stores) {
      Value *Id = stringChoice(SI->getValueOperand(), Cands, Memo, Depth + 1);
      Value *EI = ElemIdx(SI->getPointerOperand(), SI);
      if (!Id || !EI)
        return nullptr;
      IRBuilder<> B(SI);
      B.CreateStore(Id, B.CreateInBoundsGEP(IdTy, IdSlot, {B.getInt32(0), EI}));
    }
    Value *EI = ElemIdx(LI->getPointerOperand(), LI);
    if (!EI)
      return nullptr;
    IRBuilder<> B(LI);
    return Memo[V] = B.CreateLoad(
               I32, B.CreateInBoundsGEP(IdTy, IdSlot, {B.getInt32(0), EI}));
  }

  static bool eraseIfWriteOnly(AllocaInst *AI) {
    if (!AI->getAllocatedType()->isArrayTy() ||
        !AI->getAllocatedType()->getArrayElementType()->isPointerTy())
      return false;
    SmallVector<Instruction *, 8> Users;
    SmallVector<Value *, 8> Work{AI};
    while (!Work.empty()) {
      Value *V = Work.pop_back_val();
      for (User *U : V->users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI)
          return false;
        if (isa<GetElementPtrInst, AddrSpaceCastInst>(UI))
          Work.push_back(UI);
        else if (!(isa<StoreInst>(UI) &&
                   cast<StoreInst>(UI)->getPointerOperand() == V) &&
                 !(isa<LoadInst>(UI) && UI->use_empty()) &&
                 !(isa<IntrinsicInst>(UI) &&
                   cast<IntrinsicInst>(UI)->isLifetimeStartOrEnd()) &&
                 !isa<DbgInfoIntrinsic>(UI))
          return false;
        Users.push_back(UI);
      }
    }
    SmallPtrSet<Instruction *, 8> Dead;
    for (bool Progress = true; Progress;) {
      Progress = false;
      for (Instruction *U : Users)
        if (!Dead.contains(U) && U->use_empty()) {
          U->eraseFromParent();
          Dead.insert(U);
          Progress = true;
        }
    }
    if (AI->use_empty())
      AI->eraseFromParent();
    return true;
  }

  // Which arguments the format consumes with %s ('*' widths take one too).
  static SmallVector<bool, 8> stringArgs(StringRef Fmt) {
    SmallVector<bool, 8> Str;
    for (size_t P = 0; P < Fmt.size(); ++P) {
      if (Fmt[P] != '%')
        continue;
      if (++P < Fmt.size() && Fmt[P] == '%')
        continue;
      for (; P < Fmt.size() && !isAlpha(Fmt[P]); ++P)
        if (Fmt[P] == '*')
          Str.push_back(false);
      while (P < Fmt.size() && StringRef("hljztL").contains(Fmt[P]))
        ++P;
      if (P < Fmt.size())
        Str.push_back(Fmt[P] == 's');
    }
    return Str;
  }
  static void appendWords(IRBuilder<> &B, StringRef S,
                          SmallVectorImpl<Value *> &W) {
    for (size_t I = 0; I < S.size(); I += 4) {
      uint32_t Word = 0;
      for (size_t J = 0; J < 4 && I + J < S.size(); ++J)
        Word |= uint32_t(uint8_t(S[I + J])) << (8 * J);
      W.push_back(B.getInt32(Word));
    }
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    GlobalVariable *Buf = M.getNamedGlobal("__hipspv_printf_buf");
    if (!Buf)
      return PreservedAnalyses::all();
    // Unused when compiled, it may be unnamed_addr, which device variables
    // the runtime reads are not.
    Buf->setUnnamedAddr(GlobalValue::UnnamedAddr::None);
    Type *BufTy = Buf->getValueType();
    uint64_t Last = BufTy->getArrayNumElements() - 1;
    bool Changed = false;
    // __chip_vk_eprintf prints to stderr.
    SmallVector<CallInst *, 16> Calls;
    for (StringRef Name : {"printf", "__chip_vk_eprintf"})
      if (Function *F = M.getFunction(Name))
        for (User *U : F->users())
          if (auto *CI = dyn_cast<CallInst>(U); CI && CI->getCalledFunction() == F)
            Calls.push_back(CI);
    for (CallInst *CI : Calls) {
      StringRef Name = CI->getCalledFunction()->getName();
      std::optional<StringRef> Fmt = constString(CI->getArgOperand(0));
      if (!Fmt)
        continue;
      IRBuilder<> B(CI);
      SmallVector<Value *, 32> W{
          nullptr, B.getInt32(Fmt->size() | (Name == "printf" ? 0 : 1u << 31))};
      appendWords(B, *Fmt, W);
      SmallVector<bool, 8> StrArgs = stringArgs(*Fmt);
      for (auto [ArgNo, Arg] : enumerate(drop_begin(CI->args()))) {
        Value *A = Arg;
        Type *T = A->getType();
        std::optional<StringRef> S = constString(A);
        // A null string prints as CUDA prints it.
        if (isa<ConstantPointerNull>(A) && ArgNo < StrArgs.size() &&
            StrArgs[ArgNo])
          S = "(null)";
        if (S) {
          W.append({B.getInt32(4), B.getInt32(S->size()), B.getInt32(0)});
          appendWords(B, *S, W);
          continue;
        }
        SmallVector<StringRef, 4> Cands;
        DenseMap<Value *, Value *> Memo;
        if (T->isPointerTy())
          if (Value *Id = stringChoice(A, Cands, Memo)) {
            // Every candidate padded to the longest; the length picks one.
            SmallVector<SmallVector<Value *, 8>, 4> CW(Cands.size());
            size_t Words = 1;
            for (auto [K, Str] : enumerate(Cands)) {
              appendWords(B, Str, CW[K]);
              Words = std::max(Words, CW[K].size());
            }
            auto Pick = [&](function_ref<Value *(size_t)> Of) {
              Value *R = Of(0);
              for (size_t K = 1; K < Cands.size(); ++K)
                R = B.CreateSelect(B.CreateICmpEQ(Id, B.getInt32(K)), Of(K), R);
              return R;
            };
            W.append({B.getInt32(4),
                      Pick([&](size_t K) { return B.getInt32(Cands[K].size()); }),
                      B.getInt32(Words)});
            for (size_t I = 0; I < Words; ++I)
              W.push_back(Pick([&](size_t K) {
                return I < CW[K].size() ? CW[K][I] : B.getInt32(0);
              }));
            continue;
          }
        if (T->isPointerTy() && ArgNo < StrArgs.size() && StrArgs[ArgNo]) {
          // A string in device memory: up to 256 bytes, to its NUL.
          constexpr unsigned StrMax = 256, StrWords = StrMax / 4;
          Function *F = CI->getFunction();
          IRBuilder<> EB(&*F->getEntryBlock().getFirstInsertionPt());
          auto *WTy = ArrayType::get(B.getInt32Ty(), StrWords);
          AllocaInst *Words = EB.CreateAlloca(WTy);
          BasicBlock *Pre = CI->getParent();
          BasicBlock *After = Pre->splitBasicBlock(B.GetInsertPoint(), "str.copied");
          BasicBlock *Loop = BasicBlock::Create(M.getContext(), "str.copy", F, After);
          BasicBlock *Body = BasicBlock::Create(M.getContext(), "str.byte", F, After);
          Pre->getTerminator()->eraseFromParent();
          IRBuilder<> PB(Pre);
          PB.CreateStore(ConstantAggregateZero::get(WTy), Words);
          PB.CreateBr(Loop);
          IRBuilder<> LB(Loop);
          PHINode *I = LB.CreatePHI(LB.getInt32Ty(), 2);
          I->addIncoming(LB.getInt32(0), Pre);
          // At the cap, reload the last byte instead of reading past it.
          Value *Full = LB.CreateICmpEQ(I, LB.getInt32(StrMax));
          Value *Idx = LB.CreateSelect(Full, LB.getInt32(StrMax - 1), I);
          Value *Ch = LB.CreateLoad(LB.getInt8Ty(),
                                    LB.CreateInBoundsGEP(LB.getInt8Ty(), A, Idx));
          LB.CreateCondBr(LB.CreateOr(LB.CreateICmpEQ(Ch, LB.getInt8(0)), Full),
                          After, Body);
          IRBuilder<> BB(Body);
          Value *WP = BB.CreateInBoundsGEP(WTy, Words,
                                           {BB.getInt32(0), BB.CreateLShr(I, 2)});
          Value *Sh = BB.CreateShl(BB.CreateAnd(I, 3), 3);
          BB.CreateStore(BB.CreateOr(BB.CreateLoad(BB.getInt32Ty(), WP),
                                     BB.CreateShl(BB.CreateZExt(Ch, BB.getInt32Ty()),
                                                  Sh)),
                         WP);
          I->addIncoming(BB.CreateAdd(I, BB.getInt32(1)), Body);
          BB.CreateBr(Loop);
          B.SetInsertPoint(CI);
          W.append({B.getInt32(4), I, B.getInt32(StrWords)});
          for (unsigned K = 0; K < StrWords; ++K)
            W.push_back(B.CreateLoad(
                B.getInt32Ty(),
                B.CreateInBoundsGEP(WTy, Words, {B.getInt32(0), B.getInt32(K)})));
          continue;
        }
        unsigned Tag = 3;
        if (T->isFloatingPointTy()) {
          Tag = 2;
          A = B.CreateBitCast(B.CreateFPExt(A, B.getDoubleTy()), B.getInt64Ty());
        } else if (T->isIntegerTy()) {
          Tag = T->getIntegerBitWidth() > 32 ? 5 : 1;
          A = B.CreateSExtOrTrunc(A, B.getInt64Ty());
        } else {
          // Pointers into buffers have no address the host could print.
          A = B.getInt64(0);
        }
        W.append({B.getInt32(Tag), B.CreateTrunc(A, B.getInt32Ty()),
                  B.CreateTrunc(B.CreateLShr(A, 32), B.getInt32Ty())});
      }
      W[0] = B.getInt32(W.size());
      Value *Base = B.CreateAtomicRMW(
          AtomicRMWInst::Add, Buf, B.getInt32(W.size()), Align(4),
          AtomicOrdering::Monotonic, M.getContext().getOrInsertSyncScopeID("device"));
      for (unsigned K = 0; K < W.size(); ++K) {
        Value *Idx = B.CreateZExt(B.CreateAdd(Base, B.getInt32(2 + K)),
                                  B.getInt64Ty());
        Idx = B.CreateBinaryIntrinsic(Intrinsic::umin, Idx, B.getInt64(Last));
        B.CreateStore(W[K], B.CreateInBoundsGEP(BufTy, Buf, {B.getInt64(0), Idx}));
      }
      // chipStar's printf returns the number of arguments after the format.
      CI->replaceAllUsesWith(
          ConstantInt::get(CI->getType(), CI->arg_size() - 1));
      CI->eraseFromParent();
      Changed = true;
    }
    // Local arrays of string pointers left only written: Vulkan has no
    // pointers to keep in them.
    SmallVector<AllocaInst *> Allocas;
    for (Function &F : M)
      for (Instruction &I : instructions(F))
        if (auto *AI = dyn_cast<AllocaInst>(&I))
          Allocas.push_back(AI);
    for (AllocaInst *AI : Allocas)
      Changed |= eraseIfWriteOnly(AI);
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Defines each extern __shared__ array as one ChipVulkanDynSharedName array,
// which the runtime sizes per launch.
class HipVulkanDefineDynamicSharedPass
    : public HipRequiredPassInfoMixin<HipVulkanDefineDynamicSharedPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    GlobalVariable *NewGV = nullptr;
    for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
      auto *Ty = dyn_cast<ArrayType>(GV.getValueType());
      if (!GV.isDeclaration() || !Ty ||
          GV.getAddressSpace() != SPIRV_WORKGROUP_AS)
        continue;
      // All extern __shared__ arrays start at the same address.
      if (!NewGV) {
        auto *ArrTy = ArrayType::get(Type::getInt8Ty(M.getContext()),
                                     ChipVulkanDynSharedBytes);
        NewGV = new GlobalVariable(
            M, ArrTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
            PoisonValue::get(ArrTy), ChipVulkanDynSharedName, &GV,
            GlobalValue::NotThreadLocal, SPIRV_WORKGROUP_AS);
      }
      NewGV->setAlignment(std::max(NewGV->getAlign().valueOrOne(),
                                   GV.getAlign().valueOrOne()));
      std::string Name = GV.getName().str();
      GV.replaceAllUsesWith(NewGV);
      GV.eraseFromParent();
      // As HipDynMem reports for OpenCL: the address has no constant form.
      for (GlobalVariable &Other : M.globals())
        if (Other.hasInitializer() &&
            refersTo(Other.getInitializer(), NewGV))
          report_fatal_error(
              "HipDynMem: a static or global variable is initialized with the "
              "address of dynamic shared memory '" +
                  Twine(Name) + "', which is unsupported",
              /*GenCrashDiag=*/false);
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }

private:
  static bool refersTo(const Constant *C, const GlobalValue *GV) {
    return C == GV || any_of(C->operands(), [&](const Use &Op) {
             return isa<Constant>(Op) && refersTo(cast<Constant>(Op), GV);
           });
  }
};

// Moves read-only global and constant tables (math library coefficients,
// local array initializers) to addrspace(0), where the SPIR-V backend gives
// each function its own constant copy; Vulkan has no address space for them.
class HipVulkanPrivatizeConstantsPass
    : public HipRequiredPassInfoMixin<HipVulkanPrivatizeConstantsPass> {
  // Points Use at New, the addrspace(0) version of what it now points at.
  static bool rewrite(Use &U, Value *NewV) {
    User *Usr = U.getUser();
    if (auto *CE = dyn_cast<ConstantExpr>(Usr)) {
      auto *New = cast<Constant>(NewV);
      Constant *Repl = nullptr;
      if (CE->getOpcode() == Instruction::AddrSpaceCast)
        Repl = ConstantExpr::getAddrSpaceCast(New, CE->getType());
      else if (auto *GEP = dyn_cast<GEPOperator>(CE)) {
        SmallVector<Constant *, 4> Idx;
        for (Use &I : GEP->indices())
          Idx.push_back(cast<Constant>(I));
        Repl = ConstantExpr::getGetElementPtr(GEP->getSourceElementType(), New,
                                              Idx, GEP->getNoWrapFlags());
        // Rewrite the GEP's own users against the new GEP.
        for (Use &UU : make_early_inc_range(CE->uses()))
          if (!rewrite(UU, Repl))
            return false;
        return true;
      }
      if (!Repl)
        return false;
      CE->replaceAllUsesWith(Repl);
      return true;
    }
    if (auto *LI = dyn_cast<LoadInst>(Usr)) {
      LI->setOperand(0, NewV);
      return true;
    }
    if (auto *GEP = dyn_cast<GetElementPtrInst>(Usr)) {
      IRBuilder<> B(GEP);
      SmallVector<Value *, 4> Idx(GEP->indices());
      auto *NewGEP = cast<GetElementPtrInst>(B.Insert(GetElementPtrInst::Create(
          GEP->getSourceElementType(), NewV, Idx)));
      NewGEP->setNoWrapFlags(GEP->getNoWrapFlags());
      for (Use &UU : make_early_inc_range(GEP->uses()))
        if (!rewrite(UU, NewGEP))
          return false;
      GEP->eraseFromParent();
      return true;
    }
    if (auto *ASC = dyn_cast<AddrSpaceCastInst>(Usr)) {
      ASC->replaceAllUsesWith(
          IRBuilder<>(ASC).CreateAddrSpaceCast(NewV, ASC->getType()));
      ASC->eraseFromParent();
      return true;
    }
    return false;
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
      unsigned AS = GV.getAddressSpace();
      if ((AS != 1 && AS != 2) || !GV.isConstant() || !GV.hasInitializer())
        continue;
      auto *New = new GlobalVariable(
          M, GV.getValueType(), /*isConstant=*/true,
          GlobalValue::PrivateLinkage, GV.getInitializer(), GV.getName(),
          &GV, GlobalValue::NotThreadLocal, /*AddressSpace=*/0);
      New->setAlignment(GV.getAlign());
      bool Ok = true;
      for (Use &U : make_early_inc_range(GV.uses()))
        Ok &= rewrite(U, New);
      GV.removeDeadConstantUsers();
      if (Ok && GV.use_empty())
        GV.eraseFromParent();
      if (New->use_empty())
        New->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Vulkan has no sized memory copies, so memcpy and memmove become loops;
// prefetches, mere hints, are dropped.
class HipVulkanExpandMemTransfersPass
    : public HipRequiredPassInfoMixin<HipVulkanExpandMemTransfersPass> {
  // Whether V is read at a byte offset known only at run time.
  static bool isByteIndexed(Value *V) {
    return any_of(V->users(), [&](User *U) {
      auto *G = dyn_cast<GEPOperator>(U);
      if (G && G->getSourceElementType()->isIntegerTy(8) &&
          !G->hasAllConstantIndices())
        return true;
      return (G || isa<AddrSpaceCastOperator>(U)) && isByteIndexed(U);
    });
  }

  // Copies a T field by field: the backend's own copy of a large argument
  // cannot be read as integers where it holds floats.
  static void copyFields(IRBuilder<> &B, Type *T, Value *From, Value *To,
                         Align Alignment) {
    const DataLayout &DL = B.GetInsertBlock()->getDataLayout();
    auto *ST = dyn_cast<StructType>(T);
    auto *AT = dyn_cast<ArrayType>(T);
    if (!ST && !AT) {
      B.CreateAlignedStore(B.CreateAlignedLoad(T, From, Alignment), To,
                           Alignment);
      return;
    }
    uint64_t N = ST ? ST->getNumElements() : AT->getNumElements();
    for (uint64_t I = 0; I < N; ++I) {
      Type *E = ST ? ST->getElementType(I) : AT->getElementType();
      uint64_t Off = ST ? DL.getStructLayout(ST)->getElementOffset(I)
                        : I * DL.getTypeAllocSize(E);
      auto Member = [&](Value *P) {
        return ST ? B.CreateStructGEP(T, P, I)
                  : B.CreateConstInBoundsGEP2_64(T, P, 0, I);
      };
      copyFields(B, E, Member(From), Member(To),
                 commonAlignment(Alignment, Off));
    }
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    // The backend cannot read a by-value argument that way (#2890): copy it
    // into a local, which HipVulkanRetypeArraysPass retypes.
    bool Copied = false;
    for (Argument &A : F.args()) {
      if (!A.hasByValAttr() || !isByteIndexed(&A))
        continue;
      const DataLayout &DL = F.getDataLayout();
      Type *T = A.getParamByValType();
      IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
      AllocaInst *Copy = B.CreateAlloca(T, DL.getAllocaAddrSpace());
      Align Alignment =
          std::max(A.getParamAlign().valueOrOne(), DL.getABITypeAlign(T));
      Copy->setAlignment(Alignment);
      A.replaceAllUsesWith(Copy);
      copyFields(B, T, &A, Copy, Alignment);
      Copied = true;
    }
    SmallVector<IntrinsicInst *, 8> Work;
    for (Instruction &I : instructions(F))
      if (auto *II = dyn_cast<IntrinsicInst>(&I);
          II && (isa<MemTransferInst>(II) ||
                 II->getIntrinsicID() == Intrinsic::prefetch))
        Work.push_back(II);
    if (Work.empty())
      return Copied ? PreservedAnalyses::none() : PreservedAnalyses::all();
    auto &TTI = AM.getResult<TargetIRAnalysis>(F);
    for (IntrinsicInst *II : Work) {
      auto *Len = dyn_cast<ConstantInt>(II->getArgOperand(2));
      // A copy out of a constant table folds to constant stores whatever its
      // size (spm-hip's 388 byte ran[] initializer).
      auto *Table = dyn_cast<GlobalVariable>(
          getUnderlyingObject(II->getArgOperand(1)));
      bool Folds = Table && Table->isConstant() &&
                   Table->hasDefinitiveInitializer();
      if (auto *Cpy = dyn_cast<MemTransferInst>(II);
          Cpy && Len && Len->getZExtValue() <= (Folds ? 4096 : 256)) {
        // Constant offsets, which a loop's byte index into a local struct is
        // not: SROA then resolves the copy. Loads come first, for memmove.
        uint64_t N = Len->getZExtValue();
        uint64_t Chunk = std::min<uint64_t>(
            {8, Cpy->getSourceAlign().valueOrOne().value(),
             Cpy->getDestAlign().valueOrOne().value()});
        while (N % Chunk)
          Chunk /= 2;
        IRBuilder<> B(Cpy);
        Type *T = B.getIntNTy(Chunk * 8);
        SmallVector<Value *, 32> Vals;
        for (uint64_t Off = 0; Off < N; Off += Chunk) {
          Value *Src =
              B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Cpy->getSource(), Off);
          // Bytes of a constant global are constants: Vulkan cannot read it.
          Constant *Folded =
              isa<Constant>(Src) && !Cpy->isVolatile()
                  ? ConstantFoldLoadFromConstPtr(cast<Constant>(Src), T,
                                                 F.getDataLayout())
                  : nullptr;
          Value *V = Folded;
          if (!V)
            V = B.CreateAlignedLoad(T, Src, Align(Chunk), Cpy->isVolatile());
          Vals.push_back(V);
        }
        for (uint64_t Off = 0; Off < N; Off += Chunk)
          B.CreateAlignedStore(
              Vals[Off / Chunk],
              B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Cpy->getDest(), Off),
              Align(Chunk), Cpy->isVolatile());
      } else if (auto *Cpy = dyn_cast<MemCpyInst>(II))
        expandMemCpyAsLoop(Cpy, TTI);
      else if (auto *Mov = dyn_cast<MemMoveInst>(II);
               Mov && !expandMemMoveAsLoop(Mov, TTI))
        continue;
      II->eraseFromParent();
    }
    return PreservedAnalyses::none();
  }
};

// Coerced pointer arguments arrive as inttoptr(ptrtoint p), possibly with
// offsets added in between, which hides p's address space from
// InferAddressSpaces; a cast of a byte GEP says the same.
class HipVulkanFoldPtrIntPairsPass
    : public HipRequiredPassInfoMixin<HipVulkanFoldPtrIntPairsPass> {
  // The one ptrtoint leaf of the add tree X, with the other leaves in Rest.
  static PtrToIntInst *splitBase(Value *X, SmallVectorImpl<Value *> &Rest) {
    if (auto *PTI = dyn_cast<PtrToIntInst>(X))
      return PTI;
    auto *BO = dyn_cast<BinaryOperator>(X);
    SmallVector<Value *, 4> R0, R1;
    PtrToIntInst *A = nullptr, *B = nullptr;
    if (BO && BO->getOpcode() == Instruction::Add) {
      A = splitBase(BO->getOperand(0), R0);
      B = splitBase(BO->getOperand(1), R1);
    }
    if (!A == !B) {
      Rest.push_back(X);
      return nullptr;
    }
    Rest.append(R0);
    Rest.append(R1);
    return A ? A : B;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *ITP = dyn_cast<IntToPtrInst>(&I);
      SmallVector<Value *, 4> Rest;
      auto *PTI = ITP ? splitBase(ITP->getOperand(0), Rest) : nullptr;
      if (!PTI ||
          DL.getPointerTypeSizeInBits(PTI->getPointerOperand()->getType()) !=
              PTI->getType()->getIntegerBitWidth() ||
          DL.getPointerTypeSizeInBits(ITP->getType()) !=
              PTI->getType()->getIntegerBitWidth())
        continue;
      IRBuilder<> B(ITP);
      Value *P = PTI->getPointerOperand();
      if (!Rest.empty()) {
        Value *Off = Rest[0];
        for (Value *R : drop_begin(Rest))
          Off = B.CreateAdd(Off, R);
        P = B.CreateGEP(B.getInt8Ty(), P, Off);
      }
      ITP->replaceAllUsesWith(
          B.CreatePointerBitCastOrAddrSpaceCast(P, ITP->getType()));
      ITP->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Volatile on a private variable that is only loaded and stored has no observer
// on a device. It keeps a `T *volatile` parameter in memory, where the buffer
// argument lowering cannot follow the pointer, and a shared memory address kept
// as an integer, which comes back as a device address.
class HipVulkanDropPrivateVolatilePass
    : public HipRequiredPassInfoMixin<HipVulkanDropPrivateVolatilePass> {
  // Whether V is computed from the address of shared memory.
  static bool isFromSharedAddress(Value *V) {
    if (auto *P = dyn_cast<PtrToIntOperator>(V))
      return getUnderlyingObject(P->getPointerOperand())
                 ->getType()
                 ->getPointerAddressSpace() == SPIRV_WORKGROUP_AS;
    auto *O = dyn_cast<Operator>(V);
    return O && (Instruction::isBinaryOp(O->getOpcode()) ||
                 Instruction::isCast(O->getOpcode())) &&
           any_of(O->operands(), [](Value *Op) {
             return isFromSharedAddress(Op);
           });
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : instructions(F)) {
      auto *AI = dyn_cast<AllocaInst>(&I);
      if (!AI)
        continue;
      // The accesses, directly or through casts of the address.
      SmallVector<Instruction *, 8> Accesses;
      SmallVector<Value *, 4> Addrs{AI};
      bool Escapes = false;
      for (size_t N = 0; N < Addrs.size() && !Escapes; ++N)
        for (User *U : Addrs[N]->users()) {
          auto *SI = dyn_cast<StoreInst>(U);
          auto *II = dyn_cast<IntrinsicInst>(U);
          if (isa<LoadInst>(U) || (SI && SI->getPointerOperand() == Addrs[N]))
            Accesses.push_back(cast<Instruction>(U));
          else if (isa<AddrSpaceCastInst>(U) || isa<BitCastInst>(U))
            Addrs.push_back(U);
          else if (!II || !II->isLifetimeStartOrEnd())
            Escapes = true;
        }
      // Other volatile locals, such as the counter of a delay loop, compile as
      // they are.
      if (Escapes || (!AI->getAllocatedType()->isPointerTy() &&
                      none_of(Accesses, [](Instruction *A) {
                        auto *SI = dyn_cast<StoreInst>(A);
                        return SI && isFromSharedAddress(SI->getValueOperand());
                      })))
        continue;
      for (Instruction *A : Accesses) {
        if (auto *LI = dyn_cast<LoadInst>(A); LI && LI->isVolatile())
          LI->setVolatile(false), Changed = true;
        else if (auto *SI = dyn_cast<StoreInst>(A); SI && SI->isVolatile())
          SI->setVolatile(false), Changed = true;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// WORKAROUND(CHIP-SPV/chipStar#2400, no upstream report): Mesa turns
// OpAtomicLoad and OpAtomicStore into plain accesses, which an Intel Xe2 core
// serves from its own cache, so a thread keeps reading the value it saw first.
// Integer atomic loads and stores become atomic or-with-0 and exchange, on
// every device: one module serves them all.
// Remove when Mesa keeps atomic loads and stores out of that cache.
class HipVulkanAtomicLoadStorePass
    : public HipRequiredPassInfoMixin<HipVulkanAtomicLoadStorePass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *LI = dyn_cast<LoadInst>(&I);
      auto *SI = dyn_cast<StoreInst>(&I);
      if (!(LI && LI->isAtomic()) && !(SI && SI->isAtomic()))
        continue;
      Type *Ty = getLoadStoreType(&I);
      if (!Ty->isIntegerTy())
        continue;
      IRBuilder<> B(&I);
      Value *Old = B.CreateAtomicRMW(
          LI ? AtomicRMWInst::Or : AtomicRMWInst::Xchg,
          getLoadStorePointerOperand(&I),
          LI ? ConstantInt::get(Ty, 0) : SI->getValueOperand(),
          getLoadStoreAlignment(&I),
          LI ? LI->getOrdering() : SI->getOrdering(),
          LI ? LI->getSyncScopeID() : SI->getSyncScopeID());
      if (LI)
        LI->replaceAllUsesWith(Old);
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
  static bool isRequired() { return true; }
};

// Logical SPIR-V cannot select between variables, so a load through a select
// of two pointers that are safe to load becomes a select of two loads. A store,
// or a load that may fault from a private pointer, goes on each side of a
// branch instead. A
// load through a phi of whole variables selects among a load of each by number.
class HipVulkanSpeculateSelectLoadsPass
    : public HipRequiredPassInfoMixin<HipVulkanSpeculateSelectLoadsPass> {
  // Collects the variables V is chosen from. False for any other source.
  static bool findVariables(Value *V, SmallPtrSetImpl<Value *> &Seen,
                            SmallSetVector<AllocaInst *, 4> &Vars) {
    if (auto *A = dyn_cast<AllocaInst>(V)) {
      Vars.insert(A);
      return A->isStaticAlloca();
    }
    if (isa<PoisonValue>(V) || !Seen.insert(V).second)
      return true;
    if (auto *S = dyn_cast<SelectInst>(V))
      return findVariables(S->getTrueValue(), Seen, Vars) &&
             findVariables(S->getFalseValue(), Seen, Vars);
    auto *P = dyn_cast<PHINode>(V);
    return P && all_of(P->incoming_values(), [&](Value *In) {
             return findVariables(In, Seen, Vars);
           });
  }

  // The number in Vars of the variable V points to.
  static Value *number(Value *V, const SmallSetVector<AllocaInst *, 4> &Vars,
                       DenseMap<Value *, Value *> &Done) {
    Type *I32 = Type::getInt32Ty(V->getContext());
    if (auto *A = dyn_cast<AllocaInst>(V))
      return ConstantInt::get(I32, llvm::find(Vars, A) - Vars.begin());
    if (isa<PoisonValue>(V))
      return PoisonValue::get(I32);
    if (Value *N = Done.lookup(V))
      return N;
    if (auto *S = dyn_cast<SelectInst>(V)) {
      // Unreachable code may hold a select of itself.
      Done[V] = PoisonValue::get(I32);
      Value *T = number(S->getTrueValue(), Vars, Done);
      Value *E = number(S->getFalseValue(), Vars, Done);
      return Done[V] =
                 IRBuilder<>(S).CreateSelect(S->getCondition(), T, E);
    }
    auto *P = cast<PHINode>(V);
    auto *N = PHINode::Create(I32, P->getNumIncomingValues(), "",
                              P->getIterator());
    Done[V] = N;
    for (unsigned I = 0; I < P->getNumIncomingValues(); ++I)
      N->addIncoming(number(P->getIncomingValue(I), Vars, Done),
                     P->getIncomingBlock(I));
    return N;
  }

  // The private pointer behind a cast of it to generic, else P.
  static Value *uncast(Value *P) {
    if (auto *C = dyn_cast<AddrSpaceCastInst>(P); C && !C->getSrcAddressSpace())
      return C->getPointerOperand();
    return P;
  }

  // Moves the GEPs between an access and a select of private pointers into the
  // select's arms, so that the access is through the select itself.
  static bool sinkGEPs(Instruction *Access, unsigned PtrIdx) {
    SmallVector<GetElementPtrInst *, 2> Geps;
    Value *Base = Access->getOperand(PtrIdx);
    while (auto *G = dyn_cast<GetElementPtrInst>(Base)) {
      Geps.push_back(G);
      Base = G->getPointerOperand();
    }
    SmallPtrSet<Value *, 8> Seen;
    SmallSetVector<AllocaInst *, 4> Vars;
    if (Geps.empty() || !isa<SelectInst>(Base) ||
        Base->getType()->getPointerAddressSpace() ||
        !findVariables(Base, Seen, Vars))
      return false;
    IRBuilder<> B(Access);
    // A select of unreachable code may use itself.
    std::function<Value *(Value *, unsigned)> Sink = [&](Value *P,
                                                         unsigned Depth) {
      if (auto *S = dyn_cast<SelectInst>(P); S && Depth < 8) {
        Value *T = Sink(S->getTrueValue(), Depth + 1);
        Value *E = Sink(S->getFalseValue(), Depth + 1);
        return B.CreateSelect(S->getCondition(), T, E);
      }
      for (GetElementPtrInst *G : reverse(Geps)) {
        Instruction *C = G->clone();
        C->setOperand(0, P);
        P = B.Insert(C);
      }
      return P;
    };
    Access->setOperand(PtrIdx, Sink(Base, 0));
    return true;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    bool Changed = false;
    for (Instruction &I : instructions(F)) {
      if (auto *L = dyn_cast<LoadInst>(&I); L && L->isSimple())
        Changed |= sinkGEPs(L, LoadInst::getPointerOperandIndex());
      else if (auto *St = dyn_cast<StoreInst>(&I); St && St->isSimple())
        Changed |= sinkGEPs(St, StoreInst::getPointerOperandIndex());
    }
    SmallVector<LoadInst *, 8> Work;
    for (Instruction &I : instructions(F))
      if (auto *L = dyn_cast<LoadInst>(&I); L && L->isSimple())
        Work.push_back(L);
    // By index: rewriting a nested choice appends the new loads.
    for (unsigned I = 0; I < Work.size(); ++I) {
      LoadInst *L = Work[I];
      auto Load = [&](BasicBlock::iterator At, Value *P) {
        auto *C = cast<LoadInst>(L->clone());
        C->setOperand(0, uncast(P));
        C->insertBefore(At);
        Work.push_back(C);
        return C;
      };
      // A load that may read a pointer the program did not choose.
      auto Speculate = [&](Value *P) {
        LoadInst *C = Load(L->getIterator(), P);
        C->dropUBImplyingAttrsAndMetadata();
        return C;
      };
      Value *New;
      if (auto *S = dyn_cast<SelectInst>(L->getPointerOperand())) {
        Value *T = S->getTrueValue(), *E = S->getFalseValue();
        auto Safe = [&](Value *P) {
          return isDereferenceableAndAlignedPointer(P, L->getType(),
                                                    L->getAlign(), DL);
        };
        if (Safe(T) && Safe(E)) {
          IRBuilder<> B(L);
          New = B.CreateSelect(S->getCondition(), Speculate(T), Speculate(E));
        } else if (!L->getPointerAddressSpace() || uncast(T) != T ||
                   uncast(E) != E) {
          Instruction *Then, *Else;
          SplitBlockAndInsertIfThenElse(S->getCondition(), L, &Then, &Else);
          auto *Phi = PHINode::Create(L->getType(), 2, "", L->getIterator());
          Phi->addIncoming(Load(Then->getIterator(), T), Then->getParent());
          Phi->addIncoming(Load(Else->getIterator(), E), Else->getParent());
          New = Phi;
        } else
          continue;
      } else if (isa<PHINode>(L->getPointerOperand())) {
        SmallPtrSet<Value *, 8> Seen;
        SmallSetVector<AllocaInst *, 4> Vars;
        if (!findVariables(L->getPointerOperand(), Seen, Vars) ||
            Vars.empty() || !all_of(Vars, [&](AllocaInst *A) {
              return isDereferenceableAndAlignedPointer(A, L->getType(),
                                                        L->getAlign(), DL);
            }))
          continue;
        DenseMap<Value *, Value *> Done;
        Value *N = number(L->getPointerOperand(), Vars, Done);
        IRBuilder<> B(L);
        New = Speculate(Vars[0]);
        for (unsigned K = 1; K < Vars.size(); ++K)
          New = B.CreateSelect(B.CreateICmpEQ(N, B.getInt32(K)),
                               Speculate(Vars[K]), New);
      } else
        continue;
      L->replaceAllUsesWith(New);
      L->eraseFromParent();
      Changed = true;
    }
    SmallVector<StoreInst *, 8> Stores;
    for (Instruction &I : instructions(F))
      if (auto *St = dyn_cast<StoreInst>(&I)) {
        if (isa<SelectInst>(St->getPointerOperand()))
          Stores.push_back(St);
      }
    // By index: a nested choice appends the stores of its arms.
    for (unsigned I = 0; I < Stores.size(); ++I) {
      StoreInst *St = Stores[I];
      auto *S = cast<SelectInst>(St->getPointerOperand());
      Instruction *Then, *Else;
      SplitBlockAndInsertIfThenElse(S->getCondition(), St, &Then, &Else);
      for (auto [At, P] : {std::pair{Then, S->getTrueValue()},
                           std::pair{Else, S->getFalseValue()}}) {
        auto *C = cast<StoreInst>(St->clone());
        C->setOperand(1, P);
        C->insertBefore(At->getIterator());
        if (isa<SelectInst>(P))
          Stores.push_back(C);
      }
      St->eraseFromParent();
    }
    return !Changed && Stores.empty() ? PreservedAnalyses::all()
                                      : PreservedAnalyses::none();
  }
};

// Logical SPIR-V has no null shared pointer. A null or an element of one shared
// array, picked by phi or select, becomes an index and an "is not null" flag.
class HipVulkanSharedNullPointerPass
    : public HipRequiredPassInfoMixin<HipVulkanSharedNullPointerPass> {
  using Tree = SmallSetVector<Value *, 8>;

  static bool isSharedPtr(Value *V) {
    auto *T = dyn_cast<PointerType>(V->getType());
    return T && T->getAddressSpace() == SPIRV_WORKGROUP_AS;
  }

  // The size of the smallest number in T, or 0 if it holds anything else.
  static uint64_t elementSize(Type *T, const DataLayout &DL) {
    if (isa<ArrayType, FixedVectorType>(T))
      return elementSize(T->getContainedType(0), DL);
    if (auto *ST = dyn_cast<StructType>(T)) {
      uint64_t Min = 0;
      for (Type *M : ST->elements()) {
        uint64_t Size = elementSize(M, DL);
        if (!Size)
          return 0;
        Min = Min ? std::min(Min, Size) : Size;
      }
      return Min;
    }
    if (!T->isIntegerTy() && !T->isFloatingPointTy())
      return 0;
    uint64_t Size = DL.getTypeAllocSize(T);
    return isPowerOf2_64(Size) ? Size : 0;
  }

  // Whether V is GEPs off the array G, every offset a whole number of elements.
  static bool isElement(Value *V, GlobalVariable *&G, const DataLayout &DL) {
    while (auto *Gep = dyn_cast<GEPOperator>(V)) {
      SmallMapVector<Value *, APInt, 4> Variable;
      APInt Constant(64, 0);
      if (!Gep->collectOffset(DL, 64, Variable, Constant))
        return false;
      V = Gep->getPointerOperand();
      auto *Base = dyn_cast<GlobalVariable>(getUnderlyingObject(V, 0));
      uint64_t Size = Base ? elementSize(Base->getValueType(), DL) : 0;
      if (!Size || Constant.srem(Size) ||
          any_of(Variable,
                 [&](auto &P) { return P.second.srem(Size) != 0; }))
        return false;
    }
    auto *Root = dyn_cast<GlobalVariable>(V);
    if (!Root || (G && Root != G) || !elementSize(Root->getValueType(), DL))
      return false;
    G = Root;
    return true;
  }

  // True if every leaf under V is null or an element of one array G.
  static bool collect(Value *V, Tree &Nodes, SmallVectorImpl<Value *> &Leaves,
                      GlobalVariable *&G, const DataLayout &DL) {
    if (isa<ConstantPointerNull>(V))
      return true;
    if (isa<PHINode, SelectInst>(V)) {
      if (!Nodes.insert(V))
        return true;
      auto *I = cast<Instruction>(V);
      return all_of(drop_begin(I->operands(), isa<SelectInst>(I) ? 1 : 0),
                    [&](Value *In) {
                      return collect(In, Nodes, Leaves, G, DL);
                    });
    }
    Leaves.push_back(V);
    return isElement(V, G, DL);
  }

  static bool isNullTest(User *U) {
    auto *Cmp = dyn_cast<ICmpInst>(U);
    return Cmp && Cmp->isEquality() &&
           any_of(Cmp->operands(), IsaPred<ConstantPointerNull>);
  }

  static bool isAtomicThrough(User *U, Value *V) {
    if (auto *RMW = dyn_cast<AtomicRMWInst>(U))
      return RMW->getValOperand() != V;
    auto *CX = dyn_cast<AtomicCmpXchgInst>(U);
    return CX && CX->getCompareOperand() != V && CX->getNewValOperand() != V;
  }

  // Any other user of a phi or select could tell a null from element 0.
  static bool usersAllowed(const Tree &Nodes) {
    return all_of(Nodes, [&](Value *V) {
      return all_of(V->users(), [&](User *U) {
        if (auto *St = dyn_cast<StoreInst>(U))
          return St->getValueOperand() != V;
        return Nodes.contains(U) || isa<LoadInst, GetElementPtrInst>(U) ||
               isAtomicThrough(U, V) || isNullTest(U);
      });
    });
  }

  // V is only dereferenced, so it may be any pointer where it would be null.
  static bool onlyDereferenced(Value *V) {
    return all_of(V->users(), [&](User *U) {
      if (auto *St = dyn_cast<StoreInst>(U))
        return St->getValueOperand() != V;
      if (isa<GetElementPtrInst, SelectInst>(U))
        return onlyDereferenced(U);
      return isa<LoadInst>(U) || isAtomicThrough(U, V);
    });
  }

  // I picks between null and one fixed address: shared, or a local array.
  static Value *onlyAddress(Instruction &I) {
    Value *Addr = nullptr;
    for (Value *V : drop_begin(I.operands(), isa<SelectInst>(I) ? 1 : 0)) {
      if (isa<ConstantPointerNull>(V))
        continue;
      auto *A = dyn_cast<AllocaInst>(V);
      bool Fixed = (A && A->isStaticAlloca()) ||
                   (isa<Constant>(V) && isSharedPtr(V) &&
                    isa<GlobalVariable>(V->stripInBoundsOffsets()));
      if (!Fixed || (Addr && V != Addr))
        return nullptr;
      Addr = V;
    }
    return Addr;
  }

  static bool rewrite(const Tree &Nodes, ArrayRef<Value *> Leaves,
                      GlobalVariable *G, const DataLayout &DL) {
    LLVMContext &C = G->getContext();
    Type *I64 = Type::getInt64Ty(C), *I1 = Type::getInt1Ty(C);
    uint64_t Size = elementSize(G->getValueType(), DL);
    DenseMap<Value *, Value *> Idx, NonNull;
    auto Get = [](DenseMap<Value *, Value *> &M, Value *V, Constant *Null) {
      return isa<ConstantPointerNull>(V) ? Null : M.lookup(V);
    };
    auto *Zero = ConstantInt::get(I64, 0);
    auto *False = ConstantInt::getFalse(C);
    // Phis and leaves first, so that selects find their operands.
    for (Value *V : Leaves) {
      NonNull[V] = ConstantInt::getTrue(C);
      auto *I = dyn_cast<Instruction>(V);
      if (!I) {
        APInt Off(64, 0);
        V->stripAndAccumulateConstantOffsets(DL, Off, true);
        Idx[V] = ConstantInt::get(I64, Off.getSExtValue() / (int64_t)Size);
        continue;
      }
      IRBuilder<> B(I);
      Value *Off = Zero;
      for (auto *Gep = dyn_cast<GEPOperator>(V); Gep;
           Gep = dyn_cast<GEPOperator>(Gep->getPointerOperand()))
        Off = B.CreateAdd(
            Off, B.CreateSExtOrTrunc(emitGEPOffset(&B, DL, Gep), I64));
      Idx[V] = B.CreateAShr(Off, Log2_64(Size));
    }
    for (Value *V : Nodes)
      if (auto *P = dyn_cast<PHINode>(V)) {
        IRBuilder<> B(P);
        Idx[P] = B.CreatePHI(I64, P->getNumIncomingValues());
        NonNull[P] = B.CreatePHI(I1, P->getNumIncomingValues());
      }
    // Selects may use each other in any order: create all, then fill in.
    for (Value *V : Nodes)
      if (auto *S = dyn_cast<SelectInst>(V)) {
        auto Make = [&](Type *T) {
          auto *P = PoisonValue::get(T);
          return SelectInst::Create(S->getCondition(), P, P, "",
                                    S->getIterator());
        };
        Idx[S] = Make(I64);
        NonNull[S] = Make(I1);
      }
    for (Value *V : Nodes)
      if (auto *S = dyn_cast<SelectInst>(V))
        for (unsigned Op : {1u, 2u}) {
          Value *In = S->getOperand(Op);
          cast<SelectInst>(Idx[S])->setOperand(Op, Get(Idx, In, Zero));
          cast<SelectInst>(NonNull[S])->setOperand(Op, Get(NonNull, In, False));
        }
    for (Value *V : Nodes)
      if (auto *P = dyn_cast<PHINode>(V))
        for (auto [In, Pred] : zip(P->incoming_values(), P->blocks())) {
          cast<PHINode>(Idx[P])->addIncoming(Get(Idx, In, Zero), Pred);
          cast<PHINode>(NonNull[P])->addIncoming(Get(NonNull, In, False), Pred);
        }
    for (Value *V : Nodes) {
      auto *I = cast<Instruction>(V);
      for (User *U : make_early_inc_range(I->users()))
        if (isNullTest(U)) {
          auto *Cmp = cast<ICmpInst>(U);
          Value *R = NonNull[I];
          if (Cmp->getPredicate() == ICmpInst::ICMP_EQ)
            R = IRBuilder<>(Cmp).CreateNot(R);
          Cmp->replaceAllUsesWith(R);
          Cmp->eraseFromParent();
        }
    }
    for (Value *V : Nodes) {
      auto *I = cast<Instruction>(V);
      BasicBlock *BB = I->getParent();
      IRBuilder<> B(BB, isa<PHINode>(I) ? BB->getFirstInsertionPt()
                                        : I->getIterator());
      I->replaceAllUsesWith(B.CreateInBoundsGEP(
          ArrayType::get(B.getInt8Ty(), Size), G, Idx[I]));
    }
    for (Value *V : Nodes)
      cast<Instruction>(V)->eraseFromParent();
    return true;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    // An access through a literal null never runs, and has no SPIR-V form.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      const Value *P = getLoadStorePointerOperand(&I);
      if (auto *RMW = dyn_cast<AtomicRMWInst>(&I))
        P = RMW->getPointerOperand();
      else if (auto *CX = dyn_cast<AtomicCmpXchgInst>(&I))
        P = CX->getPointerOperand();
      if (P && isa<ConstantPointerNull>(P) &&
          P->getType()->getPointerAddressSpace() == SPIRV_WORKGROUP_AS) {
        if (!I.use_empty())
          I.replaceAllUsesWith(PoisonValue::get(I.getType()));
        I.eraseFromParent();
        Changed = true;
      }
    }
    SmallVector<WeakTrackingVH, 8> Roots;
    for (Instruction &I : instructions(F))
      if (auto *Cmp = dyn_cast<ICmpInst>(&I)) {
        if (!Cmp->isEquality() || !isSharedPtr(Cmp->getOperand(0)) ||
            !isa<ConstantPointerNull>(Cmp->getOperand(1)))
          continue;
        // The shared array itself, or an element of it, is not null.
        if (isa<GlobalVariable>(Cmp->getOperand(0)->stripInBoundsOffsets())) {
          Cmp->replaceAllUsesWith(ConstantInt::getBool(
              F.getContext(), Cmp->getPredicate() == ICmpInst::ICMP_NE));
          Changed = true;
        } else
          Roots.push_back(Cmp->getOperand(0));
      } else if (isa<PHINode, SelectInst>(I) && I.getType()->isPointerTy() &&
                 any_of(I.operands(), IsaPred<ConstantPointerNull>)) {
        Value *Addr = onlyAddress(I);
        if (Addr && onlyDereferenced(&I)) {
          I.replaceAllUsesWith(Addr);
          Changed = true;
        } else if (isSharedPtr(&I))
          Roots.push_back(&I);
      }
    for (WeakTrackingVH &Root : Roots) {
      Tree Nodes;
      SmallVector<Value *, 8> Leaves;
      GlobalVariable *G = nullptr;
      const DataLayout &DL = F.getDataLayout();
      if (Root && isa<PHINode, SelectInst>(Root) &&
          collect(Root, Nodes, Leaves, G, DL) && G && usersAllowed(Nodes))
        Changed |= rewrite(Nodes, Leaves, G, DL);
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Logical SPIR-V cannot choose between two shared arrays at run time (MFEM's
// `transpose ? Bt : B`): branch on the choice and access one or the other.
class HipVulkanSplitSharedSelectPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitSharedSelectPass> {
  // The select I's pointer is indexed from, with the GEPs on the way, if it
  // chooses between different shared objects.
  static SelectInst *choice(Instruction &I,
                            SmallVectorImpl<GetElementPtrInst *> &Path) {
    Value *P = getLoadStorePointerOperand(&I);
    if (!P)
      return nullptr;
    Path.clear();
    while (auto *G = dyn_cast<GetElementPtrInst>(P)) {
      Path.push_back(G);
      P = G->getPointerOperand();
    }
    auto *S = dyn_cast<SelectInst>(P);
    if (!S || S->getType()->getPointerAddressSpace() != SPIRV_WORKGROUP_AS ||
        isa<ConstantPointerNull>(S->getTrueValue()) ||
        isa<ConstantPointerNull>(S->getFalseValue()) ||
        getUnderlyingObject(S->getTrueValue()) ==
            getUnderlyingObject(S->getFalseValue()))
      return nullptr;
    return S;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    SmallVector<Instruction *, 16> Work;
    for (Instruction &I : instructions(F))
      if (isa<LoadInst, StoreInst>(I))
        Work.push_back(&I);
    while (!Work.empty()) {
      Instruction *I = Work.pop_back_val();
      SmallVector<GetElementPtrInst *, 4> Path;
      SelectInst *S = choice(*I, Path);
      if (!S)
        continue;
      Instruction *Then, *Else;
      SplitBlockAndInsertIfThenElse(S->getCondition(), I, &Then, &Else);
      Instruction *Arms[2];
      for (auto [At, P, Arm] :
           {std::tuple{Then, S->getTrueValue(), &Arms[0]},
            std::tuple{Else, S->getFalseValue(), &Arms[1]}}) {
        Value *Ptr = P;
        for (GetElementPtrInst *G : reverse(Path)) {
          Instruction *C = G->clone();
          C->setOperand(0, Ptr);
          C->insertBefore(At->getIterator());
          Ptr = C;
        }
        *Arm = I->clone();
        (*Arm)->setOperand(isa<LoadInst>(I) ? 0 : 1, Ptr);
        (*Arm)->insertBefore(At->getIterator());
        // An arm may itself be a choice.
        Work.push_back(*Arm);
      }
      if (isa<LoadInst>(I)) {
        auto *Phi = PHINode::Create(I->getType(), 2, "", I->getIterator());
        Phi->addIncoming(Arms[0], Then->getParent());
        Phi->addIncoming(Arms[1], Else->getParent());
        I->replaceAllUsesWith(Phi);
      }
      Value *Old = getLoadStorePointerOperand(I);
      I->eraseFromParent();
      RecursivelyDeleteTriviallyDeadInstructions(Old);
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Logical SPIR-V cannot pick a variable through a phi either. A load or store
// through a phi of pointers (or a GEP of one), with no other memory access in
// the block before it, moves into the predecessors: lud-hip's sunk copy of
// peri_row or peri_col into m.
class HipVulkanSplitPhiAccessesPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitPhiAccessesPass> {
  // The phi I's pointer comes from, or null if I cannot move.
  static PHINode *movablePhi(Instruction &I) {
    auto *L = dyn_cast<LoadInst>(&I);
    auto *St = dyn_cast<StoreInst>(&I);
    if (!(L && L->isSimple()) && !(St && St->isSimple()))
      return nullptr;
    BasicBlock *BB = I.getParent();
    auto InBB = [&](Value *V) {
      auto *J = dyn_cast<Instruction>(V);
      return J && J->getParent() == BB;
    };
    // An index computed in the block must be a phi or a cast of one, which
    // each predecessor has a value for.
    auto Movable = [&](Value *V) {
      if (auto *C = dyn_cast<CastInst>(V); C && InBB(C))
        V = C->getOperand(0);
      return !InBB(V) || isa<PHINode>(V);
    };
    Value *Ptr = getLoadStorePointerOperand(&I);
    auto *G = dyn_cast<GetElementPtrInst>(Ptr);
    auto *P = dyn_cast<PHINode>(G ? G->getPointerOperand() : Ptr);
    if (!P || P->getParent() != BB ||
        (G && (G->getParent() != BB || !all_of(G->indices(), Movable))) ||
        (St && InBB(St->getValueOperand()) &&
         !isa<PHINode>(St->getValueOperand())) ||
        any_of(make_range(BB->getFirstNonPHIIt(), I.getIterator()),
               [](Instruction &J) { return J.mayReadOrWriteMemory(); }))
      return nullptr;
    return P;
  }

  // A phi of pointers into local or shared variables at fixed offsets, accessed
  // far from the phi: carry which one as an integer and branch on it.
  static bool indexPointerPhi(PHINode &Root, const DataLayout &DL) {
    SmallSetVector<PHINode *, 4> Phis;
    SmallSetVector<std::pair<Value *, int64_t>, 4> Leaves;
    SmallVector<Instruction *, 16> Accesses;
    SmallVector<GetElementPtrInst *, 8> Geps;
    Phis.insert(&Root);
    auto Leaf = [&](Value *V) -> std::optional<std::pair<Value *, int64_t>> {
      APInt Off(DL.getIndexTypeSizeInBits(V->getType()), 0);
      Value *A = V->stripAndAccumulateConstantOffsets(DL, Off, true);
      auto *Arg = dyn_cast<Argument>(A);
      auto *AI = dyn_cast<AllocaInst>(A);
      auto *GV = dyn_cast<GlobalVariable>(A);
      // The base must be there at every access, not only on the phi's edge.
      if (!((AI && AI->isStaticAlloca()) || (Arg && Arg->hasByValAttr()) ||
            (GV && GV->getAddressSpace() == SPIRV_WORKGROUP_AS)) ||
          A->getType() != V->getType())
        return std::nullopt;
      return std::make_pair(A, Off.getSExtValue());
    };
    for (unsigned N = 0; N != Phis.size(); ++N) {
      for (Value *V : Phis[N]->incoming_values()) {
        if (auto *P = dyn_cast<PHINode>(V))
          Phis.insert(P);
        else if (auto L = Leaf(V))
          Leaves.insert(*L);
        else if (!isa<UndefValue>(V))
          return false;
      }
      SmallVector<Value *, 8> Ptrs{Phis[N]};
      while (!Ptrs.empty()) {
        Value *Ptr = Ptrs.pop_back_val();
        for (Use &U : Ptr->uses()) {
          auto *I = cast<Instruction>(U.getUser());
          if (auto *P = dyn_cast<PHINode>(I); P && Ptr == Phis[N])
            Phis.insert(P);
          else if (auto *G = dyn_cast<GetElementPtrInst>(I);
                   G && U.getOperandNo() == 0) {
            Ptrs.push_back(G);
            Geps.push_back(G);
          }
          else if ((isa<LoadInst>(I) && U.getOperandNo() == 0) ||
                   (isa<StoreInst>(I) && U.getOperandNo() == 1))
            Accesses.push_back(I);
          else
            return false;
        }
      }
    }
    if (Leaves.empty() || Leaves.size() > 8)
      return false;
    // Offsets into one shared array are left to the array passes.
    if (Root.getType()->getPointerAddressSpace() == SPIRV_WORKGROUP_AS &&
        all_of(Leaves, [&](auto &L) { return L.first == Leaves[0].first; }))
      return false;

    Type *I32 = Type::getInt32Ty(Root.getContext());
    DenseMap<Value *, PHINode *> Which;
    for (PHINode *P : Phis)
      Which[P] =
          PHINode::Create(I32, P->getNumIncomingValues(), "", P->getIterator());
    for (PHINode *P : Phis)
      for (auto [V, Pred] : zip(P->incoming_values(), P->blocks())) {
        Value *In = ConstantInt::get(I32, 0);
        if (isa<PHINode>(V))
          In = Which[V];
        else if (auto L = Leaf(V))
          In = ConstantInt::get(
              I32, std::distance(Leaves.begin(), llvm::find(Leaves, *L)));
        Which[P]->addIncoming(In, Pred);
      }
    for (Instruction *I : Accesses) {
      SmallVector<GetElementPtrInst *, 4> Path;
      Value *Ptr = getLoadStorePointerOperand(I);
      while (auto *G = dyn_cast<GetElementPtrInst>(Ptr)) {
        Path.push_back(G);
        Ptr = G->getPointerOperand();
      }
      PHINode *Sel = Which[Ptr];
      SmallVector<std::pair<Value *, BasicBlock *>, 8> Results;
      auto Emit = [&](unsigned K, Instruction *At) {
        IRBuilder<> B(At);
        auto [A, Off] = Leaves[K];
        Value *Q = B.CreatePtrAdd(A, B.getInt64(Off));
        for (GetElementPtrInst *G : reverse(Path)) {
          Instruction *C = G->clone();
          C->setOperand(0, Q);
          Q = B.Insert(C);
        }
        Instruction *Arm = I->clone();
        Arm->setOperand(isa<LoadInst>(I) ? 0 : 1, Q);
        B.Insert(Arm);
        Results.push_back({Arm, At->getParent()});
      };
      // I stays at the head of the block that follows every arm.
      Instruction *At = I;
      for (unsigned K = 0; K + 1 < Leaves.size(); ++K) {
        Instruction *Then, *Else;
        IRBuilder<> B(At);
        Value *Is = B.CreateICmpEQ(Sel, B.getInt32(K));
        SplitBlockAndInsertIfThenElse(Is, At->getIterator(), &Then, &Else);
        Emit(K, Then);
        At = Else;
      }
      Emit(Leaves.size() - 1, At);
      if (isa<LoadInst>(I)) {
        // Each level of the if chain joins the one inside it.
        Value *V = Results.back().first;
        BasicBlock *From = Results.back().second;
        for (unsigned K = Results.size() - 1; K-- > 0;) {
          BasicBlock *Join = Results[K].second->getSingleSuccessor();
          auto *Phi = PHINode::Create(I->getType(), 2, "", Join->begin());
          Phi->addIncoming(Results[K].first, Results[K].second);
          Phi->addIncoming(V, From);
          V = Phi;
          From = Join;
        }
        I->replaceAllUsesWith(V);
      }
      I->eraseFromParent();
    }
    // Children were found after their parents.
    for (GetElementPtrInst *G : reverse(Geps))
      G->eraseFromParent();
    for (PHINode *P : Phis)
      P->dropAllReferences();
    for (PHINode *P : Phis)
      P->eraseFromParent();
    return true;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    for (BasicBlock &BB : F)
      for (Instruction &I : make_early_inc_range(BB)) {
        PHINode *P = movablePhi(I);
        if (!P)
          continue;
        // The access moves to the end of each predecessor, so one that also
        // leads elsewhere gets a block of its own on the edge.
        for (BasicBlock *Pred : SmallSetVector<BasicBlock *, 4>(
                 P->block_begin(), P->block_end()))
          if (Pred->getSingleSuccessor() != &BB)
            SplitBlockPredecessors(&BB, {Pred}, ".phi");
        auto *G = dyn_cast<GetElementPtrInst>(getLoadStorePointerOperand(&I));
        auto *L = dyn_cast<LoadInst>(&I);
        PHINode *NP = L ? PHINode::Create(L->getType(), P->getNumIncomingValues(),
                                          "", BB.begin())
                        : nullptr;
        DenseMap<BasicBlock *, Value *> Done;
        for (auto [V, Pred] : zip(P->incoming_values(), P->blocks())) {
          Value *&R = Done[Pred];
          if (!R) {
            IRBuilder<> B(Pred->getTerminator());
            Value *Ptr = V;
            if (G) {
              SmallVector<Value *, 4> Idx;
              for (Value *X : G->indices()) {
                auto *C = dyn_cast<CastInst>(X);
                C = C && C->getParent() == &BB ? C : nullptr;
                Value *Src = C ? C->getOperand(0) : X;
                if (auto *XP = dyn_cast<PHINode>(Src);
                    XP && XP->getParent() == &BB)
                  Src = XP->getIncomingValueForBlock(Pred);
                Idx.push_back(
                    C ? B.CreateCast(C->getOpcode(), Src, C->getType()) : Src);
              }
              Ptr = B.CreateGEP(G->getSourceElementType(), V, Idx, "",
                                G->getNoWrapFlags());
            }
            if (L) {
              R = B.CreateAlignedLoad(L->getType(), Ptr, L->getAlign());
            } else {
              auto *St = cast<StoreInst>(&I);
              Value *Val = St->getValueOperand();
              if (auto *VP = dyn_cast<PHINode>(Val); VP && VP->getParent() == &BB)
                Val = VP->getIncomingValueForBlock(Pred);
              R = B.CreateAlignedStore(Val, Ptr, St->getAlign());
            }
          }
          if (NP)
            NP->addIncoming(R, Pred);
        }
        if (NP)
          I.replaceAllUsesWith(NP);
        Value *Old = getLoadStorePointerOperand(&I);
        I.eraseFromParent();
        // A dead pointer phi left behind would stop the array retype.
        RecursivelyDeleteTriviallyDeadInstructions(Old);
        Changed = true;
      }
    // Erasing one group of phis takes its other members along: rescan.
    SmallPtrSet<PHINode *, 16> Kept;
    for (bool Again = true; Again;) {
      Again = false;
      for (BasicBlock &BB : F) {
        for (PHINode &P : BB.phis()) {
          if (!P.getType()->isPointerTy() ||
              (P.getType()->getPointerAddressSpace() != 0 &&
               P.getType()->getPointerAddressSpace() != SPIRV_WORKGROUP_AS) ||
              !Kept.insert(&P).second)
            continue;
          if (indexPointerPhi(P, F.getDataLayout())) {
            Changed = Again = true;
            break;
          }
        }
        if (Again)
          break;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A pointer to a local kept in a local that SROA cannot split, such as a
// struct's pointer to its own array, would be a pointer stored in memory, which
// Vulkan cannot express. When a field only ever holds one such pointer, its
// loads become that pointer and its stores go (#2864).
class HipVulkanForwardLocalPointersPass
    : public HipRequiredPassInfoMixin<HipVulkanForwardLocalPointersPass> {
  struct Field {
    Value *Base = nullptr; // Null when the field holds anything else.
    int64_t Offset = 0;
    bool Stored = false;
    SmallVector<StoreInst *, 2> Stores;
    SmallVector<LoadInst *, 4> Loads;
  };

  static bool forward(AllocaInst &A, const DataLayout &DL) {
    using Ref = std::pair<Value *, std::optional<int64_t>>;
    SmallVector<Ref, 16> Work{{&A, 0}};
    SmallPtrSet<Value *, 16> Seen{&A};
    MapVector<int64_t, Field> Fields;
    SmallVector<std::pair<int64_t, int64_t>, 8> Data; // Non-pointer accesses.
    SmallSet<int64_t, 4> SelfFields; // Fields given a pointer into A.
    while (!Work.empty()) {
      auto [P, Off] = Work.pop_back_val();
      for (Use &U : P->uses()) {
        auto *I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return false;
        if (isa<GetElementPtrInst, AddrSpaceCastInst>(I)) {
          std::optional<int64_t> New = Off;
          if (auto *G = dyn_cast<GetElementPtrInst>(I)) {
            APInt C(64, 0);
            if (Off && G->accumulateConstantOffset(DL, C))
              New = *Off + C.getSExtValue();
            else
              New = std::nullopt;
          }
          if (Seen.insert(I).second)
            Work.push_back({I, New});
          continue;
        }
        if (isa<ICmpInst>(I) || I->isLifetimeStartOrEnd())
          continue;
        auto *L = dyn_cast<LoadInst>(I);
        auto *S = dyn_cast<StoreInst>(I);
        if (!(L && L->isSimple()) && !(S && S->isSimple()))
          return false;
        if (S && S->getValueOperand() == P) {
          // Only into a field of A, which must then be forwarded.
          Value *To = S->getPointerOperand();
          APInt C(DL.getIndexTypeSizeInBits(To->getType()), 0);
          if (To->stripAndAccumulateConstantOffsets(DL, C, true) != &A)
            return false;
          SelfFields.insert(C.getSExtValue());
          if (U.getOperandNo() != StoreInst::getPointerOperandIndex())
            continue;
        }
        Type *T = getLoadStoreType(I);
        if (!T->isPointerTy()) {
          if (Off)
            Data.push_back({*Off, DL.getTypeStoreSize(T)});
          // Bytes, and integers as wide as a pointer (a union, a lowered
          // memcpy), may be a pointer's.
          else if (T->isIntegerTy(8) ||
                   (T->isIntegerTy() &&
                    DL.getTypeStoreSize(T) >= DL.getPointerSize()))
            return false;
          continue;
        }
        if (!Off)
          return false;
        Field &F = Fields[*Off];
        if (L) {
          F.Loads.push_back(L);
          continue;
        }
        F.Stores.push_back(S);
        Value *V = S->getValueOperand();
        APInt C(DL.getIndexTypeSizeInBits(V->getType()), 0);
        Value *Base = V->stripAndAccumulateConstantOffsets(DL, C, true);
        auto *BA = dyn_cast<AllocaInst>(Base);
        auto *Arg = dyn_cast<Argument>(Base);
        if (!((BA && BA->isStaticAlloca()) || (Arg && Arg->hasByValAttr())))
          Base = nullptr;
        if (!F.Stored)
          F.Base = Base, F.Offset = C.getSExtValue();
        else if (F.Base != Base || F.Offset != C.getSExtValue())
          F.Base = nullptr;
        F.Stored = true;
      }
      if (!Work.empty())
        continue;
      // Loads of a field that points into A are more pointers into A.
      for (auto &[At, F] : Fields)
        if (F.Base == &A)
          for (LoadInst *L : F.Loads)
            if (Seen.insert(L).second)
              Work.push_back({L, F.Offset});
    }
    int64_t Size = DL.getPointerSize();
    auto Sole = [&](int64_t At, const Field &F) {
      return F.Base && none_of(Data, [&](auto &R) {
               return R.first < At + Size && At < R.first + R.second;
             }) &&
             none_of(Fields, [&](auto &O) {
               return O.first != At && std::abs(O.first - At) < Size;
             }) &&
             all_of(F.Loads, [&](LoadInst *L) {
               auto *Def = dyn_cast<Instruction>(F.Base);
               unsigned To = L->getType()->getPointerAddressSpace();
               return L->getType() ==
                          F.Stores[0]->getValueOperand()->getType() &&
                      (To == SPIRV_GENERIC_AS ||
                       To == F.Base->getType()->getPointerAddressSpace()) &&
                      !(Def && Def->getParent() == L->getParent() &&
                        L->comesBefore(Def));
             });
    };
    // A's address must not stay behind in any field.
    for (int64_t At : SelfFields)
      if (!Sole(At, Fields[At]))
        return false;
    bool Changed = false;
    SmallVector<Instruction *, 8> Dead;
    for (auto &[At, F] : Fields) {
      if (!Sole(At, F))
        continue;
      for (LoadInst *L : F.Loads) {
        IRBuilder<> B(L);
        Value *V = F.Base;
        if (F.Offset)
          V = B.CreateConstGEP1_64(B.getInt8Ty(), V, F.Offset);
        L->replaceAllUsesWith(B.CreateAddrSpaceCast(V, L->getType()));
        Dead.push_back(L);
      }
      append_range(Dead, F.Stores);
      Changed = true;
    }
    for (Instruction *I : Dead)
      I->eraseFromParent();
    return Changed;
  }

public:
  PreservedAnalyses run(Function &Fn, FunctionAnalysisManager &) {
    SmallVector<AllocaInst *, 8> Allocas;
    for (Instruction &I : instructions(Fn))
      if (auto *A = dyn_cast<AllocaInst>(&I))
        Allocas.push_back(A);
    bool Changed = false;
    for (AllocaInst *A : Allocas)
      Changed |= forward(*A, Fn.getDataLayout());
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Gives a void function one exit block: its returns and its unreachables, which
// are undefined behaviour to reach, branch to it.
class HipVulkanSingleExitPass
    : public HipRequiredPassInfoMixin<HipVulkanSingleExitPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    SmallVector<Instruction *, 4> Exits;
    for (BasicBlock &BB : F)
      if (isa<ReturnInst, UnreachableInst>(BB.getTerminator()))
        Exits.push_back(BB.getTerminator());
    if (Exits.size() < 2 || !F.getReturnType()->isVoidTy())
      return PreservedAnalyses::all();
    BasicBlock *Exit = BasicBlock::Create(F.getContext(), "exit", &F);
    ReturnInst::Create(F.getContext(), Exit);
    for (Instruction *I : Exits) {
      IRBuilder<>(I).CreateBr(Exit);
      I->eraseFromParent();
    }
    return PreservedAnalyses::none();
  }
};

// Vulkan has no numeric address for shared memory: an address that is added to
// and aligned (Kokkos' scratch allocator) is computed as an offset instead.
class HipVulkanSharedIntToPtrPass
    : public HipRequiredPassInfoMixin<HipVulkanSharedIntToPtrPass> {
  // The variable V points into, or null. Sets Align to what V's masks assume.
  static GlobalVariable *sharedBase(Value *V, uint64_t &Align) {
    if (auto *P = dyn_cast<PtrToIntOperator>(V)) {
      if (!P->getType()->isIntegerTy(64))
        return nullptr;
      Value *Ptr = P->getPointerOperand();
      while (isa<GEPOperator, AddrSpaceCastOperator>(Ptr))
        Ptr = cast<Operator>(Ptr)->getOperand(0);
      auto *G = dyn_cast<GlobalVariable>(Ptr);
      return G && G->getAddressSpace() == SPIRV_WORKGROUP_AS ? G : nullptr;
    }
    auto *O = dyn_cast<Operator>(V);
    if (!O || !O->getType()->isIntegerTy(64))
      return nullptr;
    if (O->getOpcode() == Instruction::And) {
      auto *Mask = dyn_cast<ConstantInt>(O->getOperand(1));
      if (!Mask || !Mask->getValue().isNegatedPowerOf2() ||
          Mask->getValue().abs().ugt(4096))
        return nullptr;
      Align = std::max(Align, Mask->getValue().abs().getZExtValue());
      return sharedBase(O->getOperand(0), Align);
    }
    if (O->getOpcode() == Instruction::Sub)
      return containsAddress(O->getOperand(1))
                 ? nullptr
                 : sharedBase(O->getOperand(0), Align);
    if (O->getOpcode() != Instruction::Add)
      return nullptr;
    bool Left = containsAddress(O->getOperand(0));
    if (Left == containsAddress(O->getOperand(1)))
      return nullptr;
    return sharedBase(O->getOperand(Left ? 0 : 1), Align);
  }

  static bool containsAddress(Value *V) {
    if (isa<PtrToIntOperator>(V))
      return true;
    auto *O = dyn_cast<Operator>(V);
    return O && isa<BinaryOperator, ConstantExpr>(O) &&
           any_of(O->operands(),
                  [](Value *Op) { return containsAddress(Op); });
  }

  // V, accepted by sharedBase, less the variable's address.
  static Value *offset(Value *V, IRBuilder<> &B, const DataLayout &DL) {
    if (auto *P = dyn_cast<PtrToIntOperator>(V)) {
      Value *Off = B.getInt64(0);
      for (Value *Ptr = P->getPointerOperand();
           isa<GEPOperator, AddrSpaceCastOperator>(Ptr);
           Ptr = cast<Operator>(Ptr)->getOperand(0))
        if (auto *G = dyn_cast<GEPOperator>(Ptr))
          Off = B.CreateAdd(Off, B.CreateSExtOrTrunc(emitGEPOffset(&B, DL, G),
                                                     B.getInt64Ty()));
      return Off;
    }
    auto *O = cast<Operator>(V);
    Value *L = O->getOperand(0), *R = O->getOperand(1);
    if (O->getOpcode() == Instruction::And)
      return B.CreateAnd(offset(L, B, DL), R);
    if (O->getOpcode() == Instruction::Sub)
      return B.CreateSub(offset(L, B, DL), R);
    if (!containsAddress(L))
      std::swap(L, R);
    return B.CreateAdd(offset(L, B, DL), R);
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    const DataLayout &DL = F.getDataLayout();
    bool Changed = false;
    // A constant integer round trip cancels out; address spaces are not
    // inferred through it.
    for (Instruction &I : instructions(F))
      for (Use &U : I.operands())
        if (auto *CE = dyn_cast<ConstantExpr>(U.get()))
          if (Constant *Folded = ConstantFoldConstant(CE, DL); Folded != CE) {
            U.set(Folded);
            Changed = true;
          }
    // A virtual base offset is a load from a constant vtable, addressed
    // through an integer that changes its address space.
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      auto *LI = dyn_cast<LoadInst>(&I);
      if (!LI || !LI->isSimple() || !LI->getType()->isIntegerTy(64))
        continue;
      Value *P = LI->getPointerOperand();
      APInt Off(64, 0);
      while (auto *O = dyn_cast<Operator>(P)) {
        if (auto *G = dyn_cast<GEPOperator>(O)) {
          if (!G->accumulateConstantOffset(DL, Off))
            break;
        } else if (O->getOpcode() == Instruction::IntToPtr) {
          auto *Int = dyn_cast<PtrToIntOperator>(O->getOperand(0));
          if (!Int)
            break;
          O = Int;
        } else if (O->getOpcode() != Instruction::AddrSpaceCast) {
          break;
        }
        P = O->getOperand(0);
      }
      auto *G = dyn_cast<GlobalVariable>(P);
      if (!G || !G->isConstant() || !G->hasDefinitiveInitializer())
        continue;
      if (Constant *C = ConstantFoldLoadFromConst(G->getInitializer(),
                                                  LI->getType(), Off, DL)) {
        LI->replaceAllUsesWith(ConstantFoldConstant(C, DL));
        LI->eraseFromParent();
        Changed = true;
      }
    }

    SmallVector<IntToPtrInst *, 4> Casts;
    for (Instruction &I : instructions(F))
      if (auto *C = dyn_cast<IntToPtrInst>(&I))
        Casts.push_back(C);
    for (IntToPtrInst *C : Casts) {
      if (!C->getType()->isPointerTy() ||
          C->getAddressSpace() != SPIRV_GENERIC_AS)
        continue;
      uint64_t Align = 1;
      GlobalVariable *G = sharedBase(C->getOperand(0), Align);
      if (!G)
        continue;
      if (G->getPointerAlignment(DL).value() < Align)
        G->setAlignment(llvm::Align(Align));
      IRBuilder<> B(C);
      Value *Off = offset(C->getOperand(0), B, DL);
      C->replaceAllUsesWith(B.CreateGEP(
          B.getInt8Ty(), ConstantExpr::getAddrSpaceCast(G, C->getType()), Off));
      // The address arithmetic, left dead, would keep G from being retyped.
      SmallVector<WeakTrackingVH, 4> Dead = {C};
      RecursivelyDeleteTriviallyDeadInstructionsPermissive(Dead);
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A pointer known to be global is not local and vice versa: to_local and
// to_global of it, casts between the two address spaces, are null. Folds the
// branches on them, whose other side Vulkan could not express.
class HipVulkanResolveAddrSpaceCastsPass
    : public HipRequiredPassInfoMixin<HipVulkanResolveAddrSpaceCastsPass> {
  static bool isNullCast(Value *V) {
    auto *ASC = dyn_cast<AddrSpaceCastOperator>(V);
    if (!ASC)
      return false;
    unsigned From = ASC->getSrcAddressSpace(), To = ASC->getDestAddressSpace();
    return isa<ConstantPointerNull>(ASC->getPointerOperand()) ||
           (From != To && From != SPIRV_GENERIC_AS && To != SPIRV_GENERIC_AS);
  }

  // Whether V is made of shared variables and null alone.
  static bool isSharedAddress(Value *V, SmallPtrSetImpl<Value *> &Seen) {
    if (auto *G = dyn_cast<GlobalVariable>(V))
      return G->getAddressSpace() == SPIRV_WORKGROUP_AS;
    if (isa<ConstantPointerNull>(V))
      return true;
    if (!Seen.insert(V).second)
      return true;
    if (isa<GEPOperator, AddrSpaceCastOperator>(V))
      return isSharedAddress(cast<Operator>(V)->getOperand(0), Seen);
    if (auto *S = dyn_cast<SelectInst>(V))
      return isSharedAddress(S->getTrueValue(), Seen) &&
             isSharedAddress(S->getFalseValue(), Seen);
    auto *P = dyn_cast<PHINode>(V);
    return P && all_of(P->incoming_values(), [&](Value *In) {
             return isSharedAddress(In, Seen);
           });
  }

  // V, accepted by isSharedAddress, as an integer, computed before At or, for
  // an instruction, where it is defined.
  static Value *address(Value *V, Instruction *At,
                        DenseMap<Value *, Value *> &Map) {
    if (Value *Known = Map.lookup(V))
      return Known;
    if (auto *I = dyn_cast<Instruction>(V))
      At = I;
    IRBuilder<> B(At);
    const DataLayout &DL = At->getDataLayout();
    Type *I64 = B.getInt64Ty();
    if (isa<ConstantPointerNull>(V))
      return B.getInt64(0);
    if (auto *G = dyn_cast<GlobalVariable>(V)) {
      // Distinct objects get distinct offsets: their place in one layout,
      // which starts past zero so that none of them looks null.
      uint64_t Base = 4096;
      for (GlobalVariable &O : G->getParent()->globals())
        if (O.getAddressSpace() == SPIRV_WORKGROUP_AS) {
          Base = alignTo(Base, O.getPointerAlignment(DL));
          if (&O == G)
            break;
          Base += DL.getTypeAllocSize(O.getValueType());
        }
      return B.getInt64(Base);
    }
    if (auto *P = dyn_cast<PHINode>(V)) {
      PHINode *New = B.CreatePHI(I64, P->getNumIncomingValues());
      Map[V] = New;
      for (auto [In, Pred] : zip(P->incoming_values(), P->blocks()))
        New->addIncoming(address(In, Pred->getTerminator(), Map), Pred);
      return New;
    }
    Value *R;
    if (auto *S = dyn_cast<SelectInst>(V))
      R = B.CreateSelect(S->getCondition(),
                         address(S->getTrueValue(), At, Map),
                         address(S->getFalseValue(), At, Map));
    else {
      R = address(cast<Operator>(V)->getOperand(0), At, Map);
      if (auto *Gep = dyn_cast<GEPOperator>(V))
        R = B.CreateAdd(
            R, B.CreateSExtOrTrunc(emitGEPOffset(&B, DL, Gep), I64));
    }
    // A constant's arithmetic may sit in one predecessor only.
    if (isa<Instruction>(V))
      Map[V] = R;
    return R;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    bool Changed = false;
    const DataLayout &DL0 = F.getDataLayout();
    // A shared array has no address in Vulkan; its byte offset stands in.
    SmallVector<PtrToIntInst *, 8> PtrToInts;
    for (Instruction &I : instructions(F))
      if (auto *PTI = dyn_cast<PtrToIntInst>(&I))
        PtrToInts.push_back(PTI);
    // Deleted only afterwards: they share address arithmetic.
    SmallVector<WeakTrackingVH, 8> Dead;
    for (PtrToIntInst *PTI : PtrToInts) {
        SmallPtrSet<Value *, 8> Seen;
        if (!PTI->getType()->isIntegerTy() ||
            !isSharedAddress(PTI->getPointerOperand(), Seen))
          continue;
        DenseMap<Value *, Value *> Map;
        Value *A = address(PTI->getPointerOperand(), PTI, Map);
        PTI->replaceAllUsesWith(
            IRBuilder<>(PTI).CreateZExtOrTrunc(A, PTI->getType()));
        Dead.push_back(PTI);
        Changed = true;
    }
    // The address arithmetic, left dead, would keep G from being retyped.
    RecursivelyDeleteTriviallyDeadInstructionsPermissive(Dead);
    // No other object is at the address of a local nothing else can point to.
    SmallVector<ICmpInst *, 4> LocalCmps;
    for (Instruction &I : instructions(F)) {
      auto *Cmp = dyn_cast<ICmpInst>(&I);
      if (!Cmp || !Cmp->isEquality() ||
          !Cmp->getOperand(0)->getType()->isPointerTy())
        continue;
      const Value *A = getUnderlyingObject(Cmp->getOperand(0));
      const Value *B = getUnderlyingObject(Cmp->getOperand(1));
      if (isa<AllocaInst>(B))
        std::swap(A, B);
      if (isa<AllocaInst>(A) && isa<LoadInst, Argument, GlobalVariable>(B) &&
          !capturesAnything(
              PointerMayBeCaptured(A, CaptureComponents::Provenance).WithRet))
        LocalCmps.push_back(Cmp);
    }
    SmallVector<WeakTrackingVH, 8> CmpOps;
    for (ICmpInst *Cmp : LocalCmps) {
      CmpOps.append(Cmp->op_begin(), Cmp->op_end());
      Cmp->replaceAllUsesWith(ConstantInt::getBool(
          Cmp->getType(), Cmp->getPredicate() == CmpInst::ICMP_NE));
      Cmp->eraseFromParent();
      Changed = true;
    }
    RecursivelyDeleteTriviallyDeadInstructionsPermissive(CmpOps);
    for (Instruction &I : instructions(F))
      for (Use &U : I.operands())
        if (U->getType()->isPointerTy() && isNullCast(U)) {
          U.set(ConstantPointerNull::get(cast<PointerType>(U->getType())));
          Changed = true;
        }
    if (!Changed)
      return PreservedAnalyses::all();
    const DataLayout &DL = DL0;
    for (Instruction &I : make_early_inc_range(instructions(F)))
      if (isa<CmpInst>(I))
        if (Value *V = simplifyInstruction(&I, DL)) {
          I.replaceAllUsesWith(V);
          I.eraseFromParent();
        }
    for (BasicBlock &BB : F)
      ConstantFoldTerminator(&BB, /*DeleteDeadConditions=*/true);
    removeUnreachableBlocks(F);
    return PreservedAnalyses::none();
  }
};

// Vulkan has no pointers in push constants: each pointer field of a kernel's
// by-value argument becomes a trailing pointer argument named
// __chip_argfield_<argument number>_<byte offset>, stored over the field in a
// local copy, and the argument's type has integers in place of pointers.
class HipVulkanSplitPointerFieldsPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitPointerFieldsPass> {
  // T with its pointers replaced by integers; collects their byte offsets.
  static Type *withoutPtrs(const DataLayout &DL, Type *T, uint64_t Off,
                           SmallVectorImpl<std::pair<uint64_t, Type *>> &PtrOffs) {
    if (T->isPointerTy()) {
      // A function pointer (address space 0) is a number, not a buffer.
      if (T->getPointerAddressSpace() != 0)
        PtrOffs.emplace_back(Off, T);
      return DL.getIntPtrType(T);
    }
    if (auto *ST = dyn_cast<StructType>(T)) {
      const StructLayout *SL = DL.getStructLayout(ST);
      SmallVector<Type *, 8> Elems;
      for (auto [I, E] : enumerate(ST->elements()))
        Elems.push_back(
            withoutPtrs(DL, E, Off + SL->getElementOffset(I), PtrOffs));
      return StructType::get(T->getContext(), Elems, ST->isPacked());
    }
    if (auto *AT = dyn_cast<ArrayType>(T)) {
      Type *E = AT->getElementType();
      for (uint64_t I = 0; I < AT->getNumElements(); ++I)
        withoutPtrs(DL, E, Off + I * DL.getTypeAllocSize(E), PtrOffs);
      SmallVector<std::pair<uint64_t, Type *>, 4> Ignored;
      return ArrayType::get(withoutPtrs(DL, E, 0, Ignored), AT->getNumElements());
    }
    return T;
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const DataLayout &DL = M.getDataLayout();
    LLVMContext &C = M.getContext();
    bool Changed = false;
    SmallVector<Function *, 8> Kernels;
    for (Function &F : M)
      if (F.getCallingConv() == CallingConv::SPIR_KERNEL && !F.isDeclaration())
        Kernels.push_back(&F);
    for (Function *F : Kernels) {
      // (argument, pointer field offsets, type without pointers)
      SmallVector<
          std::tuple<unsigned, SmallVector<std::pair<uint64_t, Type *>, 4>,
                     Type *>,
          4>
          Split;
      for (Argument &A : F->args()) {
        if (!A.hasByValAttr())
          continue;
        SmallVector<std::pair<uint64_t, Type *>, 4> Offs;
        Type *NewT = withoutPtrs(DL, A.getParamByValType(), 0, Offs);
        if (!Offs.empty())
          Split.emplace_back(A.getArgNo(), Offs, NewT);
      }
      if (Split.empty())
        continue;
      Changed = true;
      SmallVector<Type *, 8> Params(F->getFunctionType()->params());
      SmallVector<std::string, 8> Names;
      for (auto &[ArgNo, Offs, NewT] : Split)
        for (uint64_t Off : make_first_range(Offs)) {
          Params.push_back(PointerType::get(C, SPIRV_CROSSWORKGROUP_AS));
          Names.push_back("__chip_argfield_" + std::to_string(ArgNo) + "_" +
                          std::to_string(Off));
        }
      auto *NF = Function::Create(
          FunctionType::get(F->getReturnType(), Params, false),
          F->getLinkage(), F->getAddressSpace(), "", &M);
      NF->copyAttributesFrom(F);
      NF->copyMetadata(F, 0);
      NF->takeName(F);
      NF->splice(NF->begin(), F);
      for (Argument &A : F->args()) {
        A.replaceAllUsesWith(NF->getArg(A.getArgNo()));
        NF->getArg(A.getArgNo())->takeName(&A);
      }
      unsigned Extra = F->arg_size();
      IRBuilder<> B(&*NF->getEntryBlock().getFirstInsertionPt());
      SmallVector<LoadInst *, 4> Dead;
      for (auto &[ArgNo, Offs, NewT] : Split) {
        Argument *A = NF->getArg(ArgNo);
        Type *T = A->getParamByValType();
        // Pointer fields only read whole are forwarded, not copied.
        SmallVector<std::pair<LoadInst *, int64_t>, 4> Fwd;
        bool Forward = true;
        // A load at a run-time offset may read any pointer field, so none can
        // be an argument: the copy holds the addresses the client passed.
        bool InPlace = false, VarGEP = false, Unbounded = false;
        SmallVector<GetElementPtrInst *, 8> GEPs;
        // Accesses start somewhere in [first, first + second].
        using Span = std::pair<int64_t, int64_t>;
        uint64_t AllocSize = DL.getTypeAllocSize(T);
        Forward = AllocSize <= INT64_MAX;
        int64_t Size = Forward ? AllocSize : 0;
        auto Overlaps = [&](std::optional<Span> R, Type *Ty) {
          if (!R || DL.getTypeStoreSize(Ty).isScalable() ||
              DL.getTypeStoreSize(Ty).getFixedValue() > (uint64_t)Size)
            return true;
          // Each term is at most Size <= INT64_MAX, so End cannot wrap.
          uint64_t End = (uint64_t)R->first + R->second +
                         DL.getTypeStoreSize(Ty).getFixedValue();
          return any_of(Offs, [&](auto &P) {
            return P.first < End &&
                   (uint64_t)R->first < P.first + DL.getTypeStoreSize(P.second);
          });
        };
        std::function<bool(Type *)> HasPtr = [&](Type *Ty) {
          return Ty->isPtrOrPtrVectorTy() ||
                 any_of(Ty->subtypes(), [&](Type *E) { return HasPtr(E); });
        };
        std::function<void(Value *, std::optional<Span>)> Walk =
            [&](Value *V, std::optional<Span> R) {
              for (User *U : V->users()) {
                if (auto *G = dyn_cast<GetElementPtrInst>(U)) {
                  GEPs.push_back(G);
                  VarGEP |= !G->hasAllConstantIndices();
                  // Only inbounds GEPs retain object bounds.
                  std::optional<Span> N;
                  APInt O(DL.getIndexTypeSizeInBits(G->getType()), 0);
                  if (R && G->isInBounds()) {
                    int64_t Sum;
                    if (G->accumulateConstantOffset(DL, O)) {
                      if (O.trySExtValue() &&
                          !AddOverflow(R->first, *O.trySExtValue(), Sum))
                        N = Span{Sum, R->second};
                    } else {
                      // A variable index stays inside the argument.
                      int64_t Lo = G->hasNoUnsignedWrap() ? R->first : 0;
                      N = Span{Lo, Size - Lo};
                    }
                    if (N && (N->first < 0 || N->first > Size))
                      N.reset();
                    else if (N)
                      N->second = std::min(N->second, Size - N->first);
                  }
                  Walk(G, N);
                } else if (auto *L = dyn_cast<LoadInst>(U)) {
                  auto Field = [&](auto &P) {
                    return R && !R->second && (int64_t)P.first == R->first &&
                           P.second == L->getType();
                  };
                  if (L->isSimple() && any_of(Offs, Field))
                    Fwd.emplace_back(L, R->first);
                  else if (Overlaps(R, L->getType())) {
                    Forward = false;
                    InPlace |= R && R->second;
                    Unbounded |= !R;
                  }
                } else if (auto *St = dyn_cast<StoreInst>(U)) {
                  Type *VT = St->getValueOperand()->getType();
                  Forward &= St->getPointerOperand() == V && !HasPtr(VT) &&
                             !Overlaps(R, VT);
                } else if (auto *II = dyn_cast<IntrinsicInst>(U)) {
                  Forward &= II->isLifetimeStartOrEnd();
                } else if (isa<AddrSpaceCastInst>(U))
                  Walk(U, R);
                else
                  Forward = false;
              }
            };
        Walk(A, Span{0, 0});
        InPlace |= VarGEP && Unbounded;
        SmallVector<std::pair<uint64_t, Type *>, 4> Ignored;
        if (InPlace)
          for (GetElementPtrInst *G : GEPs) {
            Type *S = withoutPtrs(DL, G->getSourceElementType(), 0, Ignored);
            G->setSourceElementType(S);
            G->setResultElementType(GetElementPtrInst::getIndexedType(
                S, SmallVector<Value *, 4>(G->indices())));
          }
        AllocaInst *Copy = B.CreateAlloca(Forward || InPlace ? NewT : T,
                                          DL.getAllocaAddrSpace());
        Copy->setAlignment(A->getParamAlign().valueOrOne());
        A->replaceAllUsesWith(Copy);
        B.CreateStore(B.CreateLoad(NewT, A), Copy);
        for (auto [Off, PtrTy] : Offs) {
          Argument *P = NF->getArg(Extra++);
          P->setName(Names[P->getArgNo() - F->arg_size()]);
          if (Forward) {
            for (auto &[L, LOff] : Fwd)
              if (LOff == (int64_t)Off) {
                IRBuilder<> LB(L);
                L->replaceAllUsesWith(
                    LB.CreatePointerBitCastOrAddrSpaceCast(P, L->getType()));
                Dead.push_back(L);
              }
            continue;
          }
          if (InPlace)
            continue;
          Value *Field = B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Copy, Off);
          B.CreateStore(B.CreatePointerBitCastOrAddrSpaceCast(P, PtrTy), Field);
        }
        NF->removeParamAttr(ArgNo, Attribute::ByVal);
        NF->addParamAttr(ArgNo, Attribute::getWithByValType(C, NewT));
      }
      for (LoadInst *L : Dead)
        L->eraseFromParent();
      F->replaceAllUsesWith(NF);
      F->eraseFromParent();
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Removes the hidden pointer arguments that optimization left unused: without
// a storage buffer the runtime could not tell them from client arguments.
class HipVulkanDropDeadHiddenArgsPass
    : public HipRequiredPassInfoMixin<HipVulkanDropDeadHiddenArgsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (Function &F : make_early_inc_range(M)) {
      if (F.getCallingConv() != CallingConv::SPIR_KERNEL || F.isDeclaration())
        continue;
      SmallVector<Type *, 8> Params;
      SmallVector<AttributeSet, 8> ParamAttrs;
      SmallVector<Argument *, 8> Kept;
      for (Argument &A : F.args())
        if (!A.use_empty() || !(A.getName().starts_with(ChipArgFieldPrefix) ||
                                A.getName().starts_with(ChipDevGlobalArgPrefix))) {
          Params.push_back(A.getType());
          ParamAttrs.push_back(F.getAttributes().getParamAttrs(A.getArgNo()));
          Kept.push_back(&A);
        }
      if (Kept.size() == F.arg_size())
        continue;
      Changed = true;
      auto *NF = Function::Create(
          FunctionType::get(F.getReturnType(), Params, false), F.getLinkage(),
          F.getAddressSpace(), "", &M);
      NF->copyMetadata(&F, 0);
      NF->setCallingConv(F.getCallingConv());
      NF->setAttributes(AttributeList::get(F.getContext(),
                                           F.getAttributes().getFnAttrs(),
                                           F.getAttributes().getRetAttrs(),
                                           ParamAttrs));
      NF->takeName(&F);
      NF->splice(NF->begin(), &F);
      for (auto [A, NA] : zip(Kept, NF->args())) {
        A->replaceAllUsesWith(&NA);
        NA.takeName(A);
      }
      F.replaceAllUsesWith(NF);
      F.eraseFromParent();
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A large grid launches as several dispatches (slices). A kernel that asks for
// its block or thread position gets the hidden argument ChipVulkanSliceArg,
// {first block of the slice, grid size}, and its queries count from the grid.
class HipVulkanSliceArgPass
    : public HipRequiredPassInfoMixin<HipVulkanSliceArgPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    LLVMContext &C = M.getContext();
    auto *I32 = Type::getInt32Ty(C);
    auto *SliceTy = StructType::getTypeByName(C, ChipVulkanSliceArg);
    if (!SliceTy) {
      // The runtime knows the argument by its type's name, and SPIR-V merges
      // identical structs: take a length no struct of the program has.
      TypeFinder Structs;
      Structs.run(M, /*onlyNamed=*/false);
      unsigned N = 6;
      while (any_of(Structs, [&](StructType *ST) {
        return ST->getNumElements() == 1 &&
               ST->getElementType(0) == ArrayType::get(I32, N);
      }))
        ++N;
      SliceTy = StructType::create({ArrayType::get(I32, N)}, ChipVulkanSliceArg);
    }
    bool Changed = false;
    SmallVector<Function *, 8> Kernels(make_pointer_range(M.functions()));
    for (Function *FP : Kernels) {
      Function &F = *FP;
      // The runtime launches a variable's initializer itself, as one block.
      if (F.getCallingConv() != CallingConv::SPIR_KERNEL || F.isDeclaration() ||
          F.getName().starts_with(ChipVarInitPrefix))
        continue;
      // 0: block index, 1: thread index, 2: grid size.
      SmallVector<std::pair<CallInst *, int>, 8> Queries;
      for (Instruction &I : instructions(F))
        if (auto *CI = dyn_cast<CallInst>(&I))
          if (Function *Callee = CI->getCalledFunction()) {
            int Kind = StringSwitch<int>(Callee->getName())
                           .Case("_Z12get_group_idj", 0)
                           .Case("_Z13get_global_idj", 1)
                           .Case("_Z14get_num_groupsj", 2)
                           .Default(-1);
            if (Kind >= 0)
              Queries.emplace_back(CI, Kind);
          }
      if (Queries.empty())
        continue;
      Changed = true;
      SmallVector<Type *, 8> Params;
      for (Argument &A : F.args())
        Params.push_back(A.getType());
      Params.push_back(PointerType::getUnqual(C));
      auto *NF = Function::Create(
          FunctionType::get(F.getReturnType(), Params, false), F.getLinkage(),
          F.getAddressSpace(), "", &M);
      NF->copyMetadata(&F, 0);
      NF->setCallingConv(F.getCallingConv());
      NF->setAttributes(F.getAttributes());
      NF->takeName(&F);
      NF->splice(NF->begin(), &F);
      for (auto [A, NA] : zip(F.args(), NF->args())) {
        A.replaceAllUsesWith(&NA);
        NA.takeName(&A);
      }
      F.replaceAllUsesWith(NF);
      F.eraseFromParent();
      Argument *Slice = NF->getArg(NF->arg_size() - 1);
      Slice->setName(ChipVulkanSliceArg);
      Slice->addAttr(Attribute::getWithByValType(C, SliceTy));
      IRBuilder<> B(C);
      for (auto [CI, Kind] : Queries) {
        B.SetInsertPoint(CI->getNextNode());
        auto Field = [&](unsigned First) {
          Value *Dim = B.CreateZExt(CI->getArgOperand(0), B.getInt64Ty());
          Value *P = B.CreateInBoundsGEP(
              SliceTy, Slice,
              {B.getInt64(0), B.getInt32(0),
               B.CreateAdd(Dim, B.getInt64(First))});
          return B.CreateZExt(B.CreateLoad(I32, P), CI->getType());
        };
        if (Kind == 2) {
          CI->replaceAllUsesWith(Field(3));
          CI->eraseFromParent();
          continue;
        }
        Value *Base = Field(0);
        if (Kind == 1) {
          FunctionCallee Size = M.getOrInsertFunction("_Z14get_local_sizej",
                                                      CI->getFunctionType());
          cast<Function>(Size.getCallee())
              ->setCallingConv(CI->getCallingConv());
          CallInst *S = B.CreateCall(Size, CI->getArgOperand(0));
          S->setCallingConv(CI->getCallingConv());
          Base = B.CreateMul(Base, S);
        }
        SmallVector<Use *, 4> Uses(make_pointer_range(CI->uses()));
        Value *New = B.CreateAdd(CI, Base);
        for (Use *U : Uses)
          U->set(New);
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// The SPIR-V backend aborts on a 64-bit load over two floats of a by-value
// argument: such a load becomes two float loads.
class HipVulkanSplitFloatPairLoadsPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitFloatPairLoadsPass> {
  // Whether a float starts at byte Off of T.
  static bool floatAt(Type *T, uint64_t Off, const DataLayout &DL) {
    if (auto *S = dyn_cast<StructType>(T)) {
      const StructLayout *SL = DL.getStructLayout(S);
      if (Off >= SL->getSizeInBytes().getFixedValue())
        return false;
      unsigned I = SL->getElementContainingOffset(Off);
      return floatAt(S->getElementType(I),
                     Off - SL->getElementOffset(I).getFixedValue(), DL);
    }
    if (auto *A = dyn_cast<ArrayType>(T)) {
      uint64_t Size = DL.getTypeAllocSize(A->getElementType());
      return Size && Off / Size < A->getNumElements() &&
             floatAt(A->getElementType(), Off % Size, DL);
    }
    return Off == 0 && T->isFloatTy();
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    if (F.getCallingConv() != CallingConv::SPIR_KERNEL)
      return PreservedAnalyses::all();
    const DataLayout &DL = F.getDataLayout();
    SmallVector<LoadInst *, 4> Loads;
    for (Instruction &I : instructions(F)) {
      auto *L = dyn_cast<LoadInst>(&I);
      if (!L || !L->isSimple() || !L->getType()->isIntegerTy(64))
        continue;
      APInt Off(DL.getIndexTypeSizeInBits(L->getPointerOperandType()), 0);
      auto *A = dyn_cast<Argument>(
          L->getPointerOperand()->stripAndAccumulateConstantOffsets(
              DL, Off, /*AllowNonInbounds=*/true));
      if (A && A->hasByValAttr() &&
          floatAt(A->getParamByValType(), Off.getZExtValue(), DL) &&
          floatAt(A->getParamByValType(), Off.getZExtValue() + 4, DL))
        Loads.push_back(L);
    }
    for (LoadInst *L : Loads) {
      IRBuilder<> B(L);
      Value *Half[2];
      for (unsigned I = 0; I < 2; I++) {
        Value *P = B.CreateConstInBoundsGEP1_64(B.getInt8Ty(),
                                                L->getPointerOperand(), 4 * I);
        Value *V = B.CreateAlignedLoad(B.getFloatTy(), P,
                                       commonAlignment(L->getAlign(), 4 * I));
        Half[I] = B.CreateZExt(B.CreateBitCast(V, B.getInt32Ty()),
                               B.getInt64Ty());
      }
      L->replaceAllUsesWith(B.CreateOr(Half[0], B.CreateShl(Half[1], 32)));
      L->eraseFromParent();
    }
    return Loads.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
};

// Private arrays of a kernel that exceed what a driver gives each invocation
// as scratch move into one storage buffer, hidden argument
// __chip_localmem_<bytes per invocation>, that the runtime sizes for one
// dispatch. Invocation `lid` of its group `g` (`WG` invocations per group) reads
// element `i` of array k at
//   ((g * WG * Bt + off_k * WG) / sizeof(T)) + i * WG + lid
// so neighbouring invocations touch neighbouring elements.
class HipVulkanLocalMemoryPass
    : public HipRequiredPassInfoMixin<HipVulkanLocalMemoryPass> {
  // The element type of A if it is only indexed as [N x T] and accessed as T.
  static Type *indexedElementType(AllocaInst *A) {
    auto *AT = dyn_cast<ArrayType>(A->getAllocatedType());
    if (!AT || !AT->getElementType()->isSingleValueType() ||
        !(AT->getElementType()->isIntegerTy() ||
          AT->getElementType()->isFloatingPointTy()))
      return nullptr;
    Type *T = AT->getElementType();
    for (User *U : A->users()) {
      if (auto *II = dyn_cast<IntrinsicInst>(U); II && II->isLifetimeStartOrEnd())
        continue;
      auto *G = dyn_cast<GetElementPtrInst>(U);
      if (!G || G->getSourceElementType() != AT || G->getNumIndices() != 2 ||
          !isa<ConstantInt>(G->getOperand(1)) ||
          !cast<ConstantInt>(G->getOperand(1))->isZero() ||
          !G->getOperand(2)->getType()->isIntegerTy())
        return nullptr;
      for (User *GU : G->users()) {
        auto *L = dyn_cast<LoadInst>(GU);
        auto *St = dyn_cast<StoreInst>(GU);
        if (!(L && L->isSimple() && L->getType() == T) &&
            !(St && St->isSimple() && St->getPointerOperand() == G &&
              St->getValueOperand()->getType() == T))
          return nullptr;
      }
    }
    return T;
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const DataLayout &DL = M.getDataLayout();
    LLVMContext &C = M.getContext();
    bool Changed = false;
    for (Function &F : make_early_inc_range(M)) {
      if (F.getCallingConv() != CallingConv::SPIR_KERNEL || F.isDeclaration())
        continue;
      uint64_t Total = 0;
      for (Instruction &I : F.getEntryBlock())
        if (auto *A = dyn_cast<AllocaInst>(&I); A && A->isStaticAlloca())
          Total += A->getAllocationSize(DL)->getFixedValue();
      if (Total <= ChipVulkanLocalMemTriggerBytes)
        continue;
      SmallVector<std::pair<AllocaInst *, Type *>, 4> Moved;
      SmallVector<uint64_t, 4> Offsets;
      uint64_t PerThread = 0;
      for (Instruction &I : F.getEntryBlock()) {
        auto *A = dyn_cast<AllocaInst>(&I);
        if (!A || !A->isStaticAlloca() ||
            A->getAllocationSize(DL)->getFixedValue() <
                ChipVulkanLocalMemMinArrayBytes)
          continue;
        if (Type *T = indexedElementType(A)) {
          Moved.emplace_back(A, T);
          Offsets.push_back(PerThread);
          PerThread += alignTo(A->getAllocationSize(DL)->getFixedValue(), 16);
        }
      }
      if (Moved.empty() || PerThread > ChipVulkanLocalMemMaxBytes)
        continue;
      Changed = true;

      auto *PtrTy = PointerType::get(C, SPIRV_CROSSWORKGROUP_AS);
      SmallVector<Type *, 8> Params;
      for (Argument &A : F.args())
        Params.push_back(A.getType());
      Params.push_back(PtrTy);
      auto *NF = Function::Create(
          FunctionType::get(F.getReturnType(), Params, false), F.getLinkage(),
          F.getAddressSpace(), "", &M);
      NF->copyMetadata(&F, 0);
      NF->setCallingConv(F.getCallingConv());
      NF->setAttributes(F.getAttributes());
      NF->takeName(&F);
      NF->splice(NF->begin(), &F);
      for (auto [A, NA] : zip(F.args(), NF->args())) {
        A.replaceAllUsesWith(&NA);
        NA.takeName(&A);
      }
      F.replaceAllUsesWith(NF);
      F.eraseFromParent();
      Argument *Buf = NF->getArg(NF->arg_size() - 1);
      Buf->setName(Twine(ChipVulkanLocalMemPrefix) + Twine(PerThread));

      // Moved allocas keep their entry-block position until their users are
      // rewritten; the builder goes first in the block.
      IRBuilder<> B(&*NF->getEntryBlock().getFirstInsertionPt());
      auto *I32 = B.getInt32Ty(), *I64 = B.getInt64Ty();
      auto Query = [&](StringRef Name, unsigned Dim) -> Value * {
        FunctionCallee Fn =
            M.getOrInsertFunction(Name, FunctionType::get(I64, {I32}, false));
        if (auto *Decl = dyn_cast<Function>(Fn.getCallee());
            Decl && Decl->isDeclaration())
          Decl->setCallingConv(CallingConv::SPIR_FUNC);
        CallInst *Call = B.CreateCall(Fn, {B.getInt32(Dim)});
        Call->setCallingConv(CallingConv::SPIR_FUNC);
        return Call;
      };
      // Linear id of x + sx * (y + sy * z), with sizes `Size(d)`.
      auto Linear = [&](StringRef Id, StringRef Size) {
        Value *V = Query(Id, 2);
        for (int D = 1; D >= 0; --D)
          V = B.CreateAdd(Query(Id, D), B.CreateMul(Query(Size, D), V));
        return V;
      };
      Value *Lid = Linear("_Z12get_local_idj", "_Z14get_local_sizej");
      Value *Group = Linear("_Z12get_group_idj", "_Z14get_num_groupsj");
      Value *WG = B.CreateMul(
          Query("_Z14get_local_sizej", 0),
          B.CreateMul(Query("_Z14get_local_sizej", 1),
                      Query("_Z14get_local_sizej", 2)));
      Value *GroupBase = B.CreateMul(Group, WG);
      SmallVector<Value *, 4> Bases;
      for (auto [Slot, Off] : zip(Moved, Offsets)) {
        uint64_t S = DL.getTypeAllocSize(Slot.second);
        Value *Base = B.CreateAdd(
            B.CreateMul(GroupBase, B.getInt64(PerThread / S)),
            B.CreateMul(WG, B.getInt64(Off / S)));
        Bases.push_back(B.CreateAdd(Base, Lid));
      }
      for (auto [Slot, Base] : zip(Moved, Bases)) {
        auto [A, T] = Slot;
        for (User *U : make_early_inc_range(A->users())) {
          if (auto *II = dyn_cast<IntrinsicInst>(U)) {
            II->eraseFromParent();
            continue;
          }
          auto *G = cast<GetElementPtrInst>(U);
          B.SetInsertPoint(G);
          Value *Idx = B.CreateSExtOrTrunc(G->getOperand(2), I64);
          Value *NG = B.CreateGEP(T, Buf, B.CreateAdd(B.CreateMul(Idx, WG), Base));
          // Loads and stores only; the pointer changes address space.
          for (Use &GU : make_early_inc_range(G->uses()))
            GU.set(NG);
          G->eraseFromParent();
        }
        A->eraseFromParent();
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Vulkan has no program-scope storage, so static and function-local
// __device__ variables, which the host does not register, become device
// variables like registered ones: the runtime binds those it finds through
// their shadow kernels.
class HipVulkanExposeStaticGlobalsPass
    : public HipRequiredPassInfoMixin<HipVulkanExposeStaticGlobalsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    for (GlobalVariable &GV : M.globals())
      if (GV.getAddressSpace() == SPIRV_CROSSWORKGROUP_AS && !GV.isConstant() &&
          GV.hasInitializer() && !GV.hasSection() && GV.hasName() &&
          !GV.use_empty() &&
          (!GV.isExternallyInitialized() || GV.hasComdat())) {
        // An inline variable's COMDAT makes HipGlobalVariables treat it as
        // unregistered; nothing is linked after this anyway.
        GV.setComdat(nullptr);
        GV.setExternallyInitialized(true);
        GV.setUnnamedAddr(GlobalValue::UnnamedAddr::None);
        Changed = true;
      }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Private arrays become one byte array, each at its own offset; returns it.
static AllocaInst *mergeAllocas(Function &F, ArrayRef<AllocaInst *> Members,
                                const DataLayout &DL) {
  uint64_t Size = 0;
  Align MaxAlign;
  SmallVector<uint64_t, 4> Offsets;
  for (AllocaInst *A : Members) {
    Size = alignTo(Size, A->getAlign());
    Offsets.push_back(Size);
    Size += DL.getTypeAllocSize(A->getAllocatedType());
    MaxAlign = std::max(MaxAlign, A->getAlign());
  }
  IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
  auto *Merged = B.CreateAlloca(ArrayType::get(B.getInt8Ty(), Size),
                                Members[0]->getAddressSpace());
  Merged->setAlignment(MaxAlign);
  // All replacements first: the builder may sit at one of the members.
  SmallVector<Value *, 4> Parts;
  for (uint64_t Off : Offsets)
    Parts.push_back(B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Merged, Off));
  for (auto [A, Part] : zip(Members, Parts)) {
    for (User *U : make_early_inc_range(A->users()))
      if (auto *II = dyn_cast<IntrinsicInst>(U); II && II->isLifetimeStartOrEnd())
        II->eraseFromParent();
    A->replaceAllUsesWith(Part);
    A->eraseFromParent();
  }
  return Merged;
}

// A private array of pointers to private arrays, a table indexed at run time,
// has no Vulkan form: Vulkan memory cannot hold pointers. The arrays become
// one and the table holds byte offsets into it.
class HipVulkanPointerTablesPass
    : public HipRequiredPassInfoMixin<HipVulkanPointerTablesPass> {
public:
  // Collects the pointer loads and stores through V; false on other uses.
  static bool collect(Value *V, SmallVectorImpl<Instruction *> &Acc) {
    for (User *U : V->users()) {
      if (isa<GEPOperator, AddrSpaceCastOperator>(U) &&
          U->getOperand(0) == V) {
        if (!collect(U, Acc))
          return false;
      } else if (auto *L = dyn_cast<LoadInst>(U);
                 L && L->getType()->isPointerTy()) {
        Acc.push_back(L);
      } else if (auto *S = dyn_cast<StoreInst>(U);
                 S && S->getPointerOperand() == V &&
                 S->getValueOperand()->getType()->isPointerTy()) {
        Acc.push_back(S);
      } else if (auto *II = dyn_cast<IntrinsicInst>(U);
                 !II || !II->isLifetimeStartOrEnd()) {
        return false;
      }
    }
    return true;
  }
  // The array P points into through casts and GEPs, or null.
  static AllocaInst *arrayOf(Value *P) {
    while (true) {
      if (auto *A = dyn_cast<AllocaInst>(P))
        return isa<ArrayType>(A->getAllocatedType()) ? A : nullptr;
      if (auto *G = dyn_cast<GEPOperator>(P))
        P = G->getPointerOperand();
      else if (auto *C = dyn_cast<AddrSpaceCastOperator>(P))
        P = C->getPointerOperand();
      else
        return nullptr;
    }
  }
  // The byte offset of P from Base, emitted at B; P goes through casts, GEPs
  // and selects.
  static Value *offsetFrom(Value *P, Value *Base, IRBuilder<> &B,
                           const DataLayout &DL) {
    if (P == Base)
      return B.getInt64(0);
    if (auto *S = dyn_cast<SelectInst>(P))
      return B.CreateSelect(S->getCondition(),
                            offsetFrom(S->getTrueValue(), Base, B, DL),
                            offsetFrom(S->getFalseValue(), Base, B, DL));
    if (auto *G = dyn_cast<GEPOperator>(P))
      return B.CreateAdd(
          offsetFrom(G->getPointerOperand(), Base, B, DL),
          B.CreateSExtOrTrunc(emitGEPOffset(&B, DL, cast<User>(G)),
                              B.getInt64Ty()));
    return offsetFrom(cast<AddrSpaceCastOperator>(P)->getPointerOperand(), Base,
                      B, DL);
  }

private:
  // A table whose slots are each written once at a constant index before
  // any read: each read becomes a select among the stored pointers.
  static bool selectTable(AllocaInst *T, ArrayRef<Instruction *> Acc,
                          DominatorTree &DT, const DataLayout &DL) {
    unsigned N = T->getAllocatedType()->getArrayNumElements();
    SmallVector<Value *, 8> Slot(N, nullptr);
    SmallVector<StoreInst *, 8> Stores;
    for (Instruction *I : Acc)
      if (auto *S = dyn_cast<StoreInst>(I)) {
        APInt Off(64, 0);
        if (S->getPointerOperand()->stripAndAccumulateConstantOffsets(
                DL, Off, true) != T ||
            Off.getZExtValue() % 8 || Off.getZExtValue() / 8 >= N ||
            Slot[Off.getZExtValue() / 8])
          return false;
        Slot[Off.getZExtValue() / 8] = S->getValueOperand();
        Stores.push_back(S);
      }
    for (Instruction *I : Acc)
      if (auto *L = dyn_cast<LoadInst>(I))
        for (StoreInst *S : Stores)
          if (!DT.dominates(S, L))
            return false;
    for (Instruction *I : Acc) {
      auto *L = dyn_cast<LoadInst>(I);
      if (!L)
        continue;
      IRBuilder<> B(L);
      Value *Idx =
          B.CreateLShr(offsetFrom(L->getPointerOperand(), T, B, DL), 3);
      Value *V = PoisonValue::get(L->getType());
      for (unsigned K = N; K-- > 0;)
        if (Slot[K])
          V = B.CreateSelect(B.CreateICmpEQ(Idx, B.getInt64(K)),
                             B.CreatePointerBitCastOrAddrSpaceCast(
                                 Slot[K], L->getType()),
                             V);
      L->replaceAllUsesWith(V);
    }
    for (Instruction *I : Acc)
      I->eraseFromParent();
    // Only address computations and lifetime markers are left.
    SmallVector<Instruction *, 8> Dead, Work{T};
    while (!Work.empty())
      for (User *U : Work.pop_back_val()->users()) {
        Dead.push_back(cast<Instruction>(U));
        Work.push_back(cast<Instruction>(U));
      }
    for (Instruction *I : reverse(Dead))
      I->eraseFromParent();
    T->eraseFromParent();
    return true;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    const DataLayout &DL = F.getDataLayout();
    SmallVector<WeakVH, 4> Tables;
    for (Instruction &I : instructions(F))
      if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        auto *AT = dyn_cast<ArrayType>(AI->getAllocatedType());
        if (AT && AT->getElementType()->isPointerTy() &&
            DL.getTypeAllocSize(AT->getElementType()) == 8)
          Tables.push_back(AI);
      }
    bool Changed = false;
    for (WeakVH &VH : Tables) {
      // Null once merged into another table's arrays.
      auto *T = cast_or_null<AllocaInst>(VH);
      if (!T)
        continue;
      SmallVector<Instruction *, 8> Acc;
      SmallSetVector<AllocaInst *, 4> Arrays;
      if (!collect(T, Acc))
        continue;
      if (!all_of(Acc, [&](Instruction *I) {
            auto *S = dyn_cast<StoreInst>(I);
            AllocaInst *A = S ? arrayOf(S->getValueOperand()) : T;
            if (A && A != T)
              Arrays.insert(A);
            return A && (A != T || !S);
          }) || Arrays.empty()) {
        Changed |= selectTable(T, Acc, AM.getResult<DominatorTreeAnalysis>(F),
                               DL);
        continue;
      }
      AllocaInst *M = Arrays.size() == 1
                          ? Arrays[0]
                          : mergeAllocas(F, Arrays.getArrayRef(), DL);
      for (Instruction *I : Acc) {
        IRBuilder<> B(I);
        if (auto *S = dyn_cast<StoreInst>(I)) {
          B.CreateAlignedStore(offsetFrom(S->getValueOperand(), M, B, DL),
                               S->getPointerOperand(), S->getAlign(),
                               S->isVolatile());
        } else {
          auto *L = cast<LoadInst>(I);
          Value *Off = B.CreateAlignedLoad(B.getInt64Ty(),
                                           L->getPointerOperand(),
                                           L->getAlign(), L->isVolatile());
          L->replaceAllUsesWith(B.CreatePointerBitCastOrAddrSpaceCast(
              B.CreateGEP(B.getInt8Ty(), M, Off), L->getType()));
        }
        I->eraseFromParent();
      }
      IRBuilder<> B(T);
      auto *NT = B.CreateAlloca(
          ArrayType::get(B.getInt64Ty(),
                         T->getAllocatedType()->getArrayNumElements()),
          T->getAddressSpace());
      NT->setAlignment(T->getAlign());
      NT->takeName(T);
      T->replaceAllUsesWith(NT);
      T->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A shared pointer slot (`__shared__ int *row;`) whose stored values all derive
// from one kernel argument, or from shared arrays, becomes a byte offset: Vulkan
// memory cannot hold pointers. Several arrays become one, as in the tables.
class HipVulkanSharedPointerSlotsPass
    : public HipRequiredPassInfoMixin<HipVulkanSharedPointerSlotsPass> {
  // The arguments and shared arrays P derives from; false if any other.
  static bool bases(Value *P, SmallSetVector<Value *, 4> &Acc) {
    if (isa<Argument>(P)) {
      Acc.insert(P);
      return true;
    }
    if (auto *GV = dyn_cast<GlobalVariable>(P)) {
      if (GV->getAddressSpace() != SPIRV_WORKGROUP_AS || GV->isDeclaration() ||
          GV->getValueType()->isPointerTy())
        return false;
      Acc.insert(GV);
      return true;
    }
    if (auto *S = dyn_cast<SelectInst>(P))
      return bases(S->getTrueValue(), Acc) && bases(S->getFalseValue(), Acc);
    if (isa<GEPOperator, AddrSpaceCastOperator>(P))
      return bases(cast<Operator>(P)->getOperand(0), Acc);
    return false;
  }
  static GlobalVariable *mergeGlobals(ArrayRef<Value *> Members,
                                      const DataLayout &DL) {
    uint64_t Size = 0;
    Align MaxAlign;
    SmallVector<uint64_t, 4> Offsets;
    for (Value *V : Members) {
      auto *GV = cast<GlobalVariable>(V);
      Align A = GV->getAlign().value_or(DL.getABITypeAlign(GV->getValueType()));
      Size = alignTo(Size, A);
      Offsets.push_back(Size);
      Size += DL.getTypeAllocSize(GV->getValueType());
      MaxAlign = std::max(MaxAlign, A);
    }
    Module &M = *cast<GlobalVariable>(Members[0])->getParent();
    auto *Ty = ArrayType::get(Type::getInt8Ty(M.getContext()), Size);
    auto *Merged = new GlobalVariable(
        M, Ty, false, GlobalValue::InternalLinkage, PoisonValue::get(Ty),
        "chip.merged.shared", nullptr, GlobalValue::NotThreadLocal,
        SPIRV_WORKGROUP_AS);
    Merged->setAlignment(MaxAlign);
    for (auto [V, Off] : zip(Members, Offsets)) {
      V->replaceAllUsesWith(ConstantExpr::getInBoundsGetElementPtr(
          Type::getInt8Ty(M.getContext()), Merged,
          ConstantInt::get(Type::getInt64Ty(M.getContext()), Off)));
      cast<GlobalVariable>(V)->eraseFromParent();
    }
    return Merged;
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const DataLayout &DL = M.getDataLayout();
    Type *I64 = Type::getInt64Ty(M.getContext());
    bool Changed = false;
    auto IsSlot = [](const GlobalVariable &GV) {
      Type *T = GV.getValueType();
      if (auto *AT = dyn_cast<ArrayType>(T))
        T = AT->getElementType();
      return GV.getAddressSpace() == SPIRV_WORKGROUP_AS &&
             !GV.isDeclaration() && T->isPointerTy();
    };
    // Merging arrays erases globals, so none is visited while M.globals() moves.
    SmallVector<WeakVH, 8> Slots;
    for (GlobalVariable &GV : M.globals())
      if (IsSlot(GV))
        Slots.push_back(&GV);
    for (WeakVH &VH : Slots) {
      auto *GVP = cast_or_null<GlobalVariable>(VH);
      if (!GVP)
        continue;
      GlobalVariable &GV = *GVP;
      auto *AT = dyn_cast<ArrayType>(GV.getValueType());
      SmallVector<Instruction *, 8> Acc;
      SmallSetVector<Value *, 4> Bases;
      if (!HipVulkanPointerTablesPass::collect(&GV, Acc) ||
          !all_of(Acc, [&](Instruction *I) {
            if (!(isa<LoadInst>(I) ? cast<LoadInst>(I)->isSimple()
                                   : cast<StoreInst>(I)->isSimple()))
              return false;
            auto *S = dyn_cast<StoreInst>(I);
            return !S || bases(S->getValueOperand(), Bases);
          }) ||
          Bases.empty())
        continue;
      Value *Base = Bases[0];
      if (Bases.size() > 1) {
        if (!all_of(Bases, [](Value *V) { return isa<GlobalVariable>(V); }))
          continue;
        Base = mergeGlobals(Bases.getArrayRef(), DL);
      } else if (auto *A = dyn_cast<Argument>(Base)) {
        // A kernel argument is only visible in its own function.
        if (A->getParent()->getCallingConv() != CallingConv::SPIR_KERNEL ||
            !all_of(Acc, [&](Instruction *I) {
              return I->getFunction() == A->getParent();
            }))
          continue;
      }
      for (Instruction *I : Acc) {
        IRBuilder<> B(I);
        if (auto *S = dyn_cast<StoreInst>(I)) {
          B.CreateAlignedStore(
              HipVulkanPointerTablesPass::offsetFrom(S->getValueOperand(),
                                                     Base, B, DL),
              S->getPointerOperand(), S->getAlign(), S->isVolatile());
        } else {
          auto *L = cast<LoadInst>(I);
          Value *Off = B.CreateAlignedLoad(I64, L->getPointerOperand(),
                                           L->getAlign(), L->isVolatile());
          L->replaceAllUsesWith(B.CreatePointerBitCastOrAddrSpaceCast(
              B.CreateGEP(B.getInt8Ty(), Base, Off), L->getType()));
        }
        I->eraseFromParent();
      }
      Type *NewTy = AT ? ArrayType::get(I64, AT->getNumElements()) : I64;
      auto *NewGV = new GlobalVariable(
          M, NewTy, false, GV.getLinkage(), PoisonValue::get(NewTy), "", &GV,
          GlobalValue::NotThreadLocal, SPIRV_WORKGROUP_AS);
      NewGV->setAlignment(GV.getAlign().value_or(Align(8)));
      NewGV->takeName(&GV);
      GV.replaceAllUsesWith(NewGV);
      GV.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Vulkan cannot reinterpret an array or index it by bytes: a shared or private
// array accessed only as some type T becomes an array of T, each access
// indexing it by its byte offset (a char buffer used as unsigned short, say).
class HipVulkanRetypeArraysPass
    : public HipRequiredPassInfoMixin<HipVulkanRetypeArraysPass> {
  static unsigned pointerIndex(Instruction *I) {
    return isa<StoreInst>(I) ? StoreInst::getPointerOperandIndex() : 0;
  }
  static Type *accessType(Instruction *I) {
    if (auto *CX = dyn_cast<AtomicCmpXchgInst>(I))
      return CX->getNewValOperand()->getType();
    return isa<AtomicRMWInst>(I) ? I->getType() : getLoadStoreType(I);
  }
  // Collects the accesses through V and its lifetime markers, and the pointers
  // derived from it in Derived; false if it has other uses.
  static bool collect(Value *V, SmallVectorImpl<Instruction *> &Accesses,
                      SmallVectorImpl<Instruction *> &Markers,
                      SetVector<Value *> &Derived) {
    if (auto *C = dyn_cast<Constant>(V))
      C->removeDeadConstantUsers();
    for (Use &U : V->uses()) {
      User *Usr = U.getUser();
      if (auto *I = dyn_cast<Instruction>(Usr); I && isInstructionTriviallyDead(I))
        continue;
      if (isa<PHINode>(Usr) ||
          (isa<SelectInst>(Usr) && U.getOperandNo() != 0) ||
          (isa<GEPOperator, AddrSpaceCastOperator>(Usr) &&
           U.getOperandNo() == 0)) {
        if (Derived.insert(Usr) && !collect(Usr, Accesses, Markers, Derived))
          return false;
      } else if (isa<ICmpInst>(Usr)) {
        Derived.insert(Usr); // Compared as byte offsets.
      } else if (isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst>(
                     Usr) &&
                 U.getOperandNo() == pointerIndex(cast<Instruction>(Usr))) {
        Accesses.push_back(cast<Instruction>(Usr));
      } else if (auto *II = dyn_cast<IntrinsicInst>(Usr);
                 II && II->isLifetimeStartOrEnd()) {
        Markers.push_back(II);
      } else {
        return false;
      }
    }
    return true;
  }
  // As collect, and also false if a phi, select or compare takes a pointer
  // that does not come from Obj.
  static bool collectAll(Value *Obj, SmallVectorImpl<Instruction *> &Accesses,
                         SmallVectorImpl<Instruction *> &Markers,
                         SetVector<Value *> &Derived) {
    if (!collect(Obj, Accesses, Markers, Derived))
      return false;
    for (Value *D : Derived)
      if (isa<PHINode, SelectInst, ICmpInst>(D))
        for (Value *W : cast<User>(D)->operands())
          if (W->getType()->isPointerTy() && W != Obj &&
              !isa<PoisonValue, UndefValue, ConstantPointerNull>(W) &&
              !Derived.count(W))
            return false;
    return true;
  }
  static constexpr int64_t NullBias = int64_t(1) << 62;
  // The byte offset of P from Obj, emitted next to P's definitions.
  static Value *byteOffset(Value *P, Value *Obj, const DataLayout &DL,
                           DenseMap<Value *, Value *> &Memo) {
    Type *I64 = Type::getInt64Ty(Obj->getContext());
    if (P == Obj || isa<PoisonValue, UndefValue>(P))
      return ConstantInt::get(I64, 0);
    // Null is far below Obj, out of reach of any offset into it.
    if (isa<ConstantPointerNull>(P))
      return ConstantInt::getSigned(I64, -NullBias);
    if (Value *O = Memo.lookup(P))
      return O;
    if (auto *Phi = dyn_cast<PHINode>(P)) {
      auto *O = PHINode::Create(I64, Phi->getNumIncomingValues(), "",
                                Phi->getIterator());
      Memo[P] = O;
      for (auto [V, BB] : zip(Phi->incoming_values(), Phi->blocks()))
        O->addIncoming(byteOffset(V, Obj, DL, Memo), BB);
      return O;
    }
    // Constant pointers fold to constant offsets.
    IRBuilder<> B(P->getContext());
    if (auto *I = dyn_cast<Instruction>(P))
      B.SetInsertPoint(I);
    if (auto *Sel = dyn_cast<SelectInst>(P))
      return Memo[P] = B.CreateSelect(
                 Sel->getCondition(),
                 byteOffset(Sel->getTrueValue(), Obj, DL, Memo),
                 byteOffset(Sel->getFalseValue(), Obj, DL, Memo));
    Value *Base = byteOffset(cast<Operator>(P)->getOperand(0), Obj, DL, Memo);
    auto *G = dyn_cast<GEPOperator>(P);
    if (!G)
      return Memo[P] = Base;
    APInt C(64, 0);
    Value *O = G->accumulateConstantOffset(DL, C)
                   ? ConstantInt::get(I64, C.getSExtValue())
                   : emitGEPOffset(&B, DL, cast<User>(G));
    return Memo[P] = B.CreateAdd(Base, B.CreateSExtOrTrunc(O, I64));
  }
  // The element type for Is: their narrowest type or a wider atomic's, if the
  // others are plain loads and stores of a whole number or a part of it.
  static Type *uniformType(ArrayRef<Instruction *> Is, uint64_t Total,
                           const DataLayout &DL, Type *PtrAs = nullptr) {
    // PtrAs: the type pointer loads and stores are about to be moved as.
    auto TypeOf = [&](Instruction *I) {
      Type *A = accessType(I);
      auto *L = dyn_cast<LoadInst>(I);
      auto *S = dyn_cast<StoreInst>(I);
      bool Simple = L ? L->isSimple() : S && S->isSimple();
      return PtrAs && A->isPointerTy() && Simple ? PtrAs : A;
    };
    // The smallest access type; of equal ones an atomic's, which cannot change.
    Type *T = TypeOf(Is[0]);
    for (Instruction *I : Is) {
      TypeSize S = DL.getTypeAllocSize(TypeOf(I));
      if (S < DL.getTypeAllocSize(T) ||
          (S == DL.getTypeAllocSize(T) && !isa<LoadInst, StoreInst>(I)))
        T = TypeOf(I);
    }
    // An atomic cannot be split: a wider one sets the type, and the narrower
    // accesses take a part of an element.
    for (Instruction *I : Is)
      if (!isa<LoadInst, StoreInst>(I) &&
          DL.getTypeAllocSize(TypeOf(I)) > DL.getTypeAllocSize(T))
        T = TypeOf(I);
    uint64_t Size = DL.getTypeAllocSize(T);
    if (!isPowerOf2_64(Size) || Total % Size || T->isAggregateType())
      return nullptr;
    for (Instruction *I : Is) {
      Type *A = TypeOf(I);
      // Not the alloc size, which pads <6 x i32> to 32 bytes.
      uint64_t ASize = DL.getTypeStoreSize(A);
      // The index drops the offset's low bits: each must be aligned to T, or
      // to itself inside an element. A packed member's align 1 says less than
      // its offset does.
      if (isa<LoadInst, StoreInst>(I) &&
          std::max(getLoadStoreAlignment(I),
                   getKnownAlignment(getLoadStorePointerOperand(I), DL))
                  .value() < std::min(Size, ASize))
        return nullptr;
      auto *L = dyn_cast<LoadInst>(I);
      auto *S = dyn_cast<StoreInst>(I);
      // A part of an element moves by atomics, which cannot be volatile.
      if (A != T && (!(L ? !L->isAtomic() : S && !S->isAtomic()) ||
                     (ASize < Size && (L ? L->isVolatile() : S->isVolatile())) ||
                     A->isAggregateType() ||
                     A->isPtrOrPtrVectorTy() || T->isPtrOrPtrVectorTy() ||
                     (ASize < Size ? !T->isIntegerTy() || A->isVectorTy() ||
                                         !isPowerOf2_64(ASize)
                                   : ASize % Size != 0) ||
                     DL.getTypeSizeInBits(A) != ASize * 8 ||
                     DL.getTypeSizeInBits(T) != Size * 8))
        return nullptr;
    }
    return T;
  }
  // Points the accesses Is of Obj at NewObj, an array of their type T.
  static void rewrite(Value *Obj, Value *NewObj, ArrayType *ArrTy,
                      ArrayRef<Instruction *> Is, const DataLayout &DL,
                      DenseMap<Value *, Value *> &Memo) {
    Type *T = ArrTy->getElementType();
    uint64_t Size = DL.getTypeAllocSize(T);
    for (Instruction *I : Is) {
      Value *Off = byteOffset(I->getOperand(pointerIndex(I)), Obj, DL, Memo);
      IRBuilder<> B(I);
      Value *Idx = B.CreateLShr(Off, Log2_64(Size));
      auto Elt = [&](unsigned K) {
        return B.CreateInBoundsGEP(
            ArrTy, NewObj, {B.getInt64(0), B.CreateAdd(Idx, B.getInt64(K))});
      };
      Type *A = accessType(I);
      if (A == T) {
        I->setOperand(pointerIndex(I), Elt(0));
        continue;
      }
      // A part of an element: a load shifts it out, a store clears and sets it
      // with atomics, which leave the writers of its neighbours alone.
      if (uint64_t ASize = DL.getTypeAllocSize(A); ASize < Size) {
        Type *PartTy = B.getIntNTy(ASize * 8);
        Value *Sh = B.CreateShl(
            B.CreateAnd(B.CreateZExtOrTrunc(Off, T), Size - 1), 3);
        if (auto *Ld = dyn_cast<LoadInst>(I)) {
          Value *W = B.CreateAlignedLoad(T, Elt(0), Align(Size));
          Ld->replaceAllUsesWith(B.CreateBitCast(
              B.CreateTrunc(B.CreateLShr(W, Sh), PartTy), A));
        } else {
          Value *V = B.CreateBitCast(cast<StoreInst>(I)->getValueOperand(),
                                     PartTy);
          Value *Mask = B.CreateShl(
              ConstantInt::get(T, maskTrailingOnes<uint64_t>(ASize * 8)), Sh);
          SyncScope::ID WG =
              I->getContext().getOrInsertSyncScopeID("workgroup");
          Value *P = Elt(0);
          B.CreateAtomicRMW(AtomicRMWInst::And, P, B.CreateNot(Mask),
                            Align(Size), AtomicOrdering::Monotonic, WG);
          B.CreateAtomicRMW(AtomicRMWInst::Or, P,
                            B.CreateShl(B.CreateZExt(V, T), Sh), Align(Size),
                            AtomicOrdering::Monotonic, WG);
        }
        I->eraseFromParent();
        continue;
      }
      unsigned N = DL.getTypeAllocSize(A) / Size;
      // A wider vector whose lanes tile T (L of them, a shader vector): each
      // element moves as L lanes, so no integer is wider than T.
      auto *VT = dyn_cast<FixedVectorType>(A);
      Type *LaneTy = VT ? VT->getElementType() : nullptr;
      uint64_t LaneSize = LaneTy ? DL.getTypeAllocSize(LaneTy) : 0;
      unsigned L = LaneSize ? Size / LaneSize : 0;
      if (L && L <= 4 && Size % LaneSize == 0 &&
          DL.getTypeSizeInBits(LaneTy) == LaneSize * 8) {
        Type *PartTy = L == 1 ? LaneTy : FixedVectorType::get(LaneTy, L);
        if (auto *St = dyn_cast<StoreInst>(I)) {
          for (unsigned K = 0; K < N; ++K) {
            Value *Part = PoisonValue::get(PartTy);
            for (unsigned J = 0; J < L; ++J) {
              Value *Lane =
                  B.CreateExtractElement(St->getValueOperand(), K * L + J);
              Part = L == 1 ? Lane : B.CreateInsertElement(Part, Lane, J);
            }
            B.CreateAlignedStore(B.CreateBitCast(Part, T), Elt(K),
                                 commonAlignment(St->getAlign(), K * Size),
                                 St->isVolatile());
          }
        } else {
          auto *Ld = cast<LoadInst>(I);
          Value *V = PoisonValue::get(VT);
          for (unsigned K = 0; K < N; ++K) {
            Value *Part = B.CreateBitCast(
                B.CreateAlignedLoad(T, Elt(K),
                                    commonAlignment(Ld->getAlign(), K * Size),
                                    Ld->isVolatile()),
                PartTy);
            for (unsigned J = 0; J < L; ++J)
              V = B.CreateInsertElement(
                  V, L == 1 ? Part : B.CreateExtractElement(Part, J), K * L + J);
          }
          Ld->replaceAllUsesWith(V);
        }
        I->eraseFromParent();
        continue;
      }
      // A vector whose lanes are M whole elements of T: each lane moves as an
      // integer of its own width, so none is wider than 64 bits.
      unsigned M = LaneSize > Size && LaneSize % Size == 0 ? LaneSize / Size : 0;
      if (M && LaneSize <= 8 && DL.getTypeSizeInBits(LaneTy) == LaneSize * 8) {
        Type *LaneInt = B.getIntNTy(LaneSize * 8), *EltInt = B.getIntNTy(Size * 8);
        unsigned NL = VT->getNumElements();
        if (auto *St = dyn_cast<StoreInst>(I)) {
          for (unsigned J = 0; J < NL; ++J) {
            Value *Lane = B.CreateBitCast(
                B.CreateExtractElement(St->getValueOperand(), J), LaneInt);
            for (unsigned K = 0; K < M; ++K)
              B.CreateAlignedStore(
                  B.CreateBitCast(
                      B.CreateTrunc(B.CreateLShr(Lane, K * Size * 8), EltInt),
                      T),
                  Elt(J * M + K),
                  commonAlignment(St->getAlign(), (J * M + K) * Size));
          }
        } else {
          auto *Ld = cast<LoadInst>(I);
          Value *V = PoisonValue::get(VT);
          for (unsigned J = 0; J < NL; ++J) {
            Value *Lane = ConstantInt::get(LaneInt, 0);
            for (unsigned K = 0; K < M; ++K) {
              Value *E = B.CreateAlignedLoad(
                  T, Elt(J * M + K),
                  commonAlignment(Ld->getAlign(), (J * M + K) * Size));
              Lane = B.CreateOr(
                  Lane, B.CreateShl(B.CreateZExt(B.CreateBitCast(E, EltInt),
                                                 LaneInt),
                                    K * Size * 8));
            }
            V = B.CreateInsertElement(V, B.CreateBitCast(Lane, LaneTy), J);
          }
          Ld->replaceAllUsesWith(V);
        }
        I->eraseFromParent();
        continue;
      }
      // Other wider accesses: one per element, through an integer of its width.
      // WORKAROUND(CHIP-SPV/chipStar#1742, no upstream report): GlobalISel
      // asserts on a scalar to vector bitcast wider than a shader vector.
      // Remove the integer detour when CanaryVulkanBitcastFewerElements fires.
      Type *WideTy = B.getIntNTy(N * Size * 8), *EltTy = B.getIntNTy(Size * 8);
      if (auto *St = dyn_cast<StoreInst>(I)) {
        Value *V = B.CreateBitCast(St->getValueOperand(), WideTy);
        for (unsigned K = 0; K < N; ++K)
          B.CreateAlignedStore(
              B.CreateBitCast(
                  B.CreateTrunc(B.CreateLShr(V, K * Size * 8), EltTy), T),
              Elt(K), commonAlignment(St->getAlign(), K * Size),
              St->isVolatile());
      } else {
        auto *Ld = cast<LoadInst>(I);
        Value *V = ConstantInt::get(WideTy, 0);
        for (unsigned K = 0; K < N; ++K) {
          Value *E = B.CreateAlignedLoad(
              T, Elt(K), commonAlignment(Ld->getAlign(), K * Size),
              Ld->isVolatile());
          V = B.CreateOr(V, B.CreateShl(B.CreateZExt(B.CreateBitCast(E, EltTy),
                                                     WideTy),
                                        K * Size * 8));
        }
        Ld->replaceAllUsesWith(B.CreateBitCast(V, A));
      }
      I->eraseFromParent();
    }
  }

  // Private arrays a pointer chooses between at run time become one byte
  // array, each at its own offset, so that the choice is between offsets.
  static bool mergeChosenAllocas(Function &F, const DataLayout &DL) {
    DenseMap<AllocaInst *, AllocaInst *> Parent;
    std::function<AllocaInst *(AllocaInst *)> Find = [&](AllocaInst *A) {
      AllocaInst *P = Parent.lookup(A);
      return !P || P == A ? A : Parent[A] = Find(P);
    };
    for (Instruction &I : instructions(F)) {
      if (!isa<PHINode, SelectInst>(I) || !I.getType()->isPointerTy())
        continue;
      AllocaInst *First = nullptr;
      for (Value *V : isa<PHINode>(I) ? I.operands() : drop_begin(I.operands()))
        if (auto *AI = dyn_cast<AllocaInst>(getUnderlyingObject(V));
            AI && isa<ArrayType>(AI->getAllocatedType())) {
          Parent.try_emplace(AI, AI);
          if (First && Find(First) != Find(AI))
            Parent[Find(AI)] = Find(First);
          First = First ? First : AI;
        }
    }
    MapVector<AllocaInst *, SmallVector<AllocaInst *, 4>> Groups;
    for (auto &[A, P] : Parent)
      Groups[Find(A)].push_back(A);
    bool Changed = false;
    for (auto &[Root, Members] : Groups) {
      if (Members.size() < 2)
        continue;
      mergeAllocas(F, Members, DL);
      Changed = true;
    }
    return Changed;
  }

  // The derived pointers are now used only among themselves.
  // Compares pointers into Obj by their byte offsets.
  static void rewriteCompares(Value *Obj, SetVector<Value *> &Derived,
                              const DataLayout &DL,
                              DenseMap<Value *, Value *> &Memo) {
    for (Value *D : Derived)
      if (auto *Cmp = dyn_cast<ICmpInst>(D)) {
        Value *L = byteOffset(Cmp->getOperand(0), Obj, DL, Memo);
        Value *R = byteOffset(Cmp->getOperand(1), Obj, DL, Memo);
        // Biased so that null orders first, unsigned too.
        IRBuilder<> B(Cmp);
        L = B.CreateAdd(L, B.getInt64(NullBias));
        R = B.CreateAdd(R, B.getInt64(NullBias));
        Cmp->replaceAllUsesWith(
            new ICmpInst(Cmp->getIterator(), Cmp->getPredicate(), L, R));
      }
  }
  static void eraseDerived(SetVector<Value *> &Derived) {
    SmallVector<Instruction *, 8> Dead;
    for (Value *D : Derived)
      if (auto *I = dyn_cast<Instruction>(D)) {
        I->replaceAllUsesWith(PoisonValue::get(I->getType()));
        Dead.push_back(I);
      }
    for (Instruction *I : Dead)
      I->eraseFromParent();
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    const DataLayout &DL = M.getDataLayout();
    bool Changed = false;
    for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
      Type *VT = GV.getValueType();
      // A struct wrapping an array of numbers is that array (rocPRIM).
      auto Unwrap = [](Type *T) {
        auto *AT = dyn_cast<ArrayType>(T);
        if (!AT)
          return isa<StructType>(T);
        Type *E = AT;
        while (auto *A = dyn_cast<ArrayType>(E))
          E = A->getElementType();
        return E->isIntOrIntVectorTy() || E->isFPOrFPVectorTy();
      };
      for (auto *ST = dyn_cast<StructType>(VT);
           ST && ST->getNumElements() == 1 && Unwrap(ST->getElementType(0)) &&
           !ST->getElementType(0)->isEmptyTy();
           ST = dyn_cast<StructType>(VT))
        VT = ST->getElementType(0);
      // Any other struct of numbers is retyped by its accesses, as an array.
      std::function<bool(Type *)> Numbers = [&](Type *T) {
        if (isa<StructType, ArrayType>(T))
          return !T->isEmptyTy() && all_of(T->subtypes(), Numbers);
        return T->isIntOrIntVectorTy() || T->isFPOrFPVectorTy();
      };
      bool Agg = isa<ArrayType>(VT) || (isa<StructType>(VT) && Numbers(VT));
      if (GV.getAddressSpace() != SPIRV_WORKGROUP_AS || GV.isDeclaration() ||
          !(Agg || VT->isIntOrIntVectorTy() || VT->isFPOrFPVectorTy()))
        continue;
      SmallVector<Instruction *, 8> Accesses, Markers;
      SetVector<Value *> Derived;
      if (!collectAll(&GV, Accesses, Markers, Derived) || Accesses.empty())
        continue;
      // A scalar accessed only as its own type needs nothing.
      if (!Agg &&
          all_of(Accesses, [&](Instruction *I) { return accessType(I) == VT; }))
        continue;
      // Each function gets its own array: the kernels of a module may use
      // their dynamic shared memory as different types.
      MapVector<Function *, SmallVector<Instruction *, 4>> ByFunction;
      for (Instruction *I : Accesses)
        ByFunction[I->getFunction()].push_back(I);
      uint64_t Total = DL.getTypeAllocSize(GV.getValueType());
      if (!all_of(make_second_range(ByFunction), [&](auto &Is) {
            return uniformType(Is, Total, DL);
          }))
        continue;
      DenseMap<Value *, Value *> Memo;
      for (auto &[F, Is] : ByFunction) {
        Type *T = uniformType(Is, Total, DL);
        auto *ArrTy = ArrayType::get(T, Total / DL.getTypeAllocSize(T));
        // A scalar stays one: its accesses' zero index folds to it.
        Type *NewTy = Agg || ArrTy->getNumElements() != 1
                          ? ArrTy
                          : T;
        auto *NewGV = new GlobalVariable(
            M, NewTy, false, GlobalValue::InternalLinkage,
            PoisonValue::get(NewTy), GV.getName() + "." + F->getName(), &GV,
            GlobalValue::NotThreadLocal, SPIRV_WORKGROUP_AS);
        NewGV->setAlignment(
            std::max(GV.getPointerAlignment(DL), DL.getABITypeAlign(T)));
        rewrite(&GV, NewGV, ArrTy, Is, DL, Memo);
      }
      rewriteCompares(&GV, Derived, DL, Memo);
      eraseDerived(Derived);
      // Only dead address computations still use it.
      GV.replaceAllUsesWith(PoisonValue::get(GV.getType()));
      GV.eraseFromParent();
      Changed = true;
    }
    for (Function &F : M) {
      Changed |= mergeChosenAllocas(F, DL);
      SmallVector<AllocaInst *, 8> Allocas;
      for (Instruction &I : instructions(F)) {
        auto *AI = dyn_cast<AllocaInst>(&I);
        if (!AI)
          continue;
        // A scalar indexed at run time becomes a byte array: the backend drops
        // the index of a pointer into a scalar.
        Type *Ty = AI->getAllocatedType();
        if ((Ty->isIntegerTy() || Ty->isFloatingPointTy()) &&
            !AI->isArrayAllocation() &&
            any_of(AI->users(), [](User *U) {
              auto *G = dyn_cast<GetElementPtrInst>(U);
              return G && !G->hasAllConstantIndices();
            })) {
          AI->setAllocatedType(ArrayType::get(Type::getInt8Ty(F.getContext()),
                                              DL.getTypeAllocSize(Ty)));
          Changed = true;
        }
        if (isa<ArrayType, StructType>(AI->getAllocatedType()))
          Allocas.push_back(AI);
      }
      for (AllocaInst *AI : Allocas) {
        SmallVector<Instruction *, 8> Accesses, Markers;
        SetVector<Value *> Derived;
        if (!collectAll(AI, Accesses, Markers, Derived) || Accesses.empty())
          continue;
        // Pointers indexed at run time move as integers, so that the array can
        // be retyped (#2618).
        Type *I64 = Type::getInt64Ty(M.getContext());
        bool Indexed = any_of(Accesses, [&](Instruction *I) {
          return isa<LoadInst, StoreInst>(I) &&
                 getLoadStoreType(I)->isPointerTy() &&
                 getLoadStorePointerOperand(I)
                         ->stripInBoundsConstantOffsets() != AI;
        });
        uint64_t Total = DL.getTypeAllocSize(AI->getAllocatedType());
        Type *T =
            uniformType(Accesses, Total, DL, Indexed ? I64 : nullptr);
        // So do pointers only written among narrower values.
        if (!T && !Indexed && none_of(Accesses, [](Instruction *I) {
              return isa<LoadInst>(I) && I->getType()->isPointerTy();
            }) &&
            (T = uniformType(Accesses, Total, DL, I64)))
          Indexed = true;
        // Private memory has no atomics to take a part of an element with.
        if (!T || any_of(Accesses, [&](Instruction *I) {
              return DL.getTypeAllocSize(accessType(I)) <
                     DL.getTypeAllocSize(T);
            }))
          continue;
        // WORKAROUND(CHIP-SPV/chipStar#2618, no Mesa report): ANV on Xe2 mixes
        // lanes on 64-bit private accesses; move them as two 32-bit halves.
        if ((T->isIntegerTy(64) || T->isDoubleTy()) &&
            all_of(Accesses, [](Instruction *I) {
              auto *L = dyn_cast<LoadInst>(I);
              auto *S = dyn_cast<StoreInst>(I);
              return L ? L->isSimple() : S && S->isSimple();
            }))
          T = Type::getInt32Ty(M.getContext());
        for (Instruction *&I : Accesses) {
          if (!Indexed)
            break;
          IRBuilder<> B(I);
          if (auto *L = dyn_cast<LoadInst>(I);
              L && L->isSimple() && L->getType()->isPointerTy()) {
            auto *N = B.CreateAlignedLoad(I64, L->getPointerOperand(),
                                          L->getAlign());
            L->replaceAllUsesWith(B.CreateIntToPtr(N, L->getType()));
            L->eraseFromParent();
            I = N;
          } else if (auto *S = dyn_cast<StoreInst>(I);
                     S && S->isSimple() &&
                     S->getValueOperand()->getType()->isPointerTy()) {
            auto *N = B.CreateAlignedStore(
                B.CreatePtrToInt(S->getValueOperand(), I64),
                S->getPointerOperand(), S->getAlign());
            S->eraseFromParent();
            I = N;
          }
        }
        auto *ArrTy = ArrayType::get(T, Total / DL.getTypeAllocSize(T));
        auto *NewAI = new AllocaInst(ArrTy, AI->getAddressSpace(), "",
                                     AI->getIterator());
        NewAI->setAlignment(std::max(AI->getAlign(), DL.getABITypeAlign(T)));
        NewAI->takeName(AI);
        DenseMap<Value *, Value *> Memo;
        rewrite(AI, NewAI, ArrTy, Accesses, DL, Memo);
        rewriteCompares(AI, Derived, DL, Memo);
        eraseDerived(Derived);
        for (Instruction *Marker : Markers)
          Marker->eraseFromParent();
        AI->replaceAllUsesWith(PoisonValue::get(AI->getType()));
        AI->eraseFromParent();
        Changed = true;
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A global pointer chosen at run time among buffer arguments (a basis matrix
// picked by a switch, say) has no Vulkan form: each buffer is its own binding.
// It becomes an argument number and a byte offset, and every access through
// it branches on the number.
class HipVulkanSplitBufferChoicesPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitBufferChoicesPass> {
  // Adds the arguments V derives from to Args; false if it derives from
  // anything but arguments, null and poison through GEPs, phis and selects.
  static bool leaves(Value *V, SmallSetVector<Argument *, 4> &Args,
                     SmallPtrSetImpl<Value *> &Seen) {
    if (!Seen.insert(V).second)
      return true;
    if (auto *A = dyn_cast<Argument>(V))
      return Args.insert(A), true;
    if (isa<ConstantPointerNull, PoisonValue, UndefValue>(V))
      return true;
    if (auto *G = dyn_cast<GEPOperator>(V))
      return leaves(G->getPointerOperand(), Args, Seen);
    if (auto *Sel = dyn_cast<SelectInst>(V))
      return leaves(Sel->getTrueValue(), Args, Seen) &&
             leaves(Sel->getFalseValue(), Args, Seen);
    if (auto *Phi = dyn_cast<PHINode>(V))
      return all_of(Phi->incoming_values(),
                    [&](Value *In) { return leaves(In, Args, Seen); });
    return false;
  }

  struct Rewriter {
    ArrayRef<Argument *> Args;
    const DataLayout &DL;
    DenseMap<Value *, std::pair<Value *, Value *>> Memo{};
    // (argument number, byte offset) of V, emitted next to V.
    std::pair<Value *, Value *> get(Value *V) {
      LLVMContext &C = V->getContext();
      Type *I32 = Type::getInt32Ty(C), *I64 = Type::getInt64Ty(C);
      if (auto *A = dyn_cast<Argument>(V))
        return {ConstantInt::get(I32, find(Args, A) - Args.begin()),
                ConstantInt::get(I64, 0)};
      if (isa<Constant>(V))
        return {ConstantInt::get(I32, 0), ConstantInt::get(I64, 0)};
      if (auto It = Memo.find(V); It != Memo.end())
        return It->second;
      if (auto *Phi = dyn_cast<PHINode>(V)) {
        auto *N = PHINode::Create(I32, Phi->getNumIncomingValues(), "",
                                  Phi->getIterator());
        auto *O = PHINode::Create(I64, Phi->getNumIncomingValues(), "",
                                  Phi->getIterator());
        Memo[V] = {N, O};
        for (auto [In, BB] : zip(Phi->incoming_values(), Phi->blocks())) {
          auto [IN, IO] = get(In);
          N->addIncoming(IN, BB);
          O->addIncoming(IO, BB);
        }
        return {N, O};
      }
      IRBuilder<> B(cast<Instruction>(V));
      if (auto *Sel = dyn_cast<SelectInst>(V)) {
        auto [TN, TO] = get(Sel->getTrueValue());
        auto [FN, FO] = get(Sel->getFalseValue());
        return Memo[V] = {B.CreateSelect(Sel->getCondition(), TN, FN),
                          B.CreateSelect(Sel->getCondition(), TO, FO)};
      }
      auto *G = cast<GEPOperator>(V);
      auto [N, O] = get(G->getPointerOperand());
      return Memo[V] = {N, B.CreateAdd(O, B.CreateSExtOrTrunc(
                                              emitGEPOffset(&B, DL, G), I64))};
    }
  };

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    SmallVector<Instruction *, 8> Accesses;
    for (Instruction &I : instructions(F))
      if (isa<LoadInst, StoreInst, AtomicRMWInst, AtomicCmpXchgInst>(I))
        Accesses.push_back(&I);
    bool Changed = false;
    for (Instruction *A : Accesses) {
      unsigned PtrIdx = isa<StoreInst>(A) ? StoreInst::getPointerOperandIndex()
                                          : 0;
      Value *P = A->getOperand(PtrIdx);
      if (P->getType()->getPointerAddressSpace() != SPIRV_CROSSWORKGROUP_AS)
        continue;
      SmallSetVector<Argument *, 4> Args;
      SmallPtrSet<Value *, 16> Seen;
      if (!leaves(P, Args, Seen) || Args.size() < 2)
        continue;
      Rewriter R{Args.getArrayRef(), F.getDataLayout()};
      auto [Which, Off] = R.get(P);
      // if (Which == 0) ... else if (Which == 1) ... else <last argument>.
      std::function<Value *(unsigned, Instruction *)> Branch =
          [&](unsigned K, Instruction *Before) -> Value * {
        auto Emit = [&](Instruction *At) {
          Value *Ptr = IRBuilder<>(At).CreateGEP(
              Type::getInt8Ty(At->getContext()), Args[K], Off);
          Instruction *C = A->clone();
          C->insertBefore(At->getIterator());
          C->setOperand(PtrIdx, Ptr);
          return C;
        };
        if (K + 1 == Args.size())
          return Emit(Before);
        Instruction *Then, *Else;
        SplitBlockAndInsertIfThenElse(
            IRBuilder<>(Before).CreateICmpEQ(
                Which, ConstantInt::get(Which->getType(), K)),
            Before, &Then, &Else);
        Value *TV = Emit(Then);
        Value *EV = Branch(K + 1, Else);
        if (A->getType()->isVoidTy())
          return nullptr;
        PHINode *Res = PHINode::Create(A->getType(), 2, "", Before->getIterator());
        Res->addIncoming(TV, Then->getParent());
        Res->addIncoming(EV, Else->getParent());
        return Res;
      };
      if (Value *Res = Branch(0, A))
        A->replaceAllUsesWith(Res);
      A->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// A generic pointer chosen at run time between global memory and a shared or
// private array (a workspace in either) has no Vulkan form. It becomes a
// global pointer, a local one and a flag, and every access through it
// branches on the flag.
class HipVulkanSplitMixedPointersPass
    : public HipRequiredPassInfoMixin<HipVulkanSplitMixedPointersPass> {
  // The global or local pointer behind V, or null.
  static Value *classify(Value *V) {
    Value *X = V->stripPointerCasts();
    if (X->getType()->getPointerAddressSpace() != SPIRV_GENERIC_AS)
      return X;
    // A generic pointer read from memory, not from a local variable, is global.
    auto *L = dyn_cast<LoadInst>(getUnderlyingObject(X));
    return L && L->getType()->getPointerAddressSpace() == SPIRV_GENERIC_AS &&
                   !isa<AllocaInst>(getUnderlyingObject(L->getPointerOperand()))
               ? X
               : nullptr;
  }

  // The pointer a load, store or atomic accesses, or null.
  static Value *accessPointer(Instruction *I) {
    if (isa<AtomicRMWInst, AtomicCmpXchgInst>(I))
      return I->getOperand(0);
    return getLoadStorePointerOperand(I);
  }

  // Splits P if it mixes address spaces; returns false otherwise.
  static bool split(Instruction *P) {
    SmallVector<Value *, 4> In;
    for (Value *V : isa<PHINode>(P) ? P->operands()
                                    : drop_begin(P->operands()))
      In.push_back(classify(V));
    if (is_contained(In, nullptr))
      return false;
    SmallVector<Type *, 3> Spaces;
    for (Value *X : In)
      if (!is_contained(Spaces, X->getType()))
        Spaces.push_back(X->getType());
    // Loaded and other global pointers need no split between themselves.
    if (none_of(Spaces, [](Type *T) {
          unsigned AS = T->getPointerAddressSpace();
          return AS != SPIRV_CROSSWORKGROUP_AS && AS != SPIRV_GENERIC_AS;
        }) &&
        is_contained(Spaces, PointerType::get(P->getContext(), SPIRV_GENERIC_AS)))
      return false;
    if (Spaces.size() < 2)
      return false;
    // A phi's other incoming values need stand-ins valid on every edge: an
    // argument a global pointer derives from, or poison for a local array.
    auto *Phi = dyn_cast<PHINode>(P);
    SmallVector<Value *, 3> StandIn;
    for (Type *T : Spaces) {
      Value *S = nullptr;
      for (Value *X : In)
        if (X->getType() == T) {
          Value *O = getUnderlyingObject(X);
          if (!Phi || isa<Argument, Constant>(X))
            S = X;
          else if (isa<Argument>(O) && O->getType() == T && !S)
            S = O;
        }
      if (!S && Phi && T->getPointerAddressSpace() != SPIRV_CROSSWORKGROUP_AS)
        S = PoisonValue::get(T);
      if (!S)
        return false;
      StandIn.push_back(S);
    }
    // Only GEPs and accesses use it.
    SmallVector<Instruction *, 8> Work{P}, Accesses;
    for (size_t I = 0; I < Work.size(); ++I)
      for (User *U : Work[I]->users()) {
        auto *UI = cast<Instruction>(U);
        if (isa<GetElementPtrInst>(UI) &&
            cast<GetElementPtrInst>(UI)->getPointerOperand() == Work[I])
          Work.push_back(UI);
        else if (accessPointer(UI) == Work[I])
          Accesses.push_back(UI);
        else
          return false;
      }
    IRBuilder<> B(P);
    auto Pick = [&](function_ref<Value *(Value *)> F) -> Value * {
      // One candidate needs no select or phi: logical SPIR-V forbids both.
      Value *X0 = F(In[0]);
      if (all_equal(map_range(In, F)) && (!Phi || isa<Constant, Argument>(X0)))
        return X0;
      if (!Phi)
        return B.CreateSelect(cast<SelectInst>(P)->getCondition(), F(In[0]),
                              F(In[1]));
      PHINode *N = B.CreatePHI(F(In[0])->getType(), In.size());
      for (auto [X, BB] : zip(In, Phi->blocks()))
        N->addIncoming(F(X), BB);
      return N;
    };
    auto IndexOf = [&](Value *X) {
      return (unsigned)(find(Spaces, X->getType()) - Spaces.begin());
    };
    SmallVector<Value *, 3> Ptrs;
    for (auto [K, T] : enumerate(Spaces))
      Ptrs.push_back(Pick([&, K = K](Value *X) {
        return IndexOf(X) == K ? X : StandIn[K];
      }));
    Value *Which = Pick([&](Value *X) -> Value * {
      return B.getInt32(IndexOf(X));
    });
    unsigned PtrIdx = 0;
    for (Instruction *A : Accesses) {
      // The access's pointer, rebuilt on each space's pointer.
      SmallVector<GetElementPtrInst *, 4> Chain;
      for (Value *V = accessPointer(A); V != P;
           V = cast<GetElementPtrInst>(V)->getPointerOperand())
        Chain.push_back(cast<GetElementPtrInst>(V));
      PtrIdx = isa<StoreInst>(A) ? StoreInst::getPointerOperandIndex() : 0;
      auto Emit = [&](unsigned K, Instruction *Before) {
        IRBuilder<> EB(Before);
        Value *Ptr = Ptrs[K];
        for (GetElementPtrInst *G : reverse(Chain)) {
          SmallVector<Value *, 4> Idx(G->indices());
          Ptr = EB.CreateGEP(G->getSourceElementType(), Ptr, Idx);
        }
        Instruction *C = A->clone();
        C->insertBefore(Before->getIterator());
        C->setOperand(PtrIdx, Ptr);
        return C;
      };
      // if (Which == 0) ... else if (Which == 1) ... else <last space>.
      std::function<Value *(unsigned, Instruction *)> Branch =
          [&](unsigned K, Instruction *Before) -> Value * {
        if (K + 1 == Spaces.size())
          return Emit(K, Before);
        Instruction *Then, *Else;
        SplitBlockAndInsertIfThenElse(
            IRBuilder<>(Before).CreateICmpEQ(Which,
                                             ConstantInt::get(Which->getType(), K)),
            Before, &Then, &Else);
        Value *TV = Emit(K, Then);
        Value *EV = Branch(K + 1, Else);
        if (A->getType()->isVoidTy())
          return nullptr;
        PHINode *R = PHINode::Create(A->getType(), 2, "", Before->getIterator());
        R->addIncoming(TV, Then->getParent());
        R->addIncoming(EV, Else->getParent());
        return R;
      };
      if (Value *R = Branch(0, A))
        A->replaceAllUsesWith(R);
      A->eraseFromParent();
    }
    for (Instruction *I : reverse(Work))
      I->eraseFromParent();
    return true;
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    SmallVector<Instruction *, 4> Mixed;
    for (Instruction &I : instructions(F))
      if (isa<PHINode, SelectInst>(I) && I.getType()->isPointerTy() &&
          I.getType()->getPointerAddressSpace() == SPIRV_GENERIC_AS)
        Mixed.push_back(&I);
    bool Changed = false;
    for (Instruction *I : Mixed)
      Changed |= split(I);
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Inlines every function that takes or returns a pointer: a shader has no
// pointers to pass.
class HipVulkanInlinePointerFunctionsPass
    : public HipRequiredPassInfoMixin<HipVulkanInlinePointerFunctionsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    bool Changed = false;
    // Workgroup variables belong to the kernel: what reaches one is inlined.
    SmallSetVector<Function *, 8> Shared;
    std::function<void(Value *)> Walk = [&](Value *V) {
      for (User *U : V->users())
        if (auto *I = dyn_cast<Instruction>(U))
          Shared.insert(I->getFunction());
        else if (isa<ConstantExpr>(U))
          Walk(U);
    };
    for (GlobalVariable &GV : M.globals())
      if (GV.getAddressSpace() == SPIRV_WORKGROUP_AS)
        Walk(&GV);
    // HipVulkanSliceArgPass rewrites these in kernels only.
    for (const char *Query : {"_Z12get_group_idj", "_Z13get_global_idj",
                              "_Z14get_num_groupsj", "_Z15get_global_sizej"})
      if (Function *Q = M.getFunction(Query))
        for (User *U : Q->users())
          if (auto *I = dyn_cast<Instruction>(U))
            Shared.insert(I->getFunction());
    for (unsigned I = 0; I < Shared.size(); ++I)
      for (User *U : Shared[I]->users())
        if (auto *CB = dyn_cast<CallBase>(U))
          Shared.insert(CB->getFunction());
    for (Function &F : M) {
      if (F.isDeclaration() || F.getCallingConv() == CallingConv::SPIR_KERNEL)
        continue;
      bool HasPtr = Shared.contains(&F) || F.getReturnType()->isPointerTy() ||
                    any_of(F.args(), [](Argument &A) {
                      return A.getType()->isPointerTy();
                    });
      if (!HasPtr)
        continue;
      F.removeFnAttr(Attribute::NoInline);
      F.removeFnAttr(Attribute::OptimizeNone);
      F.addFnAttr(Attribute::AlwaysInline);
      Changed = true;
      // libclc's Vulkan build takes plain pointers where HIP declares generic
      // ones; such calls are only inlined once their types match.
      for (User *U : make_early_inc_range(F.users())) {
        auto *CI = dyn_cast<CallInst>(U);
        if (!CI || CI->getCalledOperand() != &F ||
            CI->getFunctionType() == F.getFunctionType() || F.isVarArg() ||
            CI->arg_size() != F.arg_size() ||
            CI->getType() != F.getReturnType() ||
            any_of(zip(CI->args(), F.args()), [](auto VA) {
              Type *T = std::get<0>(VA)->getType(), *P = std::get<1>(VA).getType();
              return T != P && !(T->isPointerTy() && P->isPointerTy());
            }))
          continue;
        SmallVector<Value *, 4> Args;
        for (auto [V, A] : zip(CI->args(), F.args()))
          Args.push_back(V->getType() == A.getType()
                             ? V.get()
                             : new AddrSpaceCastInst(V, A.getType(), "",
                                                     CI->getIterator()));
        auto *New = CallInst::Create(&F, Args, "", CI->getIterator());
        New->setCallingConv(CI->getCallingConv());
        New->takeName(CI);
        CI->replaceAllUsesWith(New);
        CI->eraseFromParent();
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Lowers the OpenCL builtins clspv provides natively, which libclc's Vulkan
// build therefore leaves undefined, to LLVM IR the SPIR-V backend handles.
class HipVulkanLowerOpenCLBuiltinsPass
    : public HipRequiredPassInfoMixin<HipVulkanLowerOpenCLBuiltinsPass> {
  // Splits an Itanium-mangled C function name into its name and the first
  // parameter's type code.
  static bool demangle(StringRef Mangled, StringRef &Name, char &Param) {
    if (!Mangled.consume_front("_Z")) {
      Name = Mangled;
      Param = 0;
      return true;
    }
    unsigned Len;
    if (Mangled.consumeInteger(10, Len) || Len > Mangled.size())
      return false;
    Name = Mangled.take_front(Len);
    StringRef Rest = Mangled.drop_front(Len);
    // A template instance, fma<__hip_bfloat162> say, is no OpenCL builtin.
    if (Rest.starts_with("I"))
      return false;
    while (Rest.consume_front("Dv")) // vector: Dv<N>_<elem>
      Rest = Rest.drop_until([](char C) { return C == '_'; }).drop_front();
    while (Rest.consume_front("PU3AS") || Rest.consume_front("P") ||
           Rest.consume_front("V") || Rest.consume_front("K"))
      Rest = Rest.drop_while([](char C) { return isDigit(C); });
    Rest.consume_front("U7_Atomic");
    Param = Rest.empty() ? 0 : Rest.front();
    return true;
  }
  static bool isSignedCode(char C) {
    return C == 'i' || C == 'l' || C == 'c' || C == 's' || C == 'a' || C == 'x';
  }

public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
    LLVMContext &C = M.getContext();
    SyncScope::ID Device = C.getOrInsertSyncScopeID("device");
    bool Changed = false;
    for (Function &F : make_early_inc_range(M.functions())) {
      StringRef Name;
      char Param;
      if (!demangle(F.getName(), Name, Param))
        continue;
      // A program's own fma can take other types, and IPO can drop constant
      // arguments while keeping the mangled name.
      Type *Ret = F.getReturnType();
      if ((Name == "fma" || Name == "__clc_fma") &&
          (F.arg_size() != 3 || !Ret->isFPOrFPVectorTy() ||
           any_of(F.args(), [&](Argument &A) { return A.getType() != Ret; })))
        continue;
      // chipStar's warp ballot, defined through sub-group builtins, and
      // libclc's software fma, whose control flow the backend cannot
      // structure.
      if ((Name == "__chip_ballot" || Name == "__chip_all" ||
           Name == "__chip_any" || Name == "__chip_syncwarp" || Name == "fma" ||
           Name == "__clc_fma") &&
          !F.isDeclaration())
        F.deleteBody();
      if (!F.isDeclaration())
        continue;
      bool Signed = isSignedCode(Param);
      auto Lower = [&](function_ref<Value *(IRBuilder<> &, CallInst *)> Emit) {
        for (User *U : make_early_inc_range(F.users()))
          if (auto *CI = dyn_cast<CallInst>(U);
              CI && CI->getCalledFunction() == &F) {
            IRBuilder<> B(CI);
            if (Value *V = Emit(B, CI))
              CI->replaceAllUsesWith(V);
            CI->eraseFromParent();
            Changed = true;
          }
      };
      auto Arg = [](CallInst *CI, unsigned I) { return CI->getArgOperand(I); };
      static const StringMap<Intrinsic::ID> Unary = {
          {"floor", Intrinsic::floor}, {"ceil", Intrinsic::ceil},
          {"trunc", Intrinsic::trunc}, {"rint", Intrinsic::rint},
          {"round", Intrinsic::round}, {"fabs", Intrinsic::fabs},
          {"sqrt", Intrinsic::sqrt},   {"popcount", Intrinsic::ctpop}};
      static const StringMap<Intrinsic::ID> Binary = {
          {"fmin", Intrinsic::minnum},
          {"fmax", Intrinsic::maxnum},
          {"copysign", Intrinsic::copysign}};
      if (auto It = Unary.find(Name); It != Unary.end()) {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateUnaryIntrinsic(It->second, Arg(CI, 0));
        });
      } else if (auto It2 = Binary.find(Name); It2 != Binary.end()) {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateBinaryIntrinsic(It2->second, Arg(CI, 0), Arg(CI, 1));
        });
      } else if (Name == "fma" || Name == "__clc_fma" || Name == "mad") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateIntrinsic(CI->getType(),
                                   Name == "mad" ? Intrinsic::fmuladd
                                                 : Intrinsic::fma,
                                   {Arg(CI, 0), Arg(CI, 1), Arg(CI, 2)});
        });
      } else if (Name == "llvm.get.rounding") {
        // Round to nearest, the only mode HIP code runs in.
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return ConstantInt::get(CI->getType(), 1);
        });
      } else if (Name == "llvm.readcyclecounter" ||
                 Name == "llvm.readsteadycounter") {
        // Vulkan's shader clock, at the scope devices support most. Drivers
        // may delete a clock read nothing uses (Mesa's NIR marks it
        // CAN_ELIMINATE), and with it a busy-wait loop; an atomic keeps it.
        FunctionCallee Clock = M.getOrInsertFunction(
            "_Z20__spirv_ReadClockKHRi",
            FunctionType::get(Type::getInt64Ty(C), {Type::getInt32Ty(C)},
                              false));
        Type *I32 = Type::getInt32Ty(C);
        auto *Keep = cast<GlobalVariable>(M.getOrInsertGlobal(
            "__chip_clock_keep", I32, [&] {
              return new GlobalVariable(M, I32, false,
                                        GlobalValue::InternalLinkage,
                                        PoisonValue::get(I32),
                                        "__chip_clock_keep", nullptr,
                                        GlobalValue::NotThreadLocal,
                                        SPIRV_WORKGROUP_AS);
            }));
        Lower([&](IRBuilder<> &B, CallInst *) {
          Value *T = B.CreateCall(Clock, {B.getInt32(/*Subgroup=*/3)});
          B.CreateAtomicRMW(AtomicRMWInst::Add, Keep, B.getInt32(1), Align(4),
                            AtomicOrdering::Monotonic,
                            C.getOrInsertSyncScopeID("workgroup"));
          return T;
        });
      } else if (Name == "hadd" || Name == "rhadd") {
        // (x >> 1) + (y >> 1) + the carry of the low bits, without overflow.
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Value *X = Arg(CI, 0), *Y = Arg(CI, 1);
          auto Half = [&](Value *V) {
            return Signed ? B.CreateAShr(V, 1) : B.CreateLShr(V, 1);
          };
          Value *Low = Name == "hadd" ? B.CreateAnd(X, Y) : B.CreateOr(X, Y);
          return B.CreateAdd(
              B.CreateAdd(Half(X), Half(Y)),
              B.CreateAnd(Low, ConstantInt::get(X->getType(), 1)));
        });
      } else if (Name == "mul24") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          auto Low24 = [&](Value *V) {
            return Signed ? B.CreateAShr(B.CreateShl(V, 8), 8)
                          : B.CreateAnd(V, 0xffffff);
          };
          return B.CreateMul(Low24(Arg(CI, 0)), Low24(Arg(CI, 1)));
        });
      } else if (Name == "mul_hi" &&
                 F.getReturnType()->getScalarSizeInBits() == 64) {
        // From 32-bit halves: Vulkan has no 128-bit integers.
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Value *X = Arg(CI, 0), *Y = Arg(CI, 1);
          Type *T = X->getType();
          Constant *Lo = ConstantInt::get(T, 0xffffffffu), *S32 = ConstantInt::get(T, 32);
          Value *XL = B.CreateAnd(X, Lo), *XH = B.CreateLShr(X, S32);
          Value *YL = B.CreateAnd(Y, Lo), *YH = B.CreateLShr(Y, S32);
          Value *LH = B.CreateMul(XL, YH), *HL = B.CreateMul(XH, YL);
          Value *Mid = B.CreateAdd(
              B.CreateAdd(B.CreateLShr(B.CreateMul(XL, YL), S32),
                          B.CreateAnd(LH, Lo)),
              B.CreateAnd(HL, Lo));
          Value *Hi = B.CreateAdd(
              B.CreateAdd(B.CreateMul(XH, YH), B.CreateLShr(LH, S32)),
              B.CreateAdd(B.CreateLShr(HL, S32), B.CreateLShr(Mid, S32)));
          if (!Signed)
            return Hi;
          Value *Zero = Constant::getNullValue(T);
          auto IfNeg = [&](Value *V, Value *W) {
            return B.CreateSelect(B.CreateICmpSLT(V, Zero), W, Zero);
          };
          return B.CreateSub(B.CreateSub(Hi, IfNeg(X, Y)), IfNeg(Y, X));
        });
      } else if (Name == "mul_hi") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Type *T = CI->getType();
          Type *Wide = T->getWithNewBitWidth(2 * T->getScalarSizeInBits());
          auto Ext = [&](Value *V) {
            return Signed ? B.CreateSExt(V, Wide) : B.CreateZExt(V, Wide);
          };
          return B.CreateTrunc(
              B.CreateLShr(B.CreateMul(Ext(Arg(CI, 0)), Ext(Arg(CI, 1))),
                           T->getScalarSizeInBits()),
              T);
        });
      } else if (Name.starts_with("native_") &&
                 is_contained({"sin", "cos", "exp", "exp2", "log", "log2",
                               "sqrt", "rsqrt", "recip", "divide", "tan",
                               "exp10", "log10", "powr"},
                              Name.drop_front(strlen("native_")))) {
        // Fast, imprecise variants: the GLSL instructions the backend emits.
        StringRef Op = Name.drop_front(strlen("native_"));
        static const StringMap<Intrinsic::ID> Direct = {
            {"sin", Intrinsic::sin},   {"cos", Intrinsic::cos},
            {"exp", Intrinsic::exp},   {"exp2", Intrinsic::exp2},
            {"log", Intrinsic::log},   {"log2", Intrinsic::log2},
            {"sqrt", Intrinsic::sqrt}};
        Lower([&](IRBuilder<> &B, CallInst *CI) -> Value * {
          // arcp/afn keep HipVulkanPreciseDivPass from expanding these.
          FastMathFlags FMF;
          FMF.setAllowReciprocal();
          FMF.setApproxFunc();
          B.setFastMathFlags(FMF);
          Value *X = Arg(CI, 0);
          Type *T = X->getType();
          auto U = [&](Intrinsic::ID ID, Value *V) {
            return B.CreateUnaryIntrinsic(ID, V);
          };
          auto C = [&](double V) { return ConstantFP::get(T, V); };
          if (auto It = Direct.find(Op); It != Direct.end())
            return U(It->second, X);
          if (Op == "rsqrt")
            return B.CreateFDiv(C(1), U(Intrinsic::sqrt, X));
          if (Op == "recip")
            return B.CreateFDiv(C(1), X);
          if (Op == "divide")
            return B.CreateFDiv(X, Arg(CI, 1));
          if (Op == "tan")
            return B.CreateFDiv(U(Intrinsic::sin, X), U(Intrinsic::cos, X));
          if (Op == "exp10")
            return U(Intrinsic::exp2, B.CreateFMul(X, C(numbers::ln10 / numbers::ln2)));
          if (Op == "log10")
            return B.CreateFMul(U(Intrinsic::log2, X), C(numbers::ln2 / numbers::ln10));
          assert(Op == "powr");
          return U(Intrinsic::exp2,
                   B.CreateFMul(Arg(CI, 1), U(Intrinsic::log2, X)));
        });
      } else if (Name == "convert_float" || Name == "convert_double") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Value *X = Arg(CI, 0);
          if (X->getType()->isFPOrFPVectorTy())
            return B.CreateFPCast(X, CI->getType());
          return Signed ? B.CreateSIToFP(X, CI->getType())
                        : B.CreateUIToFP(X, CI->getType());
        });
      } else if (Name == "isnan" || Name == "isinf" || Name == "isfinite") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Value *X = Arg(CI, 0);
          Value *Inf = ConstantFP::getInfinity(X->getType());
          Value *R = Name == "isnan"
                         ? B.CreateFCmpUNO(X, X)
                         : Name == "isinf" ? B.CreateFCmpOEQ(B.CreateUnaryIntrinsic(
                                                                 Intrinsic::fabs, X),
                                                             Inf)
                                           : B.CreateFCmpOLT(B.CreateUnaryIntrinsic(
                                                                 Intrinsic::fabs, X),
                                                             Inf);
          // A scalar is true as 1, a vector lane as -1.
          return CI->getType()->isVectorTy() ? B.CreateSExt(R, CI->getType())
                                             : B.CreateZExt(R, CI->getType());
        });
      } else if (Name == "clz" || Name == "ctz") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateBinaryIntrinsic(
              Name == "clz" ? Intrinsic::ctlz : Intrinsic::cttz, Arg(CI, 0),
              B.getFalse());
        });
      } else if (Name == "min" || Name == "max") {
        bool FP = F.getReturnType()->isFPOrFPVectorTy();
        Intrinsic::ID ID =
            FP ? (Name == "min" ? Intrinsic::minnum : Intrinsic::maxnum)
               : Name == "min" ? (Signed ? Intrinsic::smin : Intrinsic::umin)
                               : (Signed ? Intrinsic::smax : Intrinsic::umax);
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateBinaryIntrinsic(ID, Arg(CI, 0), Arg(CI, 1));
        });
      } else if (Name == "clamp") {
        bool FP = F.getReturnType()->isFPOrFPVectorTy();
        Intrinsic::ID Max = FP ? Intrinsic::maxnum
                               : Signed ? Intrinsic::smax : Intrinsic::umax;
        Intrinsic::ID Min = FP ? Intrinsic::minnum
                               : Signed ? Intrinsic::smin : Intrinsic::umin;
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateBinaryIntrinsic(
              Min, B.CreateBinaryIntrinsic(Max, Arg(CI, 0), Arg(CI, 1)),
              Arg(CI, 2));
        });
      } else if (Name == "barrier" || Name == "work_group_barrier") {
        Lower([&](IRBuilder<> &B, CallInst *) -> Value * {
          B.CreateIntrinsic(Intrinsic::spv_all_memory_barrier_with_group_sync,
                            {});
          return nullptr;
        });
      } else if (Name == "atomic_work_item_fence" || Name == "mem_fence") {
        Lower([&](IRBuilder<> &B, CallInst *) -> Value * {
          B.CreateFence(AtomicOrdering::SequentiallyConsistent, Device);
          return nullptr;
        });
      } else if (Name == "get_sub_group_local_id" ||
                 Name == "get_sub_group_size" ||
                 Name == "get_sub_group_id" ||
                 Name == "get_max_sub_group_size") {
        // SubgroupMaxSize is Kernel-only; SubgroupSize is the pipeline's
        // required size, the same in every sub-group.
        Intrinsic::ID ID = Name == "get_sub_group_local_id"
                               ? Intrinsic::spv_subgroup_local_invocation_id
                           : Name == "get_sub_group_id"
                               ? Intrinsic::spv_subgroup_id
                               : Intrinsic::spv_subgroup_size;
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateZExtOrTrunc(B.CreateIntrinsic(B.getInt32Ty(), ID, {}),
                                     CI->getType());
        });
      } else if (Name == "get_global_size") {
        // The SPIR-V backend lowers the work-item builtins it is built from.
        FunctionType *FT = F.getFunctionType();
        FunctionCallee Groups = M.getOrInsertFunction("_Z14get_num_groupsj", FT);
        FunctionCallee Size = M.getOrInsertFunction("_Z14get_local_sizej", FT);
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateMul(B.CreateCall(Groups, Arg(CI, 0)),
                             B.CreateCall(Size, Arg(CI, 0)));
        });
      } else if (Name == "sub_group_shuffle") {
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateIntrinsic(
              CI->getType(), Intrinsic::spv_wave_readlane,
              {Arg(CI, 0), B.CreateZExtOrTrunc(Arg(CI, 1), B.getInt32Ty())});
        });
      } else if (Name == "work_group_all" || Name == "work_group_any" ||
                 Name == "work_group_reduce_add") {
        Lower([&](IRBuilder<> &B, CallInst *CI) -> Value * {
          Value *X = Arg(CI, 0);
          if (Name == "work_group_reduce_add")
            return B.CreateSExtOrTrunc(
                blockSum(M, B, B.CreateSExtOrTrunc(X, B.getInt32Ty())),
                CI->getType());
          Value *P = B.CreateICmpNE(X, Constant::getNullValue(X->getType()));
          if (Name == "work_group_all")
            P = B.CreateNot(P);
          Value *N = blockSum(M, B, B.CreateZExt(P, B.getInt32Ty()));
          Value *R = Name == "work_group_all"
                         ? B.CreateICmpEQ(N, B.getInt32(0))
                         : B.CreateICmpNE(N, B.getInt32(0));
          return B.CreateZExt(R, CI->getType());
        });
      } else if (Name == "__chip_ballot") {
        // Warp ballot: the low 64 bits of the sub-group mask.
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Value *Pred = B.CreateICmpNE(
              Arg(CI, 0), Constant::getNullValue(Arg(CI, 0)->getType()));
          Value *Mask =
              B.CreateIntrinsic(Intrinsic::spv_subgroup_ballot, {Pred});
          Value *Lo = B.CreateZExt(B.CreateExtractElement(Mask, uint64_t(0)),
                                   B.getInt64Ty());
          Value *Hi = B.CreateZExt(B.CreateExtractElement(Mask, uint64_t(1)),
                                   B.getInt64Ty());
          return B.CreateZExtOrTrunc(B.CreateOr(Lo, B.CreateShl(Hi, 32)),
                                     CI->getType());
        });
      } else if (Name == "__chip_all" || Name == "__chip_any") {
        // Over the lanes the sub-group really has, which a ballot compared
        // with a 32-lane mask is not.
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          Value *Pred = B.CreateICmpNE(
              Arg(CI, 0), Constant::getNullValue(Arg(CI, 0)->getType()));
          return B.CreateZExt(
              B.CreateIntrinsic(Name == "__chip_all" ? Intrinsic::spv_wave_all
                                                     : Intrinsic::spv_wave_any,
                                {Pred}),
              CI->getType());
        });
      } else if (Name == "__chip_syncwarp") {
        // Lanes of a sub-group execute together; what callers need is that
        // their memory accesses are ordered.
        Lower([&](IRBuilder<> &B, CallInst *) -> Value * {
          B.CreateIntrinsic(Intrinsic::spv_all_memory_barrier, {});
          return nullptr;
        });
      } else if (Name == "to_local" || Name == "__to_local" ||
                 Name == "to_global" || Name == "__to_global") {
        unsigned AS = Name.contains("local") ? 3 : 1;
        Lower([&](IRBuilder<> &B, CallInst *CI) {
          return B.CreateAddrSpaceCast(Arg(CI, 0), B.getPtrTy(AS));
        });
      } else if ((Name.consume_front("atomic_") ||
                  Name.consume_front("atom_")) &&
                 (Name.consume_back("_explicit") || true)) {
        // OpenCL 1.x names.
        static const StringMap<StringRef> Legacy = {
            {"add", "fetch_add"}, {"sub", "fetch_sub"}, {"and", "fetch_and"},
            {"or", "fetch_or"},   {"xor", "fetch_xor"}, {"min", "fetch_min"},
            {"max", "fetch_max"}, {"xchg", "exchange"}};
        if (auto It = Legacy.find(Name); It != Legacy.end())
          Name = It->second;
        bool FP = false;
        Type *ValTy = F.getReturnType();
        std::optional<AtomicRMWInst::BinOp> Op;
        if (Name == "fetch_add" || Name == "fetch_sub") {
          FP = ValTy->isFloatingPointTy();
          Op = Name == "fetch_add"
                   ? (FP ? AtomicRMWInst::FAdd : AtomicRMWInst::Add)
                   : (FP ? AtomicRMWInst::FSub : AtomicRMWInst::Sub);
        } else if (Name == "fetch_and")
          Op = AtomicRMWInst::And;
        else if (Name == "fetch_or")
          Op = AtomicRMWInst::Or;
        else if (Name == "fetch_xor")
          Op = AtomicRMWInst::Xor;
        else if (Name == "fetch_min" || Name == "fetch_max") {
          FP = ValTy->isFloatingPointTy();
          Op = Name == "fetch_min"
                   ? (FP ? AtomicRMWInst::FMin
                         : Signed ? AtomicRMWInst::Min : AtomicRMWInst::UMin)
                   : (FP ? AtomicRMWInst::FMax
                         : Signed ? AtomicRMWInst::Max : AtomicRMWInst::UMax);
        } else if (Name == "exchange")
          Op = AtomicRMWInst::Xchg;
        if (Op) {
          Lower([&](IRBuilder<> &B, CallInst *CI) {
            return B.CreateAtomicRMW(*Op, Arg(CI, 0), Arg(CI, 1), MaybeAlign(),
                                     AtomicOrdering::Monotonic, Device);
          });
        } else if (Name == "load") {
          Lower([&](IRBuilder<> &B, CallInst *CI) {
            LoadInst *L = B.CreateLoad(CI->getType(), Arg(CI, 0));
            L->setAtomic(AtomicOrdering::Monotonic, Device);
            L->setAlignment(Align(CI->getType()->getPrimitiveSizeInBits() / 8));
            return L;
          });
        } else if (Name == "store") {
          Lower([&](IRBuilder<> &B, CallInst *CI) -> Value * {
            StoreInst *S = B.CreateStore(Arg(CI, 1), Arg(CI, 0));
            S->setAtomic(AtomicOrdering::Monotonic, Device);
            S->setAlignment(
                Align(Arg(CI, 1)->getType()->getPrimitiveSizeInBits() / 8));
            return nullptr;
          });
        } else if (Name == "inc" || Name == "dec") {
          Lower([&](IRBuilder<> &B, CallInst *CI) {
            return B.CreateAtomicRMW(
                Name == "inc" ? AtomicRMWInst::Add : AtomicRMWInst::Sub,
                Arg(CI, 0), ConstantInt::get(CI->getType(), 1), MaybeAlign(),
                AtomicOrdering::Monotonic, Device);
          });
        } else if (Name == "cmpxchg") {
          // (object, expected, desired): the value found.
          Lower([&](IRBuilder<> &B, CallInst *CI) {
            return B.CreateExtractValue(
                B.CreateAtomicCmpXchg(Arg(CI, 0), Arg(CI, 1), Arg(CI, 2),
                                      MaybeAlign(), AtomicOrdering::Monotonic,
                                      AtomicOrdering::Monotonic, Device),
                0);
          });
        } else if (Name.starts_with("compare_exchange")) {
          // (object, expected*, desired, ...): true if *expected matched,
          // else *expected = the value found.
          Lower([&](IRBuilder<> &B, CallInst *CI) {
            Type *T = Arg(CI, 2)->getType();
            Value *Expected = B.CreateLoad(T, Arg(CI, 1));
            Value *Pair = B.CreateAtomicCmpXchg(
                Arg(CI, 0), Expected, Arg(CI, 2), MaybeAlign(),
                AtomicOrdering::Monotonic, AtomicOrdering::Monotonic, Device);
            B.CreateStore(B.CreateExtractValue(Pair, 0), Arg(CI, 1));
            return B.CreateZExt(B.CreateExtractValue(Pair, 1), CI->getType());
          });
        }
      }
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// WORKAROUND(CHIP-SPV/chipStar#3048, no upstream report): the SPIR-V structurizer
// asserts on a loop with no exit that contains a branch. Give it an exit that is
// never taken. Remove when CanaryVulkanEndlessLoop fires.
class HipVulkanEndlessLoopExitPass
    : public HipRequiredPassInfoMixin<HipVulkanEndlessLoopExitPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
    bool Changed = false;
    // A loop inside another one can always exit to it.
    for (Loop *L : LI.getTopLevelLoops()) {
      SmallVector<BasicBlock *, 4> Exits, Latches;
      L->getExitBlocks(Exits);
      if (!Exits.empty())
        continue;
      L->getLoopLatches(Latches);
      BasicBlock *Latch = SplitEdge(Latches[0], L->getHeader(), nullptr, &LI);
      BasicBlock *Dead = BasicBlock::Create(F.getContext(), "never", &F);
      Type *Ty = F.getReturnType();
      ReturnInst::Create(F.getContext(),
                         Ty->isVoidTy() ? nullptr : PoisonValue::get(Ty), Dead);
      Instruction *Br = Latch->getTerminator();
      IRBuilder<> B(Br);
      B.CreateCondBr(B.getTrue(), L->getHeader(), Dead);
      Br->eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// For the shadervulkan environment the SPIR-V backend lowers the kernels
// itself; it needs helpers inlined, generic pointers resolved and nothing but
// the kernels left with external linkage.
// WORKAROUND(CHIP-SPV/chipStar#2853, Mesa ACO): writes X + (lane test ? 1 : 0),
// or -1, as a select. ACO before Mesa 25.3 drops the lane mask of the carry
// add or subtract it makes of the sum. Remove once no such Mesa is supported.
class HipVulkanSelectLaneStepPass
    : public HipRequiredPassInfoMixin<HipVulkanSelectLaneStepPass> {
  // The lane number, or arithmetic on it.
  static bool fromLane(Value *V, unsigned Depth = 0) {
    while (auto *Fr = dyn_cast<FreezeInst>(V))
      V = Fr->getOperand(0);
    if (auto *II = dyn_cast<IntrinsicInst>(V))
      return II->getCalledFunction()->getName() ==
             "llvm.spv.subgroup.local.invocation.id";
    // A select too: a signed remainder is expanded into them.
    auto *I = dyn_cast<Instruction>(V);
    return I && isa<BinaryOperator, SelectInst>(I) && Depth < 4 &&
           any_of(I->operands(),
                  [&](Value *Op) { return fromLane(Op, Depth + 1); });
  }

public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    using namespace PatternMatch;
    bool Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *X, *C, *L, *R;
      int Step;
      if (match(&I, m_c_Add(m_Value(X), m_SExt(m_Value(C)))))
        Step = -1;
      else if (match(&I, m_c_Add(m_Value(X), m_ZExt(m_Value(C)))) ||
               match(&I, m_c_Add(m_Value(X),
                                 m_Select(m_Value(C), m_One(), m_Zero()))))
        Step = 1;
      else
        continue;
      if (!match(C, m_ICmp(m_Value(L), m_Value(R))) ||
          !(fromLane(L) || fromLane(R)))
        continue;
      IRBuilder<> B(&I);
      I.replaceAllUsesWith(B.CreateSelect(
          C, B.CreateAdd(X, ConstantInt::getSigned(X->getType(), Step)), X));
      I.eraseFromParent();
      Changed = true;
    }
    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

// Marks a short loop indexing a small local array for full unrolling, which turns
// the array into registers; the SPIR-V target has no such unroll preference.
class HipVulkanUnrollPrivateLoopsPass
    : public HipRequiredPassInfoMixin<HipVulkanUnrollPrivateLoopsPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    const DataLayout &DL = F.getDataLayout();
    auto &SE = AM.getResult<ScalarEvolutionAnalysis>(F);
    // The size limits are those of the AMDGPU target.
    auto IndexesSmallAlloca = [&](Instruction &I) {
      auto *G = dyn_cast<GetElementPtrInst>(&I);
      if (!G || G->hasAllConstantIndices())
        return false;
      auto *A = dyn_cast<AllocaInst>(getUnderlyingObject(G));
      auto Size = A ? A->getAllocationSize(DL) : std::nullopt;
      return Size && !Size->isScalable() && Size->getFixedValue() <= 960;
    };
    for (Loop *L : AM.getResult<LoopAnalysis>(F).getLoopsInPreorder()) {
      unsigned Trips = SE.getSmallConstantTripCount(L), Size = 0;
      bool Indexes = false;
      for (BasicBlock *BB : L->blocks()) {
        Size += BB->size();
        Indexes |= any_of(*BB, IndexesSmallAlloca);
      }
      if (L->isInnermost() && Indexes && Trips && uint64_t(Trips) * Size <= 2700)
        addStringMetadataToLoop(L, "llvm.loop.unroll.full", 1);
    }
    return PreservedAnalyses::all();
  }
};

// Fuses a*b+c where contraction is allowed, which Vulkan drivers do not do.
class HipVulkanFuseMulAddPass
    : public HipRequiredPassInfoMixin<HipVulkanFuseMulAddPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &) {
    // Erased last: in unreachable code a multiply can follow its use.
    SmallVector<Instruction *, 8> Dead;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      bool Sub = I.getOpcode() == Instruction::FSub;
      if ((!Sub && I.getOpcode() != Instruction::FAdd) || !I.hasAllowContract())
        continue;
      auto Mul = [](Value *V) -> BinaryOperator * {
        auto *M = dyn_cast<BinaryOperator>(V);
        bool Fusable = M && M->getOpcode() == Instruction::FMul &&
                       M->hasAllowContract() && M->hasOneUse();
        return Fusable ? M : nullptr;
      };
      unsigned Side = Mul(I.getOperand(0)) ? 0 : 1;
      BinaryOperator *M = Mul(I.getOperand(Side));
      if (!M)
        continue;
      IRBuilder<> B(&I);
      B.setFastMathFlags(I.getFastMathFlags() & M->getFastMathFlags());
      Value *X = M->getOperand(0), *Y = M->getOperand(1),
            *Z = I.getOperand(1 - Side);
      if (Sub && Side == 0) // a*b - c
        Z = B.CreateFNeg(Z);
      else if (Sub) // c - a*b
        X = B.CreateFNeg(X);
      Value *Fma = B.CreateIntrinsic(Intrinsic::fma, {I.getType()}, {X, Y, Z});
      Fma->takeName(&I);
      I.replaceAllUsesWith(Fma);
      I.eraseFromParent();
      Dead.push_back(M);
    }
    for (Instruction *M : Dead)
      M->eraseFromParent();
    return !Dead.empty() ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

static void addVulkanLinkTimePasses(ModulePassManager &MPM) {
#ifndef CHIP_KEEP_KERNEL_DEBUG_INFO
  MPM.addPass(HipStripDebugInfoPass());
#endif
  MPM.addPass(RemoveNoInlineOptNoneAttrsPass());
  MPM.addPass(HipEmitLoweredNamesPass());
  MPM.addPass(HipStripUsedIntrinsicsPass());
  MPM.addPass(HipVulkanLowerIndirectCallsPass());
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanRemoveEmptyLoopsPass()));
  MPM.addPass(HipAbortPass());
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanDropEmptyAsmPass()));
  MPM.addPass(HipVulkanLowerBuiltinsPass());
  MPM.addPass(HipVulkanLowerOpenCLBuiltinsPass());
  MPM.addPass(HipSharedAddrLocalInitPass());
  MPM.addPass(HipVulkanDefineDynamicSharedPass());
  // Internal helpers, weak ones included, can be inlined and then dropped, so
  // that kernels are the only users of the device globals that become their
  // arguments.
  MPM.addPass(InternalizePass([](const GlobalValue &GV) {
    if (const auto *F = dyn_cast<Function>(&GV))
      return F->getCallingConv() == CallingConv::SPIR_KERNEL;
    const auto *V = dyn_cast<GlobalVariable>(&GV);
    return V && V->isExternallyInitialized();
  }));
  MPM.addPass(HipVulkanInlinePointerFunctionsPass());
  MPM.addPass(AlwaysInlinerPass());
  MPM.addPass(ModuleInlinerWrapperPass(getInlineParams(1000)));
  MPM.addPass(
      createModuleToFunctionPassAdaptor(HipVulkanDropPrivateVolatilePass()));
  // printf needs its constant strings out of the -O0 argument spills.
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSplitFloatPairLoadsPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(SROAPass(SROAOptions::ModifyCFG)));
  MPM.addPass(
      createModuleToFunctionPassAdaptor(HipVulkanUnrollPrivateLoopsPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(
      LoopUnrollPass(LoopUnrollOptions(3, /*OnlyWhenForced=*/true))));
  MPM.addPass(createModuleToFunctionPassAdaptor(SROAPass(SROAOptions::ModifyCFG)));
  MPM.addPass(
      createModuleToFunctionPassAdaptor(HipVulkanSplitPointerVectorsPass()));
  MPM.addPass(HipVulkanLowerPrintfPass());
  MPM.addPass(GlobalDCEPass());
  MPM.addPass(HipVulkanExposeStaticGlobalsPass());
  MPM.addPass(HipVulkanFoldPointerGlobalsPass());
  MPM.addPass(HipVulkanDropUnusedAbortFlagPass());
  MPM.addPass(HipGlobalVariablesPass());
  MPM.addPass(HipVulkanLowerOpenCLBuiltinsPass()); // Used by its shadow kernels.
  MPM.addPass(HipVulkanSplitPointerFieldsPass());
  MPM.addPass(HipVulkanPrivatizeConstantsPass());
  MPM.addPass(createModuleToFunctionPassAdaptor(SROAPass(SROAOptions::ModifyCFG)));
  MPM.addPass(
      createModuleToFunctionPassAdaptor(HipVulkanForwardLocalPointersPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanFoldPtrIntPairsPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanPointerTablesPass()));
  MPM.addPass(HipVulkanSharedPointerSlotsPass());
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSharedIntToPtrPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(InferAddressSpacesPass(4u)));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanResolveAddrSpaceCastsPass()));
  // Vulkan has no 8 or 16 bit atomics on buffers.
  MPM.addPass(createModuleToFunctionPassAdaptor(HipLowerSubwordAtomicsPass()));
  // Before the retype, which cannot follow a pointer phi.
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSharedNullPointerPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSplitSharedSelectPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSplitPhiAccessesPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanExpandMemTransfersPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipLowerMemsetPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSplitBufferChoicesPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSplitMixedPointersPass()));
  // Before the retype, which gives its compare-and-swap loops integer storage.
  MPM.addPass(HipVulkanLockSharedFloatAtomicsPass());
  // A local nothing reads can still hold a shared pointer, which blocks the retype.
  MPM.addPass(createModuleToFunctionPassAdaptor(DSEPass()));
  MPM.addPass(HipVulkanRetypeArraysPass());
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSpeculateSelectLoadsPass()));
  // A dead ptrtoint of a local's address keeps SROA from splitting it.
  MPM.addPass(createModuleToFunctionPassAdaptor(DCEPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(SROAPass(SROAOptions::ModifyCFG)));
  // SROA leaves the integer bits of split pointer fields dead.
  MPM.addPass(createModuleToFunctionPassAdaptor(DCEPass()));
  // Devices need not support floating-point atomic min/max (the B570 has none
  // for double).
  MPM.addPass(createModuleToFunctionPassAdaptor(HipLowerFPAtomicMinMaxPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanPreciseDivPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanFuseMulAddPass()));
  // A Volatile memory operand does not make another invocation's store visible
  // under the GLSL450 memory model, so volatile becomes a relaxed atomic.
  MPM.addPass(createModuleToFunctionPassAdaptor(HipLowerVolatileAccessesPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanAtomicLoadStorePass()));
  MPM.addPass(InternalizePass([](const GlobalValue &GV) {
    const auto *F = dyn_cast<Function>(&GV);
    return F && F->getCallingConv() == CallingConv::SPIR_KERNEL;
  }));
  MPM.addPass(GlobalDCEPass());
  MPM.addPass(HipDropUnusedGlobalsPass());
  MPM.addPass(HipVulkanDropDeadHiddenArgsPass());
  // Before the pass below, whose buffer is per slice.
  MPM.addPass(HipVulkanSliceArgPass());
  MPM.addPass(HipVulkanLocalMemoryPass());
  // WORKAROUND(CHIP-SPV/chipStar#1738, no upstream report): the SPIR-V
  // structurizer emits invalid SPIR-V for unstructured loops; StructurizeCFG,
  // which takes no switches, shapes them first. See
  // CanaryVulkanStructurizerSelectionMerge.
  MPM.addPass(createModuleToFunctionPassAdaptor(LowerSwitchPass()));
  // WORKAROUND(CHIP-SPV/chipStar#1738, no upstream report): the structurizer
  // leaves a selection through an unstructured exit when two paths share an
  // exit block and another ends the function. Remove when
  // CanaryVulkanStructurizerExitGuard fires.
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSingleExitPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanEndlessLoopExitPass()));
  // StructurizeCFG miscompiles a loop with several exits (mr-hip); give each
  // loop one exit first, as AMDGPU does.
  MPM.addPass(createModuleToFunctionPassAdaptor(FixIrreduciblePass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(UnifyLoopExitsPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(StructurizeCFGPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanFoldConstantsPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanLowerSRemPass()));
  // A pointer stored to a local nothing reads has no logical SPIR-V form.
  MPM.addPass(createModuleToFunctionPassAdaptor(DSEPass()));
  // Last, so that nothing folds the slot away.
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanIntToPtrPass()));
  MPM.addPass(createModuleToFunctionPassAdaptor(HipVulkanSelectLaneStepPass()));
}
#endif

// Runs the Vulkan pipeline for the shadervulkan environment and the OpenCL one
// otherwise; the module is not known when the pipeline is built.
class HipPostLinkPipelinePass
    : public HipRequiredPassInfoMixin<HipPostLinkPipelinePass> {
  ModulePassManager OpenCL, Vulkan;

public:
  HipPostLinkPipelinePass() {
    addFullLinkTimePasses(OpenCL);
#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
    addVulkanLinkTimePasses(Vulkan);
#endif
  }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM) {
#ifdef CHIP_USE_NATIVE_VULKAN_SPIRV
    if (Triple(M.getTargetTriple()).getEnvironmentName() == "shadervulkan")
      return Vulkan.run(M, AM);
#endif
    return OpenCL.run(M, AM);
  }
};

#if LLVM_VERSION_MAJOR < 14
#define PASS_ID "hip-link-time-passes"
#else
#define PASS_ID "hip-post-link-passes"
#endif

extern "C" ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "hip-passes", LLVM_VERSION_STRING,
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == PASS_ID) {
                    MPM.addPass(HipPostLinkPipelinePass());
                    return true;
                  }
                  // Register IR-only validation pass as standalone (legacy - use hip-verify instead)
                  if (Name == "ir-validate") {
                    MPM.addPass(HipVerifyPass("IR validation"));
                    return true;
                  }
                  // Register separate SPIR-V validation pass as standalone (legacy - use hip-verify instead)
                  if (Name == "spirv-validate") {
                    MPM.addPass(HipVerifyPass("SPIR-V validation"));
                    return true;
                  }
                  // Register merged IR+SPIR-V validation pass as standalone (legacy - use hip-verify instead)
                  if (Name == "ir-spirv-validate") {
                    MPM.addPass(HipVerifyPass("IR+SPIR-V validation"));
                    return true;
                  }
                  // Register the overflow intrinsic lowering as standalone,
                  // which makes it directly testable with opt.
                  if (Name == "hip-lower-overflow-intrinsics") {
                    MPM.addPass(HipLowerOverflowIntrinsicsPass());
                    return true;
                  }
                  // Same for the pointer-vector lowering, so the workaround
                  // in #1577 can be tested with opt directly.
                  if (Name == "hip-lower-pointer-vectors") {
                    MPM.addPass(HipLowerPointerVectorsPass());
                    return true;
                  }
                  // Register the 8 and 16 bit atomic lowering as standalone,
                  // which makes it directly testable with opt.
                  if (Name == "hip-lower-subword-atomics") {
                    MPM.addPass(createModuleToFunctionPassAdaptor(
                        HipLowerSubwordAtomicsPass()));
                    return true;
                  }
                  // Register the volatile access lowering as standalone,
                  // which makes it directly testable with opt.
                  if (Name == "hip-lower-volatile-accesses") {
                    MPM.addPass(createModuleToFunctionPassAdaptor(
                        HipLowerVolatileAccessesPass()));
                    return true;
                  }
                  // Register the vtable function pointer address space pass
                  // as standalone, which makes it directly testable with opt.
                  if (Name == "hip-function-pointer-as") {
                    MPM.addPass(HipFunctionPointerASPass());
                    return true;
                  }
                  // Register the hint intrinsic lowering as standalone,
                  // which makes it directly testable with opt.
                  if (Name == "hip-lower-hint-intrinsics") {
                    MPM.addPass(HipLowerHintIntrinsicsPass());
                    return true;
                  }
                  // Standalone registration so opt can test the pass directly.
                  if (Name == "hip-tex-lowering") {
                    MPM.addPass(HipTextureLoweringPass());
                    return true;
                  }
                  // Register SPIR-V function reorder pass as standalone
                  if (Name == "hip-spirv-function-reorder") {
                    MPM.addPass(HipSpirvFunctionReorderPass());
                    return true;
                  }
                  // Register unified HipVerify pass
                  if (Name == "hip-verify") {
                    MPM.addPass(HipVerifyPass());
                    return true;
                  }
                  return false;
                });
          }};
}
