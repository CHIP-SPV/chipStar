//===- HipLowerMemset.cpp -------------------------------------------------===//
//
// Part of the chipStar Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Expand llvm.memset intrinsics except small constant ones to loops
// (those are left to the SPIR-V producer) before handing the bitcode to
// llvm-spirv translator. The translator expands memset intrinsics to an
// emulation function with a name encoding the destination pointer type
// (e.g. "spirv.spirv.llvm_memset_p0_i32..."). During reverse translation,
// llvm-spirv attempts to recreate the original memset intrinsic which can be
// incorrect if we are jumping from opaque pointer world to typed pointer world
// or vice versa. LLVM module verification may fail with the following message:
//
//   Fails to verify module: Intrinsic name not mangled correctly for
//   type arguments!
//
// This issue has been filed here:
// https://github.com/KhronosGroup/SPIRV-LLVM-Translator/issues/2128
//
// llvm.memcpy does not have this issue as it gets translated to actual SPIR-V
// instruction (OpCopyMemorySized).
//
// (c) 2023 Henry Linjamäki / Intel
//===----------------------------------------------------------------------===//
#include "HipLowerMemset.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/TargetParser/Triple.h>
#include "PassPluginCompat.h"
#include "chipStarConfig.hh"
#include <llvm/Transforms/Utils/LowerMemIntrinsics.h>

using namespace llvm;

// WORKAROUND(CHIP-SPV/chipStar#2131, Arm Mali driver: not reported): Mali-G52
// miscompiles the translator's lowering of small constant memsets. Remove when
// no supported Mali driver needs it.
#ifdef CHIP_MALI_GPU_WORKAROUNDS
static constexpr bool ExpandAll = true;
#else
static constexpr bool ExpandAll = false;
#endif

static bool zeroWholeVariable(MemSetInst *MemSet) {
  auto *Val = dyn_cast<ConstantInt>(MemSet->getValue());
  auto *Len = dyn_cast<ConstantInt>(MemSet->getLength());
  if (!Val || !Val->isZero() || !Len || MemSet->isVolatile())
    return false;
  auto *GV = dyn_cast<GlobalVariable>(MemSet->getDest()->stripPointerCasts());
  const DataLayout &DL = MemSet->getModule()->getDataLayout();
  if (!GV || DL.getTypeAllocSize(GV->getValueType()) != Len->getZExtValue())
    return false;
  IRBuilder<> B(MemSet);
  B.CreateAlignedStore(Constant::getNullValue(GV->getValueType()), GV,
                       MemSet->getDestAlign());
  return true;
}

// Byte stores would make an array of words a byte array (see
// HipVulkanRetypeArraysPass), so set aligned memory four bytes at a time.
static bool storeWords(MemSetInst *MemSet) {
  Value *Len = MemSet->getLength();
  const DataLayout &DL = MemSet->getModule()->getDataLayout();
  if (MemSet->isVolatile() || MemSet->getDestAlign().valueOrOne() < 4 ||
      computeKnownBits(Len, DL).countMinTrailingZeros() < 2)
    return false;
  IRBuilder<> B(MemSet);
  Value *Word = B.CreateMul(B.CreateZExt(MemSet->getValue(), B.getInt32Ty()),
                            B.getInt32(0x01010101));
  Value *Words = B.CreateLShr(B.CreateZExtOrTrunc(Len, B.getInt64Ty()), 2);
  Value *Any = B.CreateICmpNE(Words, B.getInt64(0));
  BasicBlock *Pre = MemSet->getParent();
  BasicBlock *Exit = Pre->splitBasicBlock(MemSet->getIterator());
  BasicBlock *Loop = BasicBlock::Create(B.getContext(), "memset.words",
                                        Pre->getParent(), Exit);
  Pre->getTerminator()->eraseFromParent();
  B.SetInsertPoint(Pre);
  B.CreateCondBr(Any, Loop, Exit);
  B.SetInsertPoint(Loop);
  PHINode *I = B.CreatePHI(B.getInt64Ty(), 2);
  I->addIncoming(B.getInt64(0), Pre);
  B.CreateAlignedStore(
      Word, B.CreateInBoundsGEP(B.getInt32Ty(), MemSet->getDest(), I), Align(4));
  Value *Next = B.CreateAdd(I, B.getInt64(1));
  I->addIncoming(Next, Loop);
  B.CreateCondBr(B.CreateICmpULT(Next, Words), Loop, Exit);
  return true;
}

static bool lowerMemsets(Function &F) {
  SmallPtrSet<MemSetInst *, 8> WorkList;
  // Vulkan's logical pointers cannot take a memset; expand them all.
  bool Vulkan = Triple(F.getParent()->getTargetTriple()).getEnvironmentName() ==
                "shadervulkan";
  bool All = ExpandAll || Vulkan;
  for (auto &BB : F)
    for (auto &I : BB)
      if (auto *MemSet = dyn_cast<MemSetInst>(&I)) {
        // Small constant memsets are lowered natively by the SPIR-V producer.
        auto *Len = dyn_cast<ConstantInt>(MemSet->getLength());
        if (All || MemSet->getIntrinsicID() != Intrinsic::memset ||
            !isa<ConstantInt>(MemSet->getValue()) || !Len ||
            Len->getValue().ugt(256) || Len->isZero())
          WorkList.insert(MemSet);
      }

  for (auto *MemSet : WorkList) {
    // Logical SPIR-V cannot store bytes into a typed global; zero it whole.
    if (Vulkan && (zeroWholeVariable(MemSet) || storeWords(MemSet))) {
      MemSet->eraseFromParent();
      continue;
    }
    expandMemSetAsLoop(MemSet);
    MemSet->eraseFromParent();
  }

  return !WorkList.empty();
}

PreservedAnalyses HipLowerMemsetPass::run(Function &F,
                                          FunctionAnalysisManager &AM) {
  return lowerMemsets(F) ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

#ifndef CHIP_COMBINED_PASS_PLUGIN
extern "C" ::llvm::PassPluginLibraryInfo LLVM_ATTRIBUTE_WEAK
llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "hip-lower-memset", LLVM_VERSION_STRING,
          [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, FunctionPassManager &FPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                  if (Name == "hip-lower-memset") {
                    FPM.addPass(HipLowerMemsetPass());
                    return true;
                  }
                  return false;
                });
          }};
}
#endif // CHIP_COMBINED_PASS_PLUGIN
