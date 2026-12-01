//===- HipLowerWideMul.cpp ------------------------------------------------===//
//
// Part of the chipStar Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// WORKAROUND(CHIP-SPV/chipStar#2611, llvm/llvm-project (not yet reported)):
// rewrites the halves of a 64x64->128-bit multiply into 64-bit operations.
// Remove once AggressiveInstCombine's foldMulHigh (added in
// llvm/llvm-project#168396) no longer forms i128 for targets without it, or
// once SPIR-V emission and IGC handle i128 correctly.
//
// Why: from LLVM 22 on, the -O2 pipeline recognizes the portable way of
// computing the upper half of a 64x64 product from four 32-bit partial
// products, and rewrites it as
//
//   %p = mul i128 (zext i64 %a), (zext i64 %b)
//   %h = trunc i128 (lshr i128 %p, 64) to i64
//
// 128-bit integers are outside the OpenCL SPIR-V environment: llvm-spirv
// rejects them with "InvalidBitWidth: Invalid bit width in input: 128" and the
// in-tree backend demands SPV_ALTERA_arbitrary_precision_integers. IGC
// (2.11.43 and 2.34.4) knows that extension only as
// SPV_INTEL_arbitrary_precision_integers, and with it returns 0 for the upper
// half of such a multiply. So the i128 must not reach SPIR-V at all.
//
// The upper half becomes OpenCL mul_hi (_Z6mul_himm), which is what chipStar's
// __umul64hi already calls (#1312), and the lower half becomes a 64-bit mul.
// Rewritten uses: a trunc (lower half), an lshr by 64..127 whose users are all
// truncs (upper half, shifted by the rest), and an and with a mask above bit
// 64 whose users are all equality tests against zero. A multiply with any
// other user, or whose operands are not 64-bit values or constants, is left
// alone. The pass must run after the optimization pipeline, which would
// re-form the i128 multiply from the 64-bit pieces.
//
// Copyright (c) 2026 chipStar developers
//===----------------------------------------------------------------------===//

#include "HipLowerWideMul.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"

#define PASS_NAME "hip-lower-wide-mul"
#define DEBUG_TYPE PASS_NAME

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {

/// True if V is a zero-extended value of at most 64 bits or a constant that
/// fits in 64 bits.
static bool isNarrow(Value *V) {
  Value *X = nullptr;
  if (match(V, m_ZExt(m_Value(X))))
    return X->getType()->getIntegerBitWidth() <= 64;
  auto *C = dyn_cast<ConstantInt>(V);
  return C && C->getValue().getActiveBits() <= 64;
}

/// The 64-bit value of an operand accepted by isNarrow.
static Value *narrow(Value *V, IRBuilder<> &B) {
  Value *X = nullptr;
  if (match(V, m_ZExt(m_Value(X))))
    return B.CreateZExt(X, B.getInt64Ty());
  return B.getInt64(cast<ConstantInt>(V)->getZExtValue());
}

/// One use of the i128 multiply that 64-bit values can replace.
struct Use128 {
  enum Kind { Low, HighShift, HighTest } K;
  Instruction *I;  // the trunc, lshr or and that uses the multiply
  uint64_t Amount; // shift past bit 64, or the mask shifted down by 64
};

/// Classifies one user of the multiply, or returns false if it reads the
/// value in a way 64-bit halves cannot express.
static bool classify(User *U, Use128 &Out) {
  auto *I = cast<Instruction>(U);
  if (auto *T = dyn_cast<TruncInst>(I)) {
    Out = {Use128::Low, T, 0};
    return T->getType()->getIntegerBitWidth() <= 64;
  }
  const APInt *C = nullptr;
  if (match(I, m_LShr(m_Value(), m_APInt(C)))) {
    if (C->ult(64) || C->uge(128))
      return false;
    for (User *UU : I->users())
      if (!isa<TruncInst>(UU) || UU->getType()->getIntegerBitWidth() > 64)
        return false;
    Out = {Use128::HighShift, I, C->getZExtValue() - 64};
    return true;
  }
  if (match(I, m_And(m_Value(), m_APInt(C)))) {
    if (C->countr_zero() < 64)
      return false;
    for (User *UU : I->users()) {
      CmpPredicate P;
      if (!match(UU, m_ICmp(P, m_Specific(I), m_Zero())) ||
          !ICmpInst::isEquality(P))
        return false;
    }
    Out = {Use128::HighTest, I, C->lshr(64).getZExtValue()};
    return true;
  }
  return false;
}

static bool lowerMul(BinaryOperator *Mul, FunctionCallee MulHi) {
  if (!isNarrow(Mul->getOperand(0)) || !isNarrow(Mul->getOperand(1)))
    return false;
  SmallVector<Use128, 4> Uses;
  for (User *U : Mul->users()) {
    Use128 Use;
    if (!classify(U, Use))
      return false;
    Uses.push_back(Use);
  }

  IRBuilder<> B(Mul);
  Value *A = narrow(Mul->getOperand(0), B);
  Value *Bv = narrow(Mul->getOperand(1), B);
  Value *Lo = nullptr;
  Value *Hi = nullptr;
  for (const Use128 &Use : Uses) {
    if (Use.K == Use128::Low) {
      if (!Lo)
        Lo = B.CreateMul(A, Bv, "widemul.lo");
      continue;
    }
    if (!Hi) {
      CallInst *Call = B.CreateCall(MulHi, {A, Bv}, "widemul.hi");
      Call->setCallingConv(CallingConv::SPIR_FUNC);
      Hi = Call;
    }
  }

  for (const Use128 &Use : Uses) {
    B.SetInsertPoint(Use.I);
    if (Use.K == Use128::Low) {
      Use.I->replaceAllUsesWith(B.CreateTrunc(Lo, Use.I->getType()));
    } else if (Use.K == Use128::HighShift) {
      Value *V =
          Use.Amount == 0 ? Hi : B.CreateLShr(Hi, Use.Amount, "widemul.hi.shr");
      for (User *UU : make_early_inc_range(Use.I->users())) {
        auto *T = cast<TruncInst>(UU);
        B.SetInsertPoint(T);
        T->replaceAllUsesWith(B.CreateTrunc(V, T->getType()));
        T->eraseFromParent();
      }
    } else {
      Value *Masked = B.CreateAnd(Hi, Use.Amount, "widemul.hi.mask");
      for (User *UU : make_early_inc_range(Use.I->users())) {
        auto *Cmp = cast<ICmpInst>(UU);
        B.SetInsertPoint(Cmp);
        Cmp->replaceAllUsesWith(
            B.CreateICmp(Cmp->getPredicate(), Masked, B.getInt64(0)));
        Cmp->eraseFromParent();
      }
    }
    Use.I->eraseFromParent();
  }

  Value *Op0 = Mul->getOperand(0);
  Value *Op1 = Mul->getOperand(1);
  Mul->eraseFromParent();
  for (Value *Op : {Op0, Op1})
    if (auto *I = dyn_cast<Instruction>(Op); I && I->use_empty())
      I->eraseFromParent();
  return true;
}

} // namespace

PreservedAnalyses HipLowerWideMulPass::run(Module &M,
                                           ModuleAnalysisManager &AM) {
  Type *I64 = Type::getInt64Ty(M.getContext());
  FunctionCallee MulHi = M.getOrInsertFunction("_Z6mul_himm", I64, I64, I64);
  if (auto *F = dyn_cast<Function>(MulHi.getCallee()))
    F->setCallingConv(CallingConv::SPIR_FUNC);

  SmallVector<BinaryOperator *, 8> Worklist;
  for (Function &F : M)
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (I.getOpcode() == Instruction::Mul && I.getType()->isIntegerTy(128))
          Worklist.push_back(cast<BinaryOperator>(&I));

  bool Changed = false;
  for (BinaryOperator *Mul : Worklist)
    Changed |= lowerMul(Mul, MulHi);

  Function *F = M.getFunction("_Z6mul_himm");
  if (F && F->use_empty())
    F->eraseFromParent();

  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
