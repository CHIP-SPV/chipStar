; The shapes LLVM 22+ -O2 builds from a portable 64x64 multiply (four 32-bit
; partial products, as in {fmt}'s umul128), taken from ffmt's float formatting.
;
; Neither SPIR-V path accepts i128: llvm-spirv reports "InvalidBitWidth: Invalid
; bit width in input: 128", the in-tree backend demands
; SPV_ALTERA_arbitrary_precision_integers. hip-lower-wide-mul must rewrite all
; of these so no i128 survives.

target triple = "spirv64"

; Upper half: trunc (lshr (mul (zext a), (zext b)), 64).
define spir_kernel void @mulhi(ptr %x, ptr %y, ptr %out) {
entry:
  %a = load i64, ptr %x, align 8
  %b = load i64, ptr %y, align 8
  %za = zext i64 %a to i128
  %zb = zext i64 %b to i128
  %p = mul nuw i128 %zb, %za
  %s = lshr i128 %p, 64
  %h = trunc nuw i128 %s to i64
  store i64 %h, ptr %out, align 8
  ret void
}

; Constant operand and a shift past 64: n / 1000 as (n * (2^71 / 1000)) >> 71.
define spir_kernel void @div1000(ptr %x, ptr %out) {
entry:
  %n = load i64, ptr %x, align 8
  %zn = zext i64 %n to i128
  %p = mul nuw nsw i128 %zn, 2361183241434822607
  %s = lshr i128 %p, 71
  %q = trunc nuw nsw i128 %s to i64
  store i64 %q, ptr %out, align 8
  ret void
}

; One shift with two truncs, and a test of bits 64..95.
define spir_kernel void @upper96(ptr %x, ptr %y, ptr %out32, ptr %out64, ptr %flag) {
entry:
  %a = load i64, ptr %x, align 8
  %b = load i64, ptr %y, align 8
  %za = zext i64 %a to i128
  %zb = zext i64 %b to i128
  %p = mul nuw i128 %zb, %za
  %s = lshr i128 %p, 96
  %t32 = trunc nuw i128 %s to i32
  %t64 = trunc nuw nsw i128 %s to i64
  %m = and i128 %p, 79228162495817593519834398720
  %nz = icmp ne i128 %m, 0
  store i32 %t32, ptr %out32, align 4
  store i64 %t64, ptr %out64, align 8
  %f = zext i1 %nz to i8
  store i8 %f, ptr %flag, align 1
  ret void
}

; Both halves of one product.
define spir_kernel void @full(ptr %x, ptr %y, ptr %lo, ptr %hi) {
entry:
  %a = load i64, ptr %x, align 8
  %b = load i64, ptr %y, align 8
  %za = zext i64 %a to i128
  %zb = zext i64 %b to i128
  %p = mul i128 %zb, %za
  %l = trunc i128 %p to i64
  %s = lshr i128 %p, 64
  %h = trunc i128 %s to i64
  store i64 %l, ptr %lo, align 8
  store i64 %h, ptr %hi, align 8
  ret void
}
