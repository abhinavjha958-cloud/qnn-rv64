/* Xqnn custom instructions as C intrinsics.
 *
 * The GNU assembler's `.insn r OPCODE, FUNCT3, FUNCT7, rd, rs1, rs2` directive
 * emits an arbitrary R-type encoding, so no binutils/GCC modification is needed.
 *   qmac8    : opcode 0x0B (custom-0), funct3 0, funct7 0
 *   qrequant : opcode 0x0B (custom-0), funct3 1, funct7 0
 *
 * CFG selects the build configuration:
 *   0 = B0 baseline RV64IMC, 1 = B1 SW-optimized RV64IMC,
 *   2 = X1 (+qmac8), 3 = X2 (+qmac8 +qrequant)
 */
#pragma once
#include <stdint.h>
#include "../../spike-ext/xqnn_ref.h"

#ifndef CFG
#define CFG 0
#endif
#define USE_QMAC8 (CFG >= 2)
#define USE_QREQUANT (CFG >= 3)

#if defined(__riscv)
static inline __attribute__((always_inline)) int64_t qmac8_hw(int64_t acc, uint64_t a, uint64_t w)
{
  asm volatile(".insn r 0x0B, 0x0, 0x00, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(w));
  return acc;
}
static inline __attribute__((always_inline)) int64_t qrequant_hw(int64_t acc, uint64_t prm)
{
  int64_t r;
  asm volatile(".insn r 0x0B, 0x1, 0x00, %0, %1, %2" : "=r"(r) : "r"(acc), "r"(prm));
  return r;
}
#else /* host build: fall back to the reference semantics */
#define qmac8_hw xqnn_qmac8_ref
#define qrequant_hw xqnn_qrequant_ref
#endif

#if USE_QMAC8
#define QMAC8(acc, a, w) qmac8_hw((acc), (a), (w))
#else
#define QMAC8(acc, a, w) xqnn_qmac8_ref((acc), (a), (w))
#endif

#if USE_QREQUANT
#define REQUANT(acc, prm) ((int8_t)qrequant_hw((acc), (prm)))
#else
#define REQUANT(acc, prm) ((int8_t)xqnn_qrequant_ref((acc), (prm)))
#endif

static inline __attribute__((always_inline)) uint64_t ld64(const int8_t *p)
{
  return *(const uint64_t *)(const void *)p;
}
