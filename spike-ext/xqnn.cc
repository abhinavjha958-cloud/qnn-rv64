// Xqnn: custom quantized-NN instructions for Spike (RV64).
//
// Both instructions use the custom-0 major opcode (0x0B), R-type layout.
//
//   qmac8    rd, rs1, rs2   funct7=0000000 funct3=000
//     rd <- sext32( rd[31:0] + sum_{i=0..7} sext8(rs1[8i+7:8i]) * sext8(rs2[8i+7:8i]) )
//     8 signed INT8 x INT8 MACs into a 32-bit accumulator held in rd (rd is a source too).
//
//   qrequant rd, rs1, rs2   funct7=0000000 funct3=001
//     rs1[31:0]  : int32 accumulator (bias already added)
//     rs2[31:0]  : int32 Q31 multiplier M (TFLite quantized_multiplier)
//     rs2[39:32] : int8  shift s (s>0: left shift, s<0: right shift; TFLite convention)
//     rs2[55:40] : int16 output zero point Z
//     rs2[56]    : rounding mode R (0 = double rounding, 1 = single rounding)
//     rs2[63:57] : reserved (0)
//     R=0: rd <- sext( sat_int8( RDBPOT( SRDHM(acc << max(s,0), M), max(-s,0) ) + Z ) )
//     R=1: rd <- sext( sat_int8( (acc*M + 2^(30-s)) >> (31-s) + Z ) )
//     Bit-exact with TFLite MultiplyByQuantizedMultiplier in its default (double
//     rounding) and TFLITE_SINGLE_ROUNDING builds. See xqnn_ref.h.

#include "insn_macros.h"
#include "extension.h"
#include "decode_macros.h"
#include "xqnn_ref.h"

#define XQNN_OPC   0x0000000Bu
#define XQNN_MASK  0xFE00707Fu   // funct7 | funct3 | opcode
#define MATCH_QMAC8    (XQNN_OPC | (0u << 12))
#define MATCH_QREQUANT (XQNN_OPC | (1u << 12))

static reg_t exec_qmac8(processor_t* p, insn_t insn, reg_t pc)
{
  state_t* s = p->get_state();
  uint64_t a = s->XPR[insn.rs1()];
  uint64_t w = s->XPR[insn.rs2()];
  int64_t acc = (int64_t)s->XPR[insn.rd()];
  s->XPR.write(insn.rd(), (reg_t)xqnn_qmac8_ref(acc, a, w));
  return pc + 4;
}

static reg_t exec_qrequant(processor_t* p, insn_t insn, reg_t pc)
{
  state_t* s = p->get_state();
  int64_t acc = (int64_t)s->XPR[insn.rs1()];
  uint64_t prm = s->XPR[insn.rs2()];
  s->XPR.write(insn.rd(), (reg_t)xqnn_qrequant_ref(acc, prm));
  return pc + 4;
}

struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rd()]; }
} xq_rd;
struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rs1()]; }
} xq_rs1;
struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rs2()]; }
} xq_rs2;

class xqnn_t : public extension_t
{
 public:
  const char* name() const override { return "xqnn"; }

  std::vector<insn_desc_t> get_instructions(const processor_t &) override {
    return {
      {MATCH_QMAC8, XQNN_MASK,
       exec_qmac8, exec_qmac8, exec_qmac8, exec_qmac8,
       exec_qmac8, exec_qmac8, exec_qmac8, exec_qmac8},
      {MATCH_QREQUANT, XQNN_MASK,
       exec_qrequant, exec_qrequant, exec_qrequant, exec_qrequant,
       exec_qrequant, exec_qrequant, exec_qrequant, exec_qrequant},
    };
  }

  std::vector<disasm_insn_t *> get_disasms(const processor_t *) override {
    return {
      new disasm_insn_t("qmac8", MATCH_QMAC8, XQNN_MASK, {&xq_rd, &xq_rs1, &xq_rs2}),
      new disasm_insn_t("qrequant", MATCH_QREQUANT, XQNN_MASK, {&xq_rd, &xq_rs1, &xq_rs2}),
    };
  }
};

REGISTER_EXTENSION(xqnn, []() { static xqnn_t ext; return &ext; })
