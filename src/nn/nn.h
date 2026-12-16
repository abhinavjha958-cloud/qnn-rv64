#pragma once
#include <stdint.h>

/* Engine opcodes (must match scripts/export_model.py) */
enum { OP_CONV = 0, OP_DW = 1, OP_ADD = 2, OP_AVGPOOL = 3, OP_FC = 4, OP_SOFTMAX = 5 };

/* One layer of the statically compiled network. Offsets: *_off into the
 * weight blob (w/b/bf/rq) or the activation arena (in/in2/out). */
typedef struct {
  int32_t op, kh, kw, stride, pad_t, pad_l;
  int32_t ih, iw, ic, oh, ow, oc;
  int32_t kpad;                       /* GEMM K (kh*kw*ic rounded up to 8) */
  int32_t in_off, in2_off, out_off;
  int32_t w_off, w2_off, b_off, bf_off, rq_off;
  int32_t in_zp, in2_zp, out_zp;
  int32_t act_min, act_max;
  int32_t m1, s1, m2, s2, mo, so;     /* ADD: input/output multipliers; SOFTMAX: beta mult/shift, diff_min */
  uint32_t golden;                    /* FNV-1a of the reference (TFLite) output tensor */
  uint32_t macs;
} layer_t;

/* Kernel entry points (one implementation per build configuration). */
typedef struct {
  const layer_t *L;
  const int8_t *in, *in2;
  int8_t *out;
  const int8_t *w, *w2;               /* original / GEMM-padded weights */
  const int32_t *b, *bf;              /* original / zero-point-folded bias */
  const uint64_t *rq;                 /* packed per-channel requant params */
  int8_t *scratch;                    /* im2col buffer */
} kargs_t;

void k_conv(const kargs_t *a);       /* CONV_2D (1x1 and KxK) */
void k_dw(const kargs_t *a);         /* DEPTHWISE_CONV_2D */
void k_fc(const kargs_t *a);         /* FULLY_CONNECTED */
void k_add(const kargs_t *a);        /* ADD (residual) */
void k_avgpool(const kargs_t *a);    /* global AVERAGE_POOL_2D */
void k_softmax(const kargs_t *a);    /* SOFTMAX (gemmlowp fixed point) */

extern const char *const cfg_name;
