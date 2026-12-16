/* Golden reference semantics of the Xqnn instructions.
 * Shared verbatim by the Spike extension (C++) and the bare-metal software
 * reference / B0-B1 kernels (C), so there is exactly one definition. */
#ifndef XQNN_REF_H
#define XQNN_REF_H
#include <stdint.h>

#ifdef __cplusplus
#define XQ_INLINE static inline
#else
#define XQ_INLINE static inline __attribute__((always_inline))
#endif

/* qmac8: 8 x (int8*int8) summed into a 32-bit accumulator, result sign-extended to 64. */
XQ_INLINE int64_t xqnn_qmac8_ref(int64_t acc, uint64_t a, uint64_t w)
{
  int32_t sum = (int32_t)(uint32_t)acc;
  for (int i = 0; i < 8; i++) {
    int8_t ai = (int8_t)(a >> (8 * i));
    int8_t wi = (int8_t)(w >> (8 * i));
    sum = (int32_t)((uint32_t)sum + (uint32_t)((int32_t)ai * (int32_t)wi));
  }
  return (int64_t)sum;
}

/* gemmlowp SaturatingRoundingDoublingHighMul */
XQ_INLINE int32_t xqnn_srdhm(int32_t a, int32_t b)
{
  if (a == b && a == INT32_MIN) return INT32_MAX;
  int64_t ab = (int64_t)a * (int64_t)b;
  int64_t nudge = ab >= 0 ? (1LL << 30) : (1 - (1LL << 30));
  int64_t t = ab + nudge;
  /* division truncating toward zero by 2^31 */
  int64_t q = t >= 0 ? (t >> 31) : -((-t) >> 31);
  return (int32_t)q;
}

/* gemmlowp RoundingDivideByPOT */
XQ_INLINE int32_t xqnn_rdbpot(int32_t x, int e)
{
  int32_t mask = (int32_t)((1LL << e) - 1);
  int32_t rem = x & mask;
  int32_t thr = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> e) + (rem > thr ? 1 : 0);
}

XQ_INLINE int64_t xqnn_qrequant_ref(int64_t acc64, uint64_t prm)
{
  int32_t acc = (int32_t)(uint32_t)acc64;
  int32_t mult = (int32_t)(uint32_t)prm;
  int shift = (int8_t)(prm >> 32);
  int32_t zp = (int16_t)(prm >> 40);
  int64_t y;
  if ((prm >> 56) & 1) {
    /* single rounding (TFLITE_SINGLE_ROUNDING): (acc*M + 2^(30-s)) >> (31-s) */
    int tot = 31 - shift;
    if (tot < 1) tot = 1;
    if (tot > 62) tot = 62;
    y = ((int64_t)acc * (int64_t)mult + (1LL << (tot - 1))) >> tot;
  } else {
    /* double rounding (TFLite default / gemmlowp): SRDHM then RDBPOT */
    int ls = shift > 0 ? shift : 0;
    int rs = shift > 0 ? 0 : -shift;
    int32_t x = (int32_t)((uint32_t)acc << ls);
    x = xqnn_srdhm(x, mult);
    y = xqnn_rdbpot(x, rs > 31 ? 31 : rs);
  }
  y += zp;
  if (y < -128) y = -128;
  if (y > 127) y = 127;
  return y;
}

XQ_INLINE uint64_t xqnn_pack_rq(int32_t mult, int shift, int zp, int single_round)
{
  return (uint64_t)(uint32_t)mult | ((uint64_t)(uint8_t)(int8_t)shift << 32) |
         ((uint64_t)(uint16_t)(int16_t)zp << 40) | ((uint64_t)(single_round & 1) << 56);
}
#endif
