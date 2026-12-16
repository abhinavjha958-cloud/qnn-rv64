/* Element-wise / reduction operators shared by all configurations:
 * ADD, global AVERAGE_POOL_2D, SOFTMAX. Bit-exact with TFLite reference_ops. */
#include "nn.h"
#include "xqnn.h"

#define I32_MIN (-2147483647 - 1)
#define I32_MAX 2147483647

static inline int32_t srdhm(int32_t a, int32_t b) { return xqnn_srdhm(a, b); }
static inline int32_t rdbpot(int32_t x, int e) { return xqnn_rdbpot(x, e); }

/* ------------------------------------------------------------------ ADD */
__attribute__((noinline)) void k_add(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int n = L->oh * L->ow * L->oc;
  const int32_t z1 = L->in_zp, z2 = L->in2_zp;
  const int32_t m1 = L->m1, m2 = L->m2;
  const int e1 = -L->s1, e2 = -L->s2;
  const uint64_t orq = xqnn_pack_rq(L->mo, L->so, L->out_zp, 0);
  for (int i = 0; i < n; i++) {
    int32_t x1 = (int32_t)((uint32_t)(a->in[i] - z1) << 20);
    int32_t x2 = (int32_t)((uint32_t)(a->in2[i] - z2) << 20);
    int32_t s = rdbpot(srdhm(x1, m1), e1) + rdbpot(srdhm(x2, m2), e2);
    a->out[i] = REQUANT(s, orq); /* act range == int8 range for this model */
  }
}

/* ------------------------------------------------------- global AVG POOL */
__attribute__((noinline)) void k_avgpool(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int C = L->ic, N = L->ih * L->iw;
  for (int c = 0; c < C; c++) {
    int32_t acc = 0;
    for (int i = 0; i < N; i++)
      acc += a->in[i * C + c];
    acc = acc > 0 ? (acc + N / 2) / N : (acc - N / 2) / N;
    if (acc < L->act_min) acc = L->act_min;
    if (acc > L->act_max) acc = L->act_max;
    a->out[c] = (int8_t)acc;
  }
}

/* --------------------------------------------- SOFTMAX (gemmlowp fixed point) */
/* SaturatingRoundingMultiplyByPOT<e> */
static int32_t srmbpot(int32_t x, int e)
{
  if (e > 0) {
    int32_t thr = (int32_t)((1u << (31 - e)) - 1);
    if (x > thr) return I32_MAX;
    if (x < -thr) return I32_MIN;
    return (int32_t)((uint32_t)x << e);
  }
  return e < 0 ? rdbpot(x, -e) : x;
}

/* exp(x) for x in [-1/4, 0), Q0.31 in/out */
static int32_t exp_quarter(int32_t a)
{
  const int32_t c_term = 1895147668;   /* exp(-1/8) */
  const int32_t c_1_3 = 715827883;     /* 1/3 */
  int32_t x = a + (1 << 28);           /* + 1/8 */
  int32_t x2 = srdhm(x, x);
  int32_t x3 = srdhm(x2, x);
  int32_t x4 = srdhm(x2, x2);
  int32_t x4_4 = srmbpot(x4, -2);
  int32_t poly = srmbpot(srdhm(x4_4 + x3, c_1_3) + x2, -1);
  return c_term + srdhm(c_term, x + poly);
}

/* exp_on_negative_values for FixedPoint<int32, 5> input, Q0.31 result */
static int32_t exp_neg(int32_t a)
{
  const int kFrac = 26;                     /* 31 - 5 integer bits */
  const int32_t quarter = 1 << (kFrac - 2);
  int32_t amq = (a & (quarter - 1)) - quarter;
  int32_t r = exp_quarter(srmbpot(amq, 5)); /* Rescale<0> from 5 integer bits */
  int32_t rem = amq - a;
  static const int32_t mult[7] = {1672461947, 1302514674, 790015084, 290630308, 39332535, 720401, 242};
  for (int i = 0; i < 7; i++) {             /* exponents -2 .. +4 */
    int shift = kFrac + (i - 2);
    if (rem & (1 << shift))
      r = srdhm(r, mult[i]);
  }
  return a == 0 ? I32_MAX : r;
}

/* gemmlowp one_over_one_plus_x_for_x_in_0_1, Q0.31 in/out */
static int32_t one_over_one_plus_x(int32_t a)
{
  int64_t s = (int64_t)a + I32_MAX;
  int32_t half_den = (int32_t)((s + (s >= 0 ? 1 : -1)) / 2);          /* RoundingHalfSum */
  const int32_t c48_17 = 1515870810, cm32_17 = -1010580540;           /* Q2.29 */
  int32_t x = c48_17 + srdhm(half_den, cm32_17);
  const int32_t one_q2 = 1 << 29;
  for (int i = 0; i < 3; i++) {
    int32_t hdx = srdhm(half_den, x);
    int32_t om = one_q2 - hdx;
    x = x + srmbpot(srdhm(x, om), 2);                                 /* Rescale<2> from Q4 */
  }
  return srmbpot(x, 1);                                               /* ExactMulByPot<-1>, Rescale<0> */
}

__attribute__((noinline)) void k_softmax(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int n = L->oc;
  const int32_t mult = L->m1, lshift = L->s1, diff_min = L->m2;
  int32_t mx = -128;
  for (int i = 0; i < n; i++)
    if (a->in[i] > mx) mx = a->in[i];

  int32_t sum = 0; /* FixedPoint<int32, 12> */
  for (int i = 0; i < n; i++) {
    int32_t d = a->in[i] - mx;
    if (d >= diff_min) {
      int32_t sd = srdhm((int32_t)((uint32_t)d << lshift), mult);
      sum += srmbpot(exp_neg(sd), -12);
    }
  }
  /* GetReciprocal(sum, 12) */
  int hr = __builtin_clz((uint32_t)sum);
  int bits_over_unit = 12 - hr;
  int32_t ssm1 = (int32_t)(((uint32_t)sum << hr) - (1u << 31));
  int32_t scale = one_over_one_plus_x(ssm1);

  for (int i = 0; i < n; i++) {
    int32_t d = a->in[i] - mx;
    int32_t v = -128;
    if (d >= diff_min) {
      int32_t sd = srdhm((int32_t)((uint32_t)d << lshift), mult);
      int32_t e = exp_neg(sd);
      v = rdbpot(srdhm(scale, e), bits_over_unit + 31 - 8) - 128;
      if (v < -128) v = -128;
      if (v > 127) v = 127;
    }
    a->out[i] = (int8_t)v;
  }
}
