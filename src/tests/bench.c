/* Microbenchmarks (built per configuration, run on Spike):
 *   1. int8 dot product, K = 1152 (EfficientNet-Lite0's largest pointwise K),
 *      4 output channels at a time  -> instructions / MAC
 *   2. requantization of 4096 int32 accumulators -> instructions / output
 *   3. one representative pointwise layer (14x14x672 -> 192, from block 11)
 * Each result is a minstret delta around the measured loop only. */
#include <stdint.h>
#include "bsp/bsp.h"
#include "nn/nn.h"
#include "nn/xqnn.h"

#define K 1152
#define NOUT 4096
#define PW_P (14 * 14)
#define PW_K 672
#define PW_OC 192

static int8_t act[K] __attribute__((aligned(64)));
static int8_t wts[4 * K] __attribute__((aligned(64)));
static int32_t accs[NOUT];
static uint64_t prm[NOUT];
static int8_t outs[NOUT];
static int8_t pw_in[PW_P * PW_K] __attribute__((aligned(64)));
static int8_t pw_w[PW_OC * PW_K] __attribute__((aligned(64)));
static int32_t pw_b[PW_OC];
static uint64_t pw_rq[PW_OC];
static int8_t pw_out[PW_P * PW_OC] __attribute__((aligned(64)));

static uint32_t seed = 12345;
static int8_t r8(void)
{
  seed = seed * 1664525u + 1013904223u;
  return (int8_t)(seed >> 24);
}

#if CFG == 0
int8_t requant_sw(int32_t acc, uint64_t prm, int32_t lo, int32_t hi);
#endif

__attribute__((noinline)) static void dot4(int32_t *res)
{
  const int8_t *w0 = wts, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
#if USE_QMAC8
  int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int k = 0; k < K; k += 8) {
    uint64_t x = ld64(act + k);
    a0 = QMAC8(a0, x, ld64(w0 + k));
    a1 = QMAC8(a1, x, ld64(w1 + k));
    a2 = QMAC8(a2, x, ld64(w2 + k));
    a3 = QMAC8(a3, x, ld64(w3 + k));
  }
#elif CFG == 0
  int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;  /* B0: one channel at a time */
  for (int k = 0; k < K; k++) a0 += act[k] * w0[k];
  for (int k = 0; k < K; k++) a1 += act[k] * w1[k];
  for (int k = 0; k < K; k++) a2 += act[k] * w2[k];
  for (int k = 0; k < K; k++) a3 += act[k] * w3[k];
#else
  int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int k = 0; k < K; k += 2) {
    int32_t xa = act[k], xb = act[k + 1];
    a0 += xa * w0[k] + xb * w0[k + 1];
    a1 += xa * w1[k] + xb * w1[k + 1];
    a2 += xa * w2[k] + xb * w2[k + 1];
    a3 += xa * w3[k] + xb * w3[k + 1];
  }
#endif
  res[0] = (int32_t)a0; res[1] = (int32_t)a1; res[2] = (int32_t)a2; res[3] = (int32_t)a3;
}

__attribute__((noinline)) static void requant_loop(void)
{
  for (int i = 0; i < NOUT; i++)
#if CFG == 0
    outs[i] = requant_sw(accs[i], prm[i], -128, 127);
#else
    outs[i] = REQUANT(accs[i], prm[i]);
#endif
}

int main(void)
{
  for (int i = 0; i < K; i++) act[i] = r8();
  for (int i = 0; i < 4 * K; i++) wts[i] = r8();
  for (int i = 0; i < NOUT; i++) {
    accs[i] = (int32_t)(seed = seed * 1664525u + 1013904223u) >> 12;
    prm[i] = xqnn_pack_rq(1518500250 + (i & 1023), -(int)(i % 12) - 4, (i % 7) - 3, 0);
  }
  for (int i = 0; i < PW_P * PW_K; i++) pw_in[i] = r8();
  for (int i = 0; i < PW_OC * PW_K; i++) pw_w[i] = r8();
  for (int i = 0; i < PW_OC; i++) {
    pw_b[i] = i * 37 - 2000;
    pw_rq[i] = xqnn_pack_rq(1300000000 + i * 1000, -9, -5, 0);
  }

  int32_t res[4];
  uint64_t t0 = rdinstret();
  dot4(res);
  uint64_t t1 = rdinstret();
  int32_t ref[4] = {0, 0, 0, 0};
  for (int j = 0; j < 4; j++)
    for (int k = 0; k < K; k++) ref[j] += act[k] * wts[j * K + k];
  int ok = res[0] == ref[0] && res[1] == ref[1] && res[2] == ref[2] && res[3] == ref[3];
  bsp_printf("BENCH %s dot4 K=%d macs=%d instret=%lu %s\n", cfg_name, K, 4 * K, t1 - t0, ok ? "PASS" : "FAIL");

  t0 = rdinstret();
  requant_loop();
  t1 = rdinstret();
  int ok2 = 1;
  for (int i = 0; i < NOUT; i++) ok2 &= outs[i] == (int8_t)xqnn_qrequant_ref(accs[i], prm[i]);
  bsp_printf("BENCH %s requant n=%d instret=%lu %s\n", cfg_name, NOUT, t1 - t0, ok2 ? "PASS" : "FAIL");

  /* representative pointwise layer through the real kernel entry point */
  layer_t L = {0};
  L.op = OP_CONV; L.kh = L.kw = L.stride = 1;
  L.ih = L.oh = 14; L.iw = L.ow = 14; L.ic = L.kpad = PW_K; L.oc = PW_OC;
  L.in_zp = 0; L.act_min = -128; L.act_max = 127;
  kargs_t a = {.L = &L, .in = pw_in, .out = pw_out, .w = pw_w, .w2 = pw_w, .b = pw_b, .bf = pw_b, .rq = pw_rq};
  t0 = rdinstret();
  k_conv(&a);
  t1 = rdinstret();
  uint32_t h = 0x811C9DC5u;
  for (int i = 0; i < PW_P * PW_OC; i++) h = (h ^ (uint8_t)pw_out[i]) * 0x01000193u;
  bsp_printf("BENCH %s pwconv P=%d K=%d OC=%d macs=%d instret=%lu hash=%x\n", cfg_name, PW_P, PW_K, PW_OC,
             PW_P * PW_K * PW_OC, t1 - t0, h);
  return !(ok && ok2);
}
