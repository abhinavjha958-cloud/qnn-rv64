/* Directed + randomized verification of qmac8 / qrequant executed on Spike.
 *
 * The hardware result (the custom instruction, executed by Spike's xqnn
 * extension) is compared against an *independent* C model written in a
 * different style from spike-ext/xqnn_ref.h (plain arithmetic-shift and
 * magnitude-based rounding instead of gemmlowp's nudge/mask formulation),
 * plus hand-computed known-answer vectors. */
#include <stdint.h>
#include "bsp/bsp.h"
#include "nn/xqnn.h"

static uint64_t lcg = 0x243F6A8885A308D3ull;
static uint64_t rnd(void)
{
  lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
  uint64_t x = lcg;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 29;
  return x;
}

/* ---------------- independent models ---------------- */
static int64_t m_qmac8(int64_t acc, uint64_t a, uint64_t w)
{
  int64_t s = (int64_t)(int32_t)acc;
  for (int i = 0; i < 8; i++)
    s += (int64_t)(int8_t)(a >> (8 * i)) * (int64_t)(int8_t)(w >> (8 * i));
  return (int64_t)(int32_t)(uint32_t)(uint64_t)s;   /* wrap to 32 bits, sign-extend */
}

/* round(x / 2^e), ties away from zero, computed on the magnitude */
static int64_t rhaz(int64_t x, int e)
{
  if (e == 0) return x;
  uint64_t m = x < 0 ? (uint64_t)(-x) : (uint64_t)x;
  m = (m + (1ull << (e - 1))) >> e;
  return x < 0 ? -(int64_t)m : (int64_t)m;
}

static int64_t m_qrequant(int64_t acc64, uint64_t prm)
{
  int32_t acc = (int32_t)acc64, M = (int32_t)prm;
  int s = (int8_t)(prm >> 32), zp = (int16_t)(prm >> 40), single = (prm >> 56) & 1;
  int64_t y;
  if (single) {
    int tot = 31 - s;
    y = ((int64_t)acc * M + (1ll << (tot - 1))) >> tot;            /* round half up */
  } else {
    int32_t x = (int32_t)((uint32_t)acc << (s > 0 ? s : 0));
    /* SaturatingRoundingDoublingHighMul == round-half-UP of x*M / 2^31 (arithmetic shift),
     * RoundingDivideByPOT == round-half-AWAY-from-zero */
    int64_t hi = (x == INT32_MIN && M == INT32_MIN) ? INT32_MAX : (((int64_t)x * M + (1ll << 30)) >> 31);
    y = rhaz(hi, s > 0 ? 0 : (-s > 31 ? 31 : -s));
  }
  y += zp;
  return y < -128 ? -128 : y > 127 ? 127 : y;
}

static int fails, checks;
static void check(const char *what, int64_t got, int64_t exp, uint64_t x, uint64_t y, uint64_t z)
{
  checks++;
  if (got != exp) {
    if (fails < 10)
      bsp_printf("FAIL %s: got %ld exp %ld (ops %lx %lx %lx)\n", what, got, exp, x, y, z);
    fails++;
  }
}

static void t_qmac8(int64_t acc, uint64_t a, uint64_t w)
{
  check("qmac8", qmac8_hw(acc, a, w), m_qmac8(acc, a, w), (uint64_t)acc, a, w);
}
static void t_qreq(int64_t acc, uint64_t p)
{
  check("qrequant", qrequant_hw(acc, p), m_qrequant(acc, p), (uint64_t)acc, p, 0);
}

int main(void)
{
  /* ---- known-answer vectors ---- */
  check("kat qmac8 ones", qmac8_hw(0, 0x0101010101010101ull, 0x0202020202020202ull), 16, 0, 0, 0);
  check("kat qmac8 -128*-128", qmac8_hw(5, 0x8080808080808080ull, 0x8080808080808080ull), 5 + 8 * 16384, 0, 0, 0);
  check("kat qmac8 -128*127", qmac8_hw(0, 0x8080808080808080ull, 0x7f7f7f7f7f7f7f7full), -8 * 16256, 0, 0, 0);
  check("kat qmac8 lanes", qmac8_hw(-10, 0x0807060504030201ull, 0x01ff01ff01ff01ffull), -10 + (-1 + 2 - 3 + 4 - 5 + 6 - 7 + 8), 0, 0, 0);
  check("kat qmac8 wrap", qmac8_hw(0x7fffffff, 0x01, 0x01), INT32_MIN, 0, 0, 0);
  check("kat qmac8 upper ignored", qmac8_hw(0x1234567800000003ll, 0x01, 0x01), 4, 0, 0, 0);
  /* 1000 * 0.5 = 500 -> saturates to 127; M = 2^30 (0.5), shift 0 */
  check("kat qreq sat+", qrequant_hw(1000, xqnn_pack_rq(1 << 30, 0, 0, 0)), 127, 0, 0, 0);
  check("kat qreq sat-", qrequant_hw(-1000, xqnn_pack_rq(1 << 30, 0, 0, 0)), -128, 0, 0, 0);
  /* 100 * 0.5 / 2^3 = 6.25 -> 6, +zp 10 -> 16 */
  check("kat qreq basic", qrequant_hw(100, xqnn_pack_rq(1 << 30, -3, 10, 0)), 16, 0, 0, 0);
  /* 20 * 0.5 / 2^3 = 1.25 -> 1 ; 12*0.5/8 = 0.75 -> 1 ; -12*0.5/8 = -0.75 -> -1 */
  check("kat qreq round", qrequant_hw(12, xqnn_pack_rq(1 << 30, -3, 0, 0)), 1, 0, 0, 0);
  check("kat qreq round-", qrequant_hw(-12, xqnn_pack_rq(1 << 30, -3, 0, 0)), -1, 0, 0, 0);
  /* tie: 8*0.5/8 = 0.5 -> 1 (away from zero); -0.5 -> -1 */
  check("kat qreq tie", qrequant_hw(8, xqnn_pack_rq(1 << 30, -3, 0, 0)), 1, 0, 0, 0);
  check("kat qreq tie-", qrequant_hw(-8, xqnn_pack_rq(1 << 30, -3, 0, 0)), -1, 0, 0, 0);
  /* left shift: 3 << 2 = 12, *0.5 = 6 */
  check("kat qreq lshift", qrequant_hw(3, xqnn_pack_rq(1 << 30, 2, -4, 0)), 2, 0, 0, 0);
  /* single rounding tie: -0.5 -> 0 (round half up) */
  check("kat qreq single tie-", qrequant_hw(-8, xqnn_pack_rq(1 << 30, -3, 0, 1)), 0, 0, 0, 0);
  /* SRDHM tie rounds up: -1 * 0.5 = -0.5 -> 0 ; then /2 */
  check("kat qreq srdhm tie", qrequant_hw(-1, xqnn_pack_rq(1 << 30, -1, 0, 0)), 0, 0, 0, 0);
  /* RDBPOT tie rounds away from zero: -12*0.5 = -6, /4 = -1.5 -> -2 */
  check("kat qreq rdbpot tie", qrequant_hw(-12, xqnn_pack_rq(1 << 30, -2, 0, 0)), -2, 0, 0, 0);
  check("kat qreq INT_MIN*INT_MIN", qrequant_hw(INT32_MIN, xqnn_pack_rq(INT32_MIN, 0, 0, 0)), 127, 0, 0, 0);
  bsp_printf("known-answer: %d checks, %d failures\n", checks, fails);

  /* ---- directed corner sweeps ---- */
  static const int64_t accs[] = {0, 1, -1, 2, -2, 127, -128, 32767, -32768, INT32_MAX, INT32_MIN,
                                 0x40000000, -0x40000000, 0x12345678, -0x12345678};
  static const uint64_t lanes[] = {0, 0x8080808080808080ull, 0x7f7f7f7f7f7f7f7full, 0xffffffffffffffffull,
                                   0x0101010101010101ull, 0x807f807f807f807full};
  for (unsigned i = 0; i < sizeof accs / sizeof *accs; i++)
    for (unsigned j = 0; j < sizeof lanes / sizeof *lanes; j++)
      for (unsigned k = 0; k < sizeof lanes / sizeof *lanes; k++)
        t_qmac8(accs[i], lanes[j], lanes[k]);
  static const int32_t mults[] = {0, 1, 1 << 30, (1 << 30) + 1, INT32_MAX, INT32_MIN, 1518500250, 1076206875};
  static const int zps[] = {0, -128, 127, 1000, -1000, 3};
  for (unsigned i = 0; i < sizeof accs / sizeof *accs; i++)
    for (unsigned m = 0; m < sizeof mults / sizeof *mults; m++)
      for (int s = -31; s <= 7; s++)
        for (unsigned z = 0; z < sizeof zps / sizeof *zps; z++) {
          t_qreq(accs[i], xqnn_pack_rq(mults[m], s, zps[z], 0));
          if (mults[m] >= 0 && s >= -30)
            t_qreq(accs[i], xqnn_pack_rq(mults[m], s, zps[z], 1));
        }
  bsp_printf("directed:     %d checks, %d failures\n", checks, fails);

  /* ---- randomized ---- */
  const int N = 100000;
  for (int i = 0; i < N; i++) {
    uint64_t r = rnd();
    int64_t acc = (r & 1) ? (int64_t)rnd() : (int64_t)(int32_t)rnd();   /* also garbage upper bits */
    t_qmac8(acc, rnd(), rnd());
    int32_t M = (int32_t)((1u << 30) | (uint32_t)(rnd() & 0x3fffffff)); /* normalized Q31 */
    int s = (int)(rnd() % 39) - 31;                                      /* -31 .. 7 */
    int zp = (int)(rnd() % 256) - 128;
    int32_t a = (r & 2) ? (int32_t)rnd() : (int32_t)(rnd() % 200001) - 100000;
    t_qreq(a, xqnn_pack_rq(M, s, zp, (r >> 2) & 1 && s >= -30));
  }
  bsp_printf("randomized:   %d checks total, %d failures\n", checks, fails);
  bsp_printf("XQNN TEST %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
