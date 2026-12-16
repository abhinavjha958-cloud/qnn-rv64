/* B0: baseline RV64IMC kernels, written like the TFLite reference kernels
 * (direct loops, zero-point subtracted per element, bounds checks in the
 * inner loop, requantization through a function call). */
#include "nn.h"
#include "xqnn.h"

#if CFG == 0

__attribute__((noinline)) int8_t requant_sw(int32_t acc, uint64_t prm, int32_t lo, int32_t hi)
{
  int32_t v = (int32_t)xqnn_qrequant_ref(acc, prm);
  if (v < lo) v = lo;
  if (v > hi) v = hi;
  return (int8_t)v;
}

/* Generic NHWC/OHWI convolution: used for 1x1, KxK and (with 1x1 spatial) FC. */
__attribute__((noinline)) static void conv_ref(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int IC = L->ic, OC = L->oc;
  for (int oy = 0; oy < L->oh; oy++)
    for (int ox = 0; ox < L->ow; ox++)
      for (int oc = 0; oc < OC; oc++) {
        int32_t acc = a->b[oc];
        for (int ky = 0; ky < L->kh; ky++)
          for (int kx = 0; kx < L->kw; kx++) {
            int iy = oy * L->stride - L->pad_t + ky;
            int ix = ox * L->stride - L->pad_l + kx;
            if (iy < 0 || iy >= L->ih || ix < 0 || ix >= L->iw)
              continue;
            const int8_t *ip = a->in + (iy * L->iw + ix) * IC;
            const int8_t *wp = a->w + ((oc * L->kh + ky) * L->kw + kx) * IC;
            for (int c = 0; c < IC; c++)
              acc += (ip[c] - L->in_zp) * wp[c];
          }
        a->out[(oy * L->ow + ox) * OC + oc] = requant_sw(acc, a->rq[oc], L->act_min, L->act_max);
      }
}

__attribute__((noinline)) void k_conv(const kargs_t *a) { conv_ref(a); }
__attribute__((noinline)) void k_fc(const kargs_t *a) { conv_ref(a); }

__attribute__((noinline)) void k_dw(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int C = L->ic;
  for (int oy = 0; oy < L->oh; oy++)
    for (int ox = 0; ox < L->ow; ox++)
      for (int c = 0; c < C; c++) {
        int32_t acc = a->b[c];
        for (int ky = 0; ky < L->kh; ky++)
          for (int kx = 0; kx < L->kw; kx++) {
            int iy = oy * L->stride - L->pad_t + ky;
            int ix = ox * L->stride - L->pad_l + kx;
            if (iy < 0 || iy >= L->ih || ix < 0 || ix >= L->iw)
              continue;
            acc += (a->in[(iy * L->iw + ix) * C + c] - L->in_zp) * a->w[(ky * L->kw + kx) * C + c];
          }
        a->out[(oy * L->ow + ox) * C + c] = requant_sw(acc, a->rq[c], L->act_min, L->act_max);
      }
}

#endif
