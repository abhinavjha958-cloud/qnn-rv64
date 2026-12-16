/* B1 / X1 / X2 kernels.
 *
 * Software optimizations shared by all three (so the ISA comparison is fair):
 *   - activation zero point folded into the bias offline (no per-MAC subtract)
 *   - convolution lowered to GEMM (1x1 directly, KxK through im2col)
 *   - 4 output channels per pass, so each activation load feeds 4 MACs
 *   - depthwise: valid tap ranges computed per output pixel (no inner bounds
 *     checks), folded bias for interior pixels
 *   - requantization inlined
 * X1 replaces the scalar MAC loop by qmac8; X2 additionally replaces the
 * requantization sequence by qrequant.
 *
 * All fused activations of this model equal the int8 saturation range
 * (checked by the exporter), so REQUANT's saturation is the activation clamp.
 */
#include "nn.h"
#include "xqnn.h"

#if CFG >= 1

/* out[p][oc] = requant( bf[oc] + sum_k in[p][k] * w[oc][k] ),  K % 8 == 0, OC % 4 == 0 */
__attribute__((noinline)) static void gemm_i8(const int8_t *in, int P, int K, int OC, const int8_t *w,
                                              const int32_t *bf, const uint64_t *rq, int8_t *out)
{
  for (int p = 0; p < P; p++) {
    const int8_t *x = in + p * K;
    for (int oc = 0; oc < OC; oc += 4) {
      const int8_t *w0 = w + oc * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
#if USE_QMAC8
      int64_t acc0 = bf[oc], acc1 = bf[oc + 1], acc2 = bf[oc + 2], acc3 = bf[oc + 3];
      const int8_t *xp = x, *xe = x + K;
      if ((K >> 3) & 1) { /* odd number of 8-byte groups: peel one */
        uint64_t xv = ld64(xp);
        acc0 = QMAC8(acc0, xv, ld64(w0));
        acc1 = QMAC8(acc1, xv, ld64(w1));
        acc2 = QMAC8(acc2, xv, ld64(w2));
        acc3 = QMAC8(acc3, xv, ld64(w3));
        xp += 8; w0 += 8; w1 += 8; w2 += 8; w3 += 8;
      }
      for (; xp < xe; xp += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16) {
        uint64_t xa = ld64(xp), xb = ld64(xp + 8);
        acc0 = QMAC8(acc0, xa, ld64(w0));
        acc1 = QMAC8(acc1, xa, ld64(w1));
        acc2 = QMAC8(acc2, xa, ld64(w2));
        acc3 = QMAC8(acc3, xa, ld64(w3));
        acc0 = QMAC8(acc0, xb, ld64(w0 + 8));
        acc1 = QMAC8(acc1, xb, ld64(w1 + 8));
        acc2 = QMAC8(acc2, xb, ld64(w2 + 8));
        acc3 = QMAC8(acc3, xb, ld64(w3 + 8));
      }
#else
      int32_t acc0 = bf[oc], acc1 = bf[oc + 1], acc2 = bf[oc + 2], acc3 = bf[oc + 3];
      for (int k = 0; k < K; k += 2) {
        int32_t xa = x[k], xb = x[k + 1];
        acc0 += xa * w0[k] + xb * w0[k + 1];
        acc1 += xa * w1[k] + xb * w1[k + 1];
        acc2 += xa * w2[k] + xb * w2[k + 1];
        acc3 += xa * w3[k] + xb * w3[k + 1];
      }
#endif
      int8_t *o = out + p * OC + oc;
      o[0] = REQUANT(acc0, rq[oc]);
      o[1] = REQUANT(acc1, rq[oc + 1]);
      o[2] = REQUANT(acc2, rq[oc + 2]);
      o[3] = REQUANT(acc3, rq[oc + 3]);
    }
  }
}

/* im2col for KxK convolution: each output pixel becomes a K-padded row.
 * Out-of-image taps hold the input zero point (= real 0), which keeps the
 * folded bias exact. Pad lanes (K..kpad) multiply zero weights. */
__attribute__((noinline)) static void im2col(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int IC = L->ic, KP = L->kpad;
  int8_t *row = a->scratch;
  const int8_t zp = (int8_t)L->in_zp;
  for (int oy = 0; oy < L->oh; oy++)
    for (int ox = 0; ox < L->ow; ox++, row += KP) {
      int8_t *r = row;
      for (int ky = 0; ky < L->kh; ky++) {
        int iy = oy * L->stride - L->pad_t + ky;
        for (int kx = 0; kx < L->kw; kx++) {
          int ix = ox * L->stride - L->pad_l + kx;
          if (iy < 0 || iy >= L->ih || ix < 0 || ix >= L->iw) {
            for (int c = 0; c < IC; c++) *r++ = zp;
          } else {
            const int8_t *ip = a->in + (iy * L->iw + ix) * IC;
            for (int c = 0; c < IC; c++) *r++ = ip[c];
          }
        }
      }
      while (r < row + KP) *r++ = 0;
    }
}

__attribute__((noinline)) void k_conv(const kargs_t *a)
{
  const layer_t *L = a->L;
  if (L->kh == 1 && L->kw == 1 && L->stride == 1) {
    gemm_i8(a->in, L->oh * L->ow, L->ic, L->oc, a->w2, a->bf, a->rq, a->out);
  } else {
    im2col(a);
    gemm_i8(a->scratch, L->oh * L->ow, L->kpad, L->oc, a->w2, a->bf, a->rq, a->out);
  }
}

__attribute__((noinline)) void k_fc(const kargs_t *a)
{
  const layer_t *L = a->L;
  gemm_i8(a->in, 1, L->ic, L->oc, a->w2, a->bf, a->rq, a->out);
}

/* Depthwise convolution, NHWC, weights [kh][kw][C]. Stays scalar in all
 * configurations (qmac8 reduces across lanes, depthwise needs per-lane sums). */
__attribute__((noinline)) void k_dw(const kargs_t *a)
{
  const layer_t *L = a->L;
  const int C = L->ic, KH = L->kh, KW = L->kw, S = L->stride;
  const int rowC = L->iw * C;
  const int32_t off = -L->in_zp;
  for (int oy = 0; oy < L->oh; oy++) {
    const int iy0 = oy * S - L->pad_t;
    const int ky0 = iy0 < 0 ? -iy0 : 0;
    const int ky1 = (L->ih - iy0) < KH ? (L->ih - iy0) : KH;
    for (int ox = 0; ox < L->ow; ox++) {
      const int ix0 = ox * S - L->pad_l;
      const int kx0 = ix0 < 0 ? -ix0 : 0;
      const int kx1 = (L->iw - ix0) < KW ? (L->iw - ix0) : KW;
      const int8_t *ibase = a->in + iy0 * rowC + ix0 * C;
      int8_t *o = a->out + (oy * L->ow + ox) * C;
      if (ky0 == 0 && kx0 == 0 && ky1 == KH && kx1 == KW) {
        /* interior: all taps valid, zero point folded into bias */
        for (int c = 0; c < C; c++) {
          int32_t acc = a->bf[c];
          const int8_t *ip = ibase + c, *wp = a->w + c;
          for (int ky = 0; ky < KH; ky++, ip += rowC)
            for (int kx = 0; kx < KW; kx++, wp += C)
              acc += ip[kx * C] * *wp;
          o[c] = REQUANT(acc, a->rq[c]);
        }
      } else {
        for (int c = 0; c < C; c++) {
          int32_t acc = a->b[c];
          for (int ky = ky0; ky < ky1; ky++) {
            const int8_t *ip = ibase + ky * rowC + c;
            const int8_t *wp = a->w + ky * KW * C + c;
            for (int kx = kx0; kx < kx1; kx++)
              acc += (ip[kx * C] + off) * wp[kx * C];
          }
          o[c] = REQUANT(acc, a->rq[c]);
        }
      }
    }
  }
}

#endif
