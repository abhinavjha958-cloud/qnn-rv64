/* Bare-metal EfficientNet-Lite0 W8A8 inference on RV64IMC (Spike).
 * Runs every layer, measures retired instructions per layer with minstret,
 * and checks each layer output against the TFLite reference checksum. */
#include <stdint.h>
#include "bsp/bsp.h"
#include "nn/nn.h"
#include "model_layers.h"

#if CFG == 0
const char *const cfg_name = "B0";
#elif CFG == 1
const char *const cfg_name = "B1";
#elif CFG == 2
const char *const cfg_name = "X1";
#else
const char *const cfg_name = "X2";
#endif

extern const uint8_t model_blob[];
static int8_t arena[ARENA_SIZE] __attribute__((aligned(64), section(".noinit")));
static int8_t scratch[IM2COL_SIZE] __attribute__((aligned(64), section(".noinit")));
static uint64_t icount[N_LAYERS];

static const char *const opname[] = {"CONV", "DW", "ADD", "AVGPOOL", "FC", "SOFTMAX"};

static uint32_t fnv1a(const int8_t *p, int n)
{
  uint32_t h = 0x811C9DC5u;
  for (int i = 0; i < n; i++)
    h = (h ^ (uint8_t)p[i]) * 0x01000193u;
  return h;
}

static void run_layer(const layer_t *L)
{
  kargs_t a;
  a.L = L;
  a.in = arena + L->in_off;
  a.in2 = arena + L->in2_off;
  a.out = arena + L->out_off;
  a.w = (const int8_t *)(model_blob + L->w_off);
  a.w2 = (const int8_t *)(model_blob + L->w2_off);
  a.b = (const int32_t *)(model_blob + L->b_off);
  a.bf = (const int32_t *)(model_blob + L->bf_off);
  a.rq = (const uint64_t *)(model_blob + L->rq_off);
  a.scratch = scratch;
  switch (L->op) {
  case OP_CONV: k_conv(&a); break;
  case OP_DW: k_dw(&a); break;
  case OP_ADD: k_add(&a); break;
  case OP_AVGPOOL: k_avgpool(&a); break;
  case OP_FC: k_fc(&a); break;
  case OP_SOFTMAX: k_softmax(&a); break;
  }
}

int main(void)
{
  const int8_t *src = (const int8_t *)(model_blob + INPUT_BLOB_OFF);
  for (int i = 0; i < INPUT_SIZE; i++)
    arena[INPUT_ARENA_OFF + i] = src[i];

  bsp_printf("CONFIG %s\n", cfg_name);
  int fails = 0;
  uint64_t total = 0;
  for (int i = 0; i < N_LAYERS; i++) {
    const layer_t *L = &layers[i];
    uint64_t t0 = rdinstret();
    run_layer(L);
    uint64_t t1 = rdinstret();
    icount[i] = t1 - t0;
    total += icount[i];
    int n = L->oh * L->ow * L->oc;
    uint32_t h = fnv1a(arena + L->out_off, n);
    int ok = h == L->golden;
    fails += !ok;
    /* machine-readable: LAYER idx op kh stride ih iw ic oh ow oc macs instret status */
    bsp_printf("LAYER %d %s %d %d %d %d %d %d %d %d %u %lu %s\n", i, opname[L->op], L->kh, L->stride,
               L->ih, L->iw, L->ic, L->oh, L->ow, L->oc, L->macs, icount[i], ok ? "PASS" : "FAIL");
  }

  /* top-5 of the softmax output (int8, zero point -128 -> uint8 probability) */
  const layer_t *Ls = &layers[N_LAYERS - 1];
  const int8_t *prob = arena + Ls->out_off;
  int used[5] = {-1, -1, -1, -1, -1};
  bsp_printf("TOP5");
  for (int k = 0; k < 5; k++) {
    int best = -1;
    for (int i = 0; i < Ls->oc; i++) {
      int skip = 0;
      for (int j = 0; j < k; j++) skip |= used[j] == i;
      if (!skip && (best < 0 || prob[i] > prob[best])) best = i;
    }
    used[k] = best;
    bsp_printf(" %d:%d", best, prob[best] + 128);
  }
  bsp_printf("\nTOTAL_INSTRET %lu\nTOTAL_MACS %lu\nRESULT %s (%d/%d layers match TFLite)\n", total,
             (uint64_t)TOTAL_MACS, fails ? "FAIL" : "PASS", N_LAYERS - fails, N_LAYERS);
  return fails ? 1 : 0;
}
