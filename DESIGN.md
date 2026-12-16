# DESIGN: Xqnn — packed INT8 MAC + requantization for RV64IMC

## 1. Workload and number format

* Model: **EfficientNet-Lite0**, int8 TFLite from
  `litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite0` (`efficientnet_lite0_int8.tflite`).
  4.7 M parameters, **385,187,552 MACs** per 224×224 inference.
* Quantization: **W8A8**. Weights are per-channel symmetric int8 (zero point 0). Activations are
  per-tensor asymmetric int8, accumulators int32, and the requantization multiplier is Q31.
* Graph after export: 61 engine layers.

  | Layer type | Count | Share of MACs |
  |---|---:|---:|
  | 1×1 (pointwise) CONV | 32 | 87.9% |
  | 3×3 stride-2 stem CONV | 1 | |
  | DEPTHWISE (3×3 and 5×5) | 16 | 9.0% |
  | ADD | 9 | |
  | global AVG-POOL | 1 | |
  | FC (1280→1000) | 1 | |
  | SOFTMAX | 1 | |

* Lite0 has no Squeeze-Excite and no swish; ReLU6 is fused into the convolutions. The exporter
  checks that every fused ReLU6 range equals the full int8 range (scale 6/255, zero point −128).
  Requantization with int8 saturation therefore *is* the activation function, and no extra clamp is needed.
* Every channel count (16…1280) is a multiple of 8, so one 64-bit load always yields 8 useful
  int8 lanes. The stem conv (K = 3·3·3 = 27) is padded to K = 32 in an im2col buffer.

## 2. How the network becomes RISC-V instructions

```
.tflite ──scripts/reference.py──► golden.npz         (LiteRT BUILTIN_REF kernels, every tensor kept)
   │
   └─scripts/export_model.py──► src/model/model.bin   (weights, biases, folded biases, packed requant params, input image)
                           └──► src/model/model_layers.h (layer table, arena offsets, golden FNV-1a per layer)
src/*.c + model_blob.S (.incbin model.bin) ──riscv64-unknown-elf-gcc -march=rv64imc_zicsr──► build/{b0,b1,x1,x2}.elf
```

* **No runtime interpreter.** The layer table is a `static const` array, walked by `src/main.c`.
* **Static memory only.** There is one activation arena of 1.7 MB, laid out offline by a liveness-based first-fit
  allocator, plus one im2col buffer. Neither `malloc` nor libc is used. Floating point is used only offline in Python.
  Every ELF is checked by the Makefile to contain no F/D instructions.
* **Custom instructions without a modified compiler.** The GNU assembler's `.insn r` directive emits
  any R-type encoding, and `src/nn/xqnn.h` wraps it as C intrinsics:
  ```c
  asm volatile(".insn r 0x0B, 0x0, 0x00, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(w));   // qmac8
  asm volatile(".insn r 0x0B, 0x1, 0x00, %0, %1, %2" : "=r"(r)   : "r"(acc), "r"(p)); // qrequant
  ```
* `Zicsr` is enabled only so the program can read `minstret`, the per-layer instruction counter, and set `mtvec`.
  It adds no compute instructions.

## 3. ISA extension `Xqnn`

Both instructions use the **custom-0** major opcode (`0x0B`) in R-type format. They occupy no standard
encoding space, and the core needs no new architectural state.

```
 31      25 24  20 19  15 14  12 11   7 6      0
 ┌─────────┬──────┬──────┬──────┬──────┬────────┐
 │ 0000000 │ rs2  │ rs1  │funct3│  rd  │0001011 │
 └─────────┴──────┴──────┴──────┴──────┴────────┘
   funct3 = 000 : qmac8      funct3 = 001 : qrequant
```

### 3.1 `qmac8 rd, rs1, rs2`: 8-way packed INT8 dot product with accumulate

```
rd ← sext64( rd[31:0] + Σ_{i=0..7} sext(rs1[8i+7:8i]) × sext(rs2[8i+7:8i]) )   (mod 2^32)
```

* 8 signed int8 × int8 MACs per instruction. rs1 holds 8 activations and rs2 holds 8 weights.
* **Accumulator width: 32 bits**, kept in `rd`. This is the same as TFLite's int32 accumulator. The largest K in
  the model is 1280, so |Σ| ≤ 1280·128·128 ≈ 2^24.3, and 32 bits never overflow. Wrap-around is
  defined anyway (mod 2^32) so the instruction is total. Bits 63:32 of the source `rd` are ignored,
  and the result is sign-extended, which matches RV64 `*w` instruction conventions.
* `rd` is both a source and the destination: it is an accumulating instruction. The ISA-level cost is none.
  The RTL cost is a third integer register-file read port, or a forwarded/dedicated accumulator path.
  This is the main hardware consequence and is revisited in the final (CV-Wally) phase. The alternative,
  an extra encoding with an explicit `rs3` (R4-type), would use up much more encoding space.
* **Zero-point handling.** Weights are symmetric, so
  `Σ(a−z_a)·w + b = Σ a·w + (b − z_a·Σw)`. The term `z_a·Σw` is folded into the bias offline. The MAC
  instruction therefore needs no zero-point operand, and the kernel needs no per-element subtraction. The
  same folding is used in the software-optimized baseline B1, so it does not inflate the ISA gain.
  Depthwise border pixels (where some taps fall outside the image) use the unfolded bias with explicit
  offsets. The im2col for the stem pads with the zero point, so the folded bias stays exact.

### 3.2 `qrequant rd, rs1, rs2`: fixed-point requantization

Operands:
```
rs1[31:0]   int32 accumulator (bias already added)
rs2[31:0]   M   int32 Q31 multiplier (TFLite "quantized_multiplier")
rs2[39:32]  s   int8 shift (s > 0: left, s < 0: right; TFLite convention)
rs2[55:40]  Z   int16 output zero point
rs2[56]     R   rounding mode: 0 = double rounding (TFLite default / gemmlowp)
                                1 = single rounding (TFLITE_SINGLE_ROUNDING)
rs2[63:57]  reserved, 0
```
Semantics:
```
R=0: x  = SaturatingRoundingDoublingHighMul(acc << max(s,0), M)   // round-half-up on the high word
     y  = RoundingDivideByPOT(x, max(-s,0))                         // round-half-away-from-zero
R=1: y  = (acc·M + 2^(30−s)) >> (31−s)                              // one rounding
rd ← sext64( clamp(y + Z, −128, 127) )
```

* One instruction replaces the whole chain from the project spec: *fixed-point multiply → rounding →
  shift → zero-point add → saturation*.
* The parameters for one output channel are packed offline into one 64-bit word. The kernel then does
  `ld rq; qrequant` per output, with no per-layer register setup, and per-channel quantization costs nothing extra.
* The **rounding-mode bit** exists because the golden reference needs both modes. LiteRT's reference conv
  kernels round twice (0 mismatches over 1.93 M outputs of the first four pointwise layers, versus 19,149 mismatches if single
  rounding is assumed). Its reference FULLY_CONNECTED kernel rounds once (1/1000 mismatch with double rounding, 0 with single).
  With the bit, a single instruction is bit-exact for both, and the exporter sets it per layer.
* Saturation to int8 is fixed in this version. For the optional W8A16 extension, int16 saturation would use
  one of the reserved bits.

### 3.3 Golden semantics: one source of truth

`spike-ext/xqnn_ref.h` is the reference semantics. It is plain C99 and is used verbatim by:

1. the Spike extension (`spike-ext/xqnn.cc`, which is C++ and includes it), and
2. the software requantization in B0, B1 and X1 (`REQUANT()` falls back to `xqnn_qrequant_ref`).

So the baselines compute exactly the same function as the instruction. Verification against an
**independently written** model is in `src/tests/test_xqnn.c`, and verification against TFLite is the per-layer
checksum in every run.

## 4. Spike integration

* `spike-ext/xqnn.cc` is an `extension_t` registered with `REGISTER_EXTENSION(xqnn, …)`. It provides
  match/mask decode (mask `0xFE00707F`), execute functions, and disassembler entries (`qmac8`,
  `qrequant`). `scripts/setup_tools.sh` copies it into `riscv-isa-sim/customext/` and adds it to
  `customext.mk.in`. Spike then builds it into `libcustomext.so`.
* It is enabled per run with `spike --extension=xqnn …`. **Without the flag, the encodings trap as illegal
  instructions.** `run_all.sh` checks this, which proves that B0/B1 use no custom instructions.
* Measurement:
  * Per-layer dynamic instruction counts come from `minstret`, read immediately around each kernel call.
  * The instruction mix and per-function attribution come from Spike's `-g` PC histogram, joined with `objdump -d` (`scripts/analyze.py`).

## 5. Kernel configurations (incremental evaluation)

| Config | MAC kernel | Requantization | Other |
|---|---|---|---|
| **B0** baseline | Generic direct conv: `(a − z)·w` per MAC, bounds checks in the inner loop, 1 output at a time | `requant_sw()` call (gemmlowp in C) | TFLite-reference style |
| **B1** SW-optimized | GEMM (1×1 direct, stem via im2col), zero point folded, 4 output channels per pass, 2× unrolled | inlined C | depthwise: precomputed valid tap ranges, folded bias on interior |
| **X1** = B1 + `qmac8` | 64-bit loads, `qmac8` ×4 channels, 2× unrolled (16 bytes/iteration) | inlined C | depthwise unchanged (scalar) |
| **X2** = X1 + `qrequant` | as X1 | `ld` + `qrequant` | `qrequant` also used in depthwise and in ADD's output stage |

The ADD, AVG-POOL and SOFTMAX code is shared by all four configurations. They are bit-exact ports of
TFLite `reference_ops`, including the full gemmlowp fixed-point `exp`/reciprocal used by softmax.

### Why depthwise stays scalar

`qmac8` sums *across* its 8 lanes. A depthwise conv needs 8 *independent* per-channel sums, and its
reduction (3×3 or 5×5 = 9 or 25 taps) runs along a strided spatial axis. Using `qmac8` would need a
transpose/gather of the taps that costs more than it saves. Depthwise is therefore the expected **next
bottleneck** after Xqnn. It motivates a lane-wise SIMD MAC (`pmac8.b`-style), post-increment loads, or
hardware loops in the final phase.
