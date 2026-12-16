# EXPERIMENTS: midterm evaluation (ISA level, Spike)

All numbers come from `scripts/run_all.sh`. The raw files are `results/*.csv` and `results/RESULTS.md`, and the charts
are `results/*.png`. Spike is used for **ISA-level** analysis only: the counts are retired instructions, not cycles.

## Setup

| Item | Value |
|---|---|
| Model | EfficientNet-Lite0, W8A8, 224×224×3, 61 layers, 385,187,552 MACs |
| Input | `models/grace_hopper.jpg` (bilinear resize to 224×224) |
| Golden reference | LiteRT 2.x interpreter, `OpResolverType.BUILTIN_REF`, all intermediate tensors |
| Simulator | Spike (riscv-isa-sim master, Dec 2026) + `xqnn` custom extension, `--isa=rv64imc_zicsr` |
| Compiler | `riscv64-unknown-elf-gcc` 13.2, `-O2 -march=rv64imc_zicsr -mabi=lp64` (no F/D/V) |
| Counting | `minstret` around every layer (inference only). Instruction mix from the Spike `-g` PC histogram, whose total matches the `minstret` total |

## 1. Functional correctness

* **All four configurations match TFLite on all 61 layers, bit-exactly** (FNV-1a over every output tensor).
  The top-5 is identical to TFLite: 834 *suit* (54/256), 652 *military uniform*, 457 *bow tie*, 906, 667.
* **ISA test** (`results/test_xqnn.log`): 252,578 checks, 0 failures. The checks are 18 known-answer vectors (overflow wrap, rounding ties
  of both rounding steps, INT32_MIN·INT32_MIN saturation, garbage in the upper accumulator bits), 52,560 directed corner sweeps
  (all shifts −31…+7, extreme multipliers and zero points) and 200,000 randomized cases. All are compared against a model written
  independently of the Spike implementation.
* **Negative test:** running the X2 binary without `--extension=xqnn` traps with `mcause=2` (illegal instruction).
  B0 and B1 run without the extension, so they contain no custom instructions.
* No floating-point instruction appears in any ELF (checked by the Makefile).

## 2. Baseline workload characterization (B0 / B1)

| Metric | B0 baseline | B1 SW-optimized |
|---|---:|---:|
| Dynamic instructions | 4,538,968,592 | 2,132,081,299 |
| MAC / instruction | 0.085 | 0.181 |
| Loads | 1,068 M (23.5%) | 538 M (25.3%) |
| Stores | 7.0 M (0.2%) | 17.9 M (0.8%) |
| Integer ALU | 2,251 M (49.6%) | 1,035 M (48.5%) |
| Multiply | 522 M (11.5%) | 391 M (18.3%) |
| Branch/jump | 691 M (15.2%) | 150 M (7.0%) |
| (load+store) / MAC | 2.79 | 1.44 |
| Kernel code size | 2,820 B | 4,836 B |

Operator contribution (B1): pointwise 1×1 conv **73.6%**, depthwise **21.9%**, stem conv 3.7%, and
ADD / FC / pool / softmax together < 1%.

### The three largest bottlenecks (from the measurements)

1. **Scalar multiply-accumulate.** Each int8 MAC needs at least `lb` + `mul` + `add` (plus sign handling and the
   zero-point subtract in B0). Pointwise conv runs at **9.4 instr/MAC (B0) and 4.6 instr/MAC (B1)**, and multiplies are
   18% of B1. Pointwise conv is 88% of the MACs, so this dominates.
2. **Load overhead.** Every MAC loads one weight byte (and in B0 one activation byte) with byte loads, giving
   **1.44–2.79 memory instructions per MAC**. A 64-bit load fetches 8 operands, but RV64IMC has no way to multiply
   them without unpacking.
3. **Requantization.** The gemmlowp sequence (doubling high-mul with saturation, nudge, rounding shift, zero point, clamp)
   costs **63 instr/output in B0** (`requant_sw` alone is 7.8% of all B0 instructions) and **47.6 instr/output when inlined (B1)**.
   It matters most once the MACs get cheap: the early pointwise layers have K = 16…40, so requantization costs more than the dot product.
4. (Also visible: branch/loop overhead is 15% in B0, cut to 7% by the B1 restructuring.)

## 3. Xqnn results (incremental)

| Config | Dynamic instructions | Reduction vs B0 | Reduction vs B1 | MAC/instr | (ld+st)/MAC | Custom instr. share | Kernel code |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 4,538,968,592 | 1.00× | — | 0.085 | 2.79 | 0% | 2,820 B |
| B1 | 2,132,081,299 | 2.13× | 1.00× | 0.181 | 1.44 | 0% | 4,836 B |
| X1 (+qmac8) | 837,400,712 | 5.42× | 2.55× | 0.460 | 0.41 | 5.3% (44.1 M qmac8) | 4,750 B |
| **X2 (+qmac8 +qrequant)** | **552,985,674** | **8.21×** | **3.86×** | **0.697** | 0.41 | 9.2% (44.1 M qmac8 + 6.9 M qrequant) | 3,064 B |

### Per operator (instructions per MAC)

| Operator | MACs | B0 | B1 | X1 | X2 |
|---|---:|---:|---:|---:|---:|
| CONV 1×1 (pointwise) | 338.5 M | 9.42 | 4.64 | 0.97 | **0.48** |
| CONV 3×3 stem (im2col) | 10.8 M | 20.2 | 7.20 | 2.75 | 1.24 |
| DEPTHWISE | 34.5 M | 32.0 | 13.5 | 13.5 | 10.6 |
| FC 1280→1000 | 1.28 M | 8.08 | 4.03 | 0.40 | 0.38 |
| ADD (per output) | — | 60.8 | 60.8 | 60.8 | 43.4 |

### Microbenchmarks

| Benchmark | B0 | B1 | X1 | X2 | Unit |
|---|---:|---:|---:|---:|---|
| Dot product, 4 channels × K=1152 | 7.76 | 3.76 | 0.41 | 0.41 | instr/MAC |
| Requantization, 4096 outputs | 63.1 | 47.6 | 47.6 | **8.0** | instr/output |
| Pointwise conv 14×14×672→192 | 8.18 | 4.08 | 0.45 | 0.39 | instr/MAC |

### Effectiveness of each instruction

* **`qmac8`** (B1→X1): **2.55× fewer instructions end-to-end**, and **4.8× on the pointwise operator**. The GEMM inner loop
  is 10 `ld` + 8 `qmac8` + 5 pointer `addi` + 1 branch per 64 MACs, which is **0.375 instr/MAC**, versus 3.76 for scalar code
  (9.2× on the microbenchmark). The loads drop from 538 M to 146 M, and (ld+st)/MAC from 1.44 to 0.41.
* **`qrequant`** (X1→X2): **1.51× fewer instructions end-to-end** (−284 M instructions). Requantization drops from **47.6 to 8.0
  instr/output**. Most of the remaining 8 is the loop, the `ld` of the packed parameter word, the load of the accumulator and the
  byte store; requantization itself is a single instruction. Pointwise conv halves from 0.97 to 0.48 instr/MAC, because after `qmac8` the
  requantization tail was about half of the pointwise instructions. Kernel code shrinks by 35%, since the inlined gemmlowp sequences disappear.
* **Combined: 8.21× vs the baseline B0 and 3.86× vs the optimized baseline B1.** The project target of ≥2× dynamic-instruction
  reduction on a major GEMM kernel is met: pointwise conv improves 9.7× vs B1 and 19.7× vs B0.

## 4. The next bottleneck

After X2, **depthwise convolution is 66% of all instructions** (367 M of 553 M) while doing only 9% of the MACs. It still
runs at 10.6 instr/MAC: `lb` activation, `lb` weight, `mul`, `add`, and strided address arithmetic per tap. `qmac8` cannot help,
because depthwise needs 8 independent per-channel accumulations, not one 8-lane reduction (see DESIGN.md §5).

The remaining pointwise instructions are mostly address generation. In the inner loop, 5 of the 24 instructions are pointer
increments and 10 are loads. Overall, ALU instructions are still 45% of X2.

Candidate extensions for the final phase, ordered by the measured payoff:

| Bottleneck after X2 | Candidate | Expected effect (from these counts) |
|---|---|---|
| Depthwise scalar MACs (66%) | lane-wise packed MAC (8×int8 → per-lane accumulate, or 4×int16 accumulators) | up to about 4–8× on 367 M instructions |
| Pointer increments in GEMM (5/24 of inner loop) | post-increment load (`ld rd, imm(rs1)!`) | about −20% of GEMM instructions |
| Loop/branch overhead (11.4%) | hardware loops | removes most of the 63 M branches |
| Memory traffic | prefetch / scratchpad | needs the cycle-accurate RTL (final phase) |

## 5. Limitations

* Instruction counts are not cycles. `qmac8` (8 multipliers plus an adder tree) and `qrequant` (a 32×32 multiplier plus
  rounding) may take more than one cycle in CV-Wally. Cycle count, CPI, Fmax and area are measured in the final phase.
* Only one input image is used to establish bit-exactness. Correctness does not depend on the data, because every layer matches bit-exactly,
  but accuracy on ImageNet was not measured.
