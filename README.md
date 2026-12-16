# Quantized EfficientNet-Lite0 on bare-metal RV64IMC with the Xqnn ISA extension

Midterm part of the RV64IMC quantized-NN term project. The project:

* runs **EfficientNet-Lite0 (W8A8)** bare-metal on RV64IMC in Spike, with all 61 layers bit-exact against TFLite;
* adds two custom instructions, `qmac8` (8×int8 packed MAC) and `qrequant` (one-instruction TFLite requantization),
  to Spike;
* compares dynamic instruction counts for **B0** (baseline), **B1** (software-optimized), **X1** (+qmac8) and **X2** (+qmac8 +qrequant).

| Config | Dynamic instructions / inference | vs B0 |
|---|---:|---:|
| B0 baseline RV64IMC | 4,538,968,592 | 1.00× |
| B1 SW-optimized RV64IMC | 2,132,081,299 | 2.13× |
| X1 +qmac8 | 837,400,712 | 5.42× |
| **X2 +qmac8 +qrequant** | **552,985,674** | **8.21×** |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the analysis, [DESIGN.md](DESIGN.md) for the ISA definition, and
`results/` for the raw data and charts.

## Repository layout

```
models/        downloaded model (efficientnet_lite0_int8.tflite), labels, test image
scripts/       setup_tools.sh  reference.py  export_model.py  analyze.py  run_all.sh
spike-ext/     xqnn.cc (Spike extension)  xqnn_ref.h (golden instruction semantics)
src/bsp/       crt.S link.ld syscalls.c (HTIF console/exit, printf)  host.c (x86 debug build)
src/nn/        nn.h xqnn.h (intrinsics)  kernels_b0.c  kernels_opt.c (B1/X1/X2)  kernels_common.c
src/model/     model_blob.S (.incbin)  model.bin + model_layers.h (generated)
src/tests/     test_xqnn.c (ISA verification)  bench.c (microbenchmarks)
results/       RESULTS.md, CSVs, PNG charts, ISA test log
slides/        Xqnn_midterm.pptx (midterm presentation)
```

## Reproduce

```bash
# 1. tools: RISC-V GCC (apt) + Spike built with the xqnn extension (into ~/tools/spike)
scripts/setup_tools.sh ~/tools          # JOBS=3 by default; Spike's C++ build needs ~1-2 GB per job

# 2. python env for the offline export / golden reference
python3 -m venv ~/venv && ~/venv/bin/pip install numpy tflite ai-edge-litert matplotlib pillow

# 3. model + test image
curl -L -o models/efficientnet_lite0_int8.tflite \
  https://huggingface.co/litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite0/resolve/main/efficientnet_lite0_int8.tflite
curl -L -o models/labels.txt \
  https://huggingface.co/litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite0/resolve/main/labels.txt
curl -L -o models/grace_hopper.jpg https://storage.googleapis.com/download.tensorflow.org/example_images/grace_hopper.jpg

# 4. everything: export, build, ISA test, B0/B1/X1/X2 runs, negative test, analysis (~25 min)
scripts/run_all.sh
```

## How the network is "compiled" to RISC-V

1. `scripts/reference.py` runs the `.tflite` with LiteRT's reference kernels and saves every tensor (`build/golden.npz`).
2. `scripts/export_model.py` reads the flatbuffer and writes two files:
   * `model.bin`: int8 weights, int32 biases (also zero-point-folded copies) and the per-channel `qrequant`
     parameter words.
   * `model_layers.h`: a static layer table with shapes, strides, padding, arena offsets and a golden checksum per layer.
3. `make` cross-compiles the C engine with `riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64` and links it at
   `0x80000000`; `.incbin` pulls in the weights. `-DCFG=0..3` selects B0/B1/X1/X2.
   The custom instructions are emitted with the assembler's `.insn r 0x0B, f3, 0, rd, rs1, rs2` directive, so neither GCC nor
   binutils needed changes.

## How to run the two scenarios in Spike

```bash
SPIKE=~/tools/spike/bin/spike
$SPIKE --isa=rv64imc_zicsr                    build/b0.elf   # base RV64IMC (also b1.elf)
$SPIKE --isa=rv64imc_zicsr --extension=xqnn   build/x2.elf   # RV64IMC + qmac8 + qrequant (also x1.elf)
$SPIKE --isa=rv64imc_zicsr --extension=xqnn -g build/x2.elf 2> x2.hist   # + per-PC histogram for instruction mix
make test                                                      # ISA verification (252k checks)
```

The program prints one `LAYER …` line per layer: shape, MACs, retired instructions (`minstret`) and PASS/FAIL against TFLite.
It then prints the top-5 classes and `TOTAL_INSTRET`. No proxy kernel (`pk`) is used: the ELF is bare-metal and talks
to Spike through HTIF `tohost`/`fromhost`.

For quick functional debugging, `make host` builds the same engine natively on x86 (`build/host_b0`, …).
