# AI usage

This project was developed with the help of an AI coding assistant (Claude Code).

| Area | AI contribution | Human responsibility |
|---|---|---|
| Plan and toolchain setup | Proposed the flow: offline TFLite export, a bare-metal C engine, a Spike `customext` extension, and `.insn` intrinsics. Wrote `setup_tools.sh`. | Choice of model (EfficientNet-Lite0) and of the evaluated configurations |
| Exporter / golden reference | Wrote `export_model.py` and `reference.py`. Matched TFLite's quantization math, including the conv (double) vs FC (single) rounding difference found by comparing against golden tensors. | Reviewing the semantics, checking results |
| Kernels | Wrote B0/B1/X1/X2 kernels, softmax (gemmlowp port), BSP | Review, design discussion of the optimizations |
| ISA | Drafted the instruction semantics/encodings and the Spike extension | Final ISA decisions, documented in DESIGN.md |
| Verification | Wrote the directed/random ISA tests with an independent model and the per-layer TFLite checksum checks | Interpreting failures |
| Analysis | Wrote `analyze.py` (PC-histogram × disassembly join) and the charts | Conclusions in the report |

Every number in `results/` is produced by `scripts/run_all.sh` and can be regenerated.
No number was typed in by hand or by the AI.
