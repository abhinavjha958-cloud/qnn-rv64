# Results: EfficientNet-Lite0 W8A8 on RV64IMC (Spike)

Total MACs per inference: **385,187,552**. Instruction counts are `minstret` deltas around each layer (inference only; checksums and printing excluded).

## Total dynamic instructions

| Config | Dynamic instructions | vs B0 | vs B1 | MAC/instr | instr/MAC | (ld+st)/MAC | custom % | kernel code (B) | Correctness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B0 baseline RV64IMC | 4,538,968,592 | 1.0x | 0.47x | 0.0849 | 11.7838 | 2.7909 | 0.0 | 2,820 | RESULT PASS (61/61 layers match TFLite) |
| B1 SW-optimized RV64IMC | 2,132,081,299 | 2.129x | 1.0x | 0.1807 | 5.5352 | 1.4442 | 0.0 | 4,836 | RESULT PASS (61/61 layers match TFLite) |
| X1 +qmac8 | 837,400,712 | 5.42x | 2.546x | 0.46 | 2.174 | 0.4056 | 5.26 | 4,750 | RESULT PASS (61/61 layers match TFLite) |
| X2 +qmac8 +qrequant | 552,985,674 | 8.208x | 3.856x | 0.6966 | 1.4356 | 0.4089 | 9.23 | 3,064 | RESULT PASS (61/61 layers match TFLite) |

## Instruction mix (inference kernels, from Spike PC histogram)

| Config | load | store | ALU | mul | div | branch/jump | qmac8 | qrequant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1,068,065,029 (23.5%) | 6,951,786 (0.2%) | 2,250,828,340 (49.6%) | 522,001,270 (11.5%) | 1,280 (0.0%) | 691,118,448 (15.2%) | 0 (0.0%) | 0 (0.0%) |
| B1 | 538,378,193 (25.3%) | 17,899,135 (0.8%) | 1,034,742,354 (48.5%) | 391,142,099 (18.3%) | 1,280 (0.0%) | 149,915,799 (7.0%) | 0 (0.0%) | 0 (0.0%) |
| X1 | 146,156,708 (17.5%) | 10,086,720 (1.2%) | 486,299,737 (58.1%) | 38,479,571 (4.6%) | 1,280 (0.0%) | 112,291,441 (13.4%) | 44,082,816 (5.3%) | 0 (0.0%) |
| X2 | 145,299,938 (26.3%) | 12,204,815 (2.2%) | 249,850,444 (45.2%) | 31,530,763 (5.7%) | 1,280 (0.0%) | 63,064,371 (11.4%) | 44,082,816 (8.0%) | 6,948,808 (1.3%) |

## Per-operator contribution

| Operator | MACs | B0 instr (share) | B1 instr (share) | X1 instr (share) | X2 instr (share) | B0 instr/MAC or /out | B1 instr/MAC or /out | X1 instr/MAC or /out | X2 instr/MAC or /out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CONV 3x3 (stem, im2col) | 10,838,016 | 218,902,446 (4.82%) | 78,047,055 (3.66%) | 29,840,457 (3.56%) | 13,463,892 (2.43%) | 20.198 | 7.201 | 2.753 | 1.242 |
| DEPTHWISE CONV | 34,532,064 | 1,106,225,332 (24.37%) | 466,018,247 (21.86%) | 466,018,247 (55.65%) | 367,442,849 (66.45%) | 32.035 | 13.495 | 13.495 | 10.641 |
| CONV 1x1 (pointwise) | 338,537,472 | 3,190,041,928 (70.28%) | 1,569,403,793 (73.61%) | 327,573,571 (39.12%) | 161,800,140 (29.26%) | 9.423 | 4.636 | 0.968 | 0.478 |
| ADD (residual) | 0 | 12,776,215 (0.28%) | 12,776,215 (0.6%) | 12,776,215 (1.53%) | 9,107,835 (1.65%) | 60.81/out | 60.81/out | 60.81/out | 43.35/out |
| AVG POOL | 0 | 342,570 (0.01%) | 342,570 (0.02%) | 342,570 (0.04%) | 342,570 (0.06%) | 267.63/out | 267.63/out | 267.63/out | 267.63/out |
| FULLY CONNECTED | 1,280,000 | 10,340,087 (0.23%) | 5,153,405 (0.24%) | 509,638 (0.06%) | 488,374 (0.09%) | 8.078 | 4.026 | 0.398 | 0.382 |
| SOFTMAX | 0 | 340,014 (0.01%) | 340,014 (0.02%) | 340,014 (0.04%) | 340,014 (0.06%) | 340.01/out | 340.01/out | 340.01/out | 340.01/out |

## Microbenchmarks

| Benchmark | B0 | B1 | X1 | X2 | unit |
|---|---:|---:|---:|---:|---|
| dot product (4 ch x K=1152) | 7.7554 | 3.7563 | 0.4104 | 0.4104 | instr/MAC |
| requantization (4096 outputs) | 63.075 | 47.572 | 47.572 | 8.003 | instr/output |
| pointwise conv 14x14x672->192 | 8.1785 | 4.0799 | 0.4493 | 0.3875 | instr/MAC |

## Hottest functions (PC histogram)

- **B0**: `conv_ref` 70.2%, `k_dw` 21.7%, `requant_sw` 7.8%, `k_add` 0.3%, `k_avgpool` 0.0%, `exp_neg` 0.0%
- **B1**: `gemm_i8` 77.3%, `k_dw` 21.9%, `k_add` 0.6%, `im2col` 0.2%, `k_avgpool` 0.0%, `exp_neg` 0.0%
- **X1**: `k_dw` 55.7%, `gemm_i8` 42.1%, `k_add` 1.5%, `im2col` 0.6%, `k_avgpool` 0.0%, `exp_neg` 0.0%
- **X2**: `k_dw` 66.4%, `gemm_i8` 30.9%, `k_add` 1.6%, `im2col` 0.9%, `k_avgpool` 0.1%, `exp_neg` 0.0%

## Functional check

- B0: RESULT PASS (61/61 layers match TFLite); top-5 (class:uint8 prob) 834:54 652:45 457:31 906:14 667:12
- B1: RESULT PASS (61/61 layers match TFLite); top-5 (class:uint8 prob) 834:54 652:45 457:31 906:14 667:12
- X1: RESULT PASS (61/61 layers match TFLite); top-5 (class:uint8 prob) 834:54 652:45 457:31 906:14 667:12
- X2: RESULT PASS (61/61 layers match TFLite); top-5 (class:uint8 prob) 834:54 652:45 457:31 906:14 667:12
