# Build the bare-metal inference program in 4 configurations:
#   B0 = baseline RV64IMC, B1 = SW-optimized RV64IMC, X1 = +qmac8, X2 = +qmac8 +qrequant
# plus the Xqnn instruction test, and native host builds for debugging.

CROSS   ?= riscv64-unknown-elf-
CC      := $(CROSS)gcc
OBJDUMP := $(CROSS)objdump
SIZE    := $(CROSS)size
SPIKE   ?= $(HOME)/tools/spike/bin/spike
PYTHON  ?= $(HOME)/venv/bin/python

ARCH    := -march=rv64imc_zicsr -mabi=lp64   # Zicsr only for minstret/mtvec access
CFLAGS  := $(ARCH) -O2 -g -mcmodel=medany -ffreestanding -fno-builtin -fno-common \
           -fno-tree-loop-distribute-patterns -Wall -Wextra -Isrc -Isrc/model
LDFLAGS := $(ARCH) -nostdlib -nostartfiles -static -T src/bsp/link.ld -Wl,--gc-sections -Wl,--no-warn-rwx-segments
LIBS    := -lgcc

B       := build
MODEL   := models/efficientnet_lite0_int8.tflite
IMAGE   := models/grace_hopper.jpg
GEN     := src/model/model_layers.h src/model/model.bin

BSP     := src/bsp/crt.S src/bsp/syscalls.c
NN      := src/main.c src/nn/kernels_b0.c src/nn/kernels_opt.c src/nn/kernels_common.c src/model/model_blob.S
HDRS    := $(wildcard src/*/*.h) spike-ext/xqnn_ref.h

CFGS    := b0 b1 x1 x2
cfgnum   = $(if $(filter b0,$1),0,$(if $(filter b1,$1),1,$(if $(filter x1,$1),2,3)))

.PHONY: all model elfs bench run test clean host
all: elfs bench $(B)/test_xqnn.elf

bench: $(foreach c,$(CFGS),$(B)/bench_$(c).elf)
$(B)/bench_%.elf: $(BSP) src/tests/bench.c src/nn/kernels_b0.c src/nn/kernels_opt.c $(HDRS) src/bsp/link.ld
	@mkdir -p $(B)
	$(CC) $(CFLAGS) -DCFG=$(call cfgnum,$*) -DBENCH_CFG_NAME $(LDFLAGS) $(BSP) src/tests/bench.c \
	  src/nn/kernels_b0.c src/nn/kernels_opt.c src/tests/cfgname.c $(LIBS) -o $@

model: $(GEN)
$(B)/golden.npz: $(MODEL) $(IMAGE) scripts/reference.py
	@mkdir -p $(B)
	$(PYTHON) -I scripts/reference.py $(MODEL) $(IMAGE) $@
$(GEN): $(B)/golden.npz scripts/export_model.py
	$(PYTHON) -I scripts/export_model.py $(MODEL) $(B)/golden.npz src/model

elfs: $(foreach c,$(CFGS),$(B)/$(c).elf)

$(B)/%.elf: $(BSP) $(NN) $(HDRS) $(GEN) src/bsp/link.ld
	@mkdir -p $(B)
	$(CC) $(CFLAGS) -DCFG=$(call cfgnum,$*) -Wa,-Isrc/model $(LDFLAGS) $(BSP) $(NN) $(LIBS) -o $@
	$(OBJDUMP) -d $@ > $(B)/$*.dis
	@if grep -qE '^\s+[0-9a-f]+:\s+[0-9a-f]+\s+f[a-z]+\.[sdq]\b' $(B)/$*.dis; then \
	  echo "ERROR: floating-point instruction found in $@"; exit 1; fi

$(B)/test_xqnn.elf: $(BSP) src/tests/test_xqnn.c $(HDRS) src/bsp/link.ld
	@mkdir -p $(B)
	$(CC) $(CFLAGS) -DCFG=3 $(LDFLAGS) $(BSP) src/tests/test_xqnn.c $(LIBS) -o $@

# Native x86 build of the same engine (functional debugging only).
host: $(foreach c,$(CFGS),$(B)/host_$(c))
$(B)/host_%: $(NN) src/bsp/host.c $(HDRS) $(GEN)
	@mkdir -p $(B)
	gcc -O2 -g -Wall -Isrc -Isrc/model -Wa,-Isrc/model -DCFG=$(call cfgnum,$*) src/bsp/host.c $(NN) -o $@

test: $(B)/test_xqnn.elf
	$(SPIKE) --isa=rv64imc --extension=xqnn $<

run: elfs
	scripts/run_all.sh

clean:
	rm -rf $(B)
