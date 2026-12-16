#!/usr/bin/env bash
# Install the RISC-V toolchain + build Spike with the Xqnn custom extension.
# Usage: scripts/setup_tools.sh [TOOLS_DIR]   (default: $HOME/tools)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="${1:-$HOME/tools}"
SPIKE_SRC="$TOOLS/riscv-isa-sim"
SPIKE_PREFIX="$TOOLS/spike"

if ! command -v riscv64-unknown-elf-gcc >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf \
       device-tree-compiler libboost-regex-dev libboost-system-dev build-essential \
       python3-venv git
fi

mkdir -p "$TOOLS"
[ -d "$SPIKE_SRC" ] || git clone https://github.com/riscv-software-src/riscv-isa-sim.git "$SPIKE_SRC"
git -C "$SPIKE_SRC" submodule update --init --recursive

# Drop the extension into Spike's customext/ and register it in the makefile fragment.
cp "$REPO/spike-ext/xqnn.cc" "$REPO/spike-ext/xqnn_ref.h" "$SPIKE_SRC/customext/"
grep -q 'xqnn.cc' "$SPIKE_SRC/customext/customext.mk.in" || \
  sed -i 's/^customext_srcs = \\$/customext_srcs = \\\n\txqnn.cc \\/' "$SPIKE_SRC/customext/customext.mk.in"

mkdir -p "$SPIKE_SRC/build"
cd "$SPIKE_SRC/build"
[ -f Makefile ] || ../configure --prefix="$SPIKE_PREFIX"
make -j"${JOBS:-3}"   # Spike C++ files need ~1-2 GB each; keep low on small WSL VMs
make install
echo "Spike installed to $SPIKE_PREFIX/bin/spike"
