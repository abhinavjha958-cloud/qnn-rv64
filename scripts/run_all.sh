#!/usr/bin/env bash
# Reproduce every midterm number: export -> build -> verify ISA -> run B0/B1/X1/X2 -> analyze.
# Usage: scripts/run_all.sh            (needs scripts/setup_tools.sh to have been run)
set -euo pipefail
cd "$(dirname "$0")/.."
SPIKE="${SPIKE:-$HOME/tools/spike/bin/spike}"
PYTHON="${PYTHON:-$HOME/venv/bin/python}"
B=build
ISA="rv64imc_zicsr"

make PYTHON="$PYTHON" model all

echo "== Xqnn instruction verification"
"$SPIKE" --isa=$ISA --extension=xqnn $B/test_xqnn.elf | tee $B/test_xqnn.log
grep -q "XQNN TEST PASS" $B/test_xqnn.log


run() {  # cfg, extension flag
  local c=$1 ext=$2
  echo "== $c ($ext)"
  # stdout -> .log, stderr (PC histogram) -> .hist
  "$SPIKE" --isa=$ISA $ext -g $B/$c.elf > $B/$c.log 2> $B/$c.hist || { cat $B/$c.log; exit 1; }
  grep -E "RESULT|TOTAL_INSTRET|TOP5" $B/$c.log
  "$SPIKE" --isa=$ISA $ext $B/bench_$c.elf > $B/bench_$c.log
  cat $B/bench_$c.log
}
run b0 ""
run b1 ""
run x1 "--extension=xqnn"
run x2 "--extension=xqnn"

echo "== Negative test: X2 without the extension must trap"
if "$SPIKE" --isa=$ISA $B/bench_x2.elf > $B/x2_noext.log 2>&1; then
  echo "unexpected: X2 ran without --extension"; exit 1
fi
grep TRAP $B/x2_noext.log

$PYTHON -I scripts/analyze.py $B results
cp $B/test_xqnn.log results/
