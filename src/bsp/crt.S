# Minimal M-mode start-up for Spike (no pk, no OS).
  .section .text.init
  .globl _start
_start:
  .option push
  .option norelax
  la    gp, __global_pointer$
  .option pop
  la    sp, _stack_top
  la    t0, trap_entry
  csrw  mtvec, t0

  # zero .bss
  la    t0, __bss_start
  la    t1, __bss_end
1:
  bgeu  t0, t1, 2f
  sd    zero, 0(t0)
  addi  t0, t0, 8
  j     1b
2:
  call  main
  call  htif_exit
3:
  j     3b

  # Any trap (e.g. an Xqnn instruction on a core without the extension) is fatal:
  # report mcause / mepc / mtval and exit with an error code.
  .align 4
trap_entry:
  csrr  a0, mcause
  csrr  a1, mepc
  csrr  a2, mtval
  call  trap_handler
4:
  j     4b
