/* Bare-metal linker script for Spike: RAM at 0x80000000 (Spike's default reset target). */
OUTPUT_ARCH("riscv")
ENTRY(_start)

SECTIONS
{
  . = 0x80000000;
  .text.init : { *(.text.init) }

  . = ALIGN(0x1000);
  .tohost : { *(.tohost) }          /* HTIF mailbox: Spike finds tohost/fromhost by symbol */

  . = ALIGN(0x1000);
  .text : { *(.text .text.*) }
  _etext = .;

  . = ALIGN(64);
  .rodata : { *(.rodata .rodata.*) *(.srodata .srodata.*) }

  . = ALIGN(64);
  .data : { *(.data .data.*) }
  .sdata : {
    __global_pointer$ = . + 0x800;
    *(.sdata .sdata.*)
  }

  . = ALIGN(64);
  .bss (NOLOAD) : {
    __bss_start = .;
    *(.sbss .sbss.*) *(.bss .bss.*) *(COMMON)
    . = ALIGN(64);
    __bss_end = .;
  }

  /* Activation arena etc.: not zeroed at boot (every byte is written before it is read). */
  . = ALIGN(64);
  .noinit (NOLOAD) : { *(.noinit .noinit.*) }

  . = ALIGN(16);
  . += 0x10000;
  _stack_top = .;
  _end = .;
}
