# Pull the exported weight blob into the image (.incbin searches the -I paths given to the assembler).
  .section .rodata.model, "a"
  .balign 64
  .globl model_blob
model_blob:
  .incbin "model.bin"
  .balign 64
