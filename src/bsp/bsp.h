#pragma once
#include <stdint.h>

void bsp_putchar(char c);
void bsp_printf(const char *fmt, ...);
void htif_exit(int code) __attribute__((noreturn));

/* Retired-instruction counter (minstret). Spike increments it once per retired instruction. */
static inline uint64_t rdinstret(void)
{
#ifdef __riscv
  uint64_t v;
  asm volatile("csrr %0, minstret" : "=r"(v));
  return v;
#else
  return 0;
#endif
}
