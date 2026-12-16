/* Host (x86) stand-ins for the bare-metal BSP, for functional debugging. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include "bsp.h"

void bsp_putchar(char c) { putchar(c); }

void bsp_printf(const char *fmt, ...)
{
  va_list ap;
  va_start(ap, fmt);
  vprintf(fmt, ap);
  va_end(ap);
}

void htif_exit(int code) { exit(code); }
