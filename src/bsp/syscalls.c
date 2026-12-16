/* HTIF console / exit for Spike, plus the few libc pieces the program needs. */
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include "bsp.h"

volatile uint64_t tohost __attribute__((section(".tohost"), aligned(64)));
volatile uint64_t fromhost __attribute__((section(".tohost"), aligned(64)));

/* syscall through the HTIF "magic memory" protocol (device 0) */
static volatile uint64_t magic_mem[8] __attribute__((aligned(64)));

static void htif_syscall(uint64_t n, uint64_t a0, uint64_t a1, uint64_t a2)
{
  magic_mem[0] = n;
  magic_mem[1] = a0;
  magic_mem[2] = a1;
  magic_mem[3] = a2;
  __sync_synchronize();
  tohost = (uint64_t)(uintptr_t)magic_mem;
  while (fromhost == 0)
    ;
  fromhost = 0;
  __sync_synchronize();
}

static char obuf[256];
static size_t olen;

static void flush(void)
{
  if (olen) {
    htif_syscall(64 /* SYS_write */, 1, (uint64_t)(uintptr_t)obuf, olen);
    olen = 0;
  }
}

void bsp_putchar(char c)
{
  obuf[olen++] = c;
  if (c == '\n' || olen == sizeof(obuf))
    flush();
}

void htif_exit(int code)
{
  flush();
  tohost = ((uint64_t)code << 1) | 1;
  for (;;)
    ;
}

void trap_handler(uint64_t mcause, uint64_t mepc, uint64_t mtval)
{
  bsp_printf("\n*** TRAP mcause=%lu mepc=0x%lx mtval=0x%lx", mcause, mepc, mtval);
  if (mcause == 2)
    bsp_printf(" (illegal instruction: custom instruction used without --extension=xqnn?)");
  bsp_printf("\n");
  htif_exit(3);
}

/* ---- tiny printf: %d %u %x %s %c with optional l/ll, width and '0' flag ---- */
static void put_uint(uint64_t v, unsigned base, int width, char pad, int neg)
{
  char tmp[24];
  int n = 0;
  do {
    unsigned d = (unsigned)(v % base);
    tmp[n++] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
    v /= base;
  } while (v);
  if (neg)
    tmp[n++] = '-';
  while (n < width--)
    bsp_putchar(pad);
  while (n)
    bsp_putchar(tmp[--n]);
}

void bsp_printf(const char *fmt, ...)
{
  va_list ap;
  va_start(ap, fmt);
  for (; *fmt; fmt++) {
    if (*fmt != '%') {
      bsp_putchar(*fmt);
      continue;
    }
    fmt++;
    char pad = ' ';
    int width = 0, lng = 0;
    if (*fmt == '0') {
      pad = '0';
      fmt++;
    }
    while (*fmt >= '0' && *fmt <= '9')
      width = width * 10 + (*fmt++ - '0');
    while (*fmt == 'l') {
      lng++;
      fmt++;
    }
    switch (*fmt) {
    case 'd': {
      int64_t v = lng ? va_arg(ap, int64_t) : va_arg(ap, int);
      put_uint(v < 0 ? (uint64_t)(-v) : (uint64_t)v, 10, width, pad, v < 0);
      break;
    }
    case 'u':
      put_uint(lng ? va_arg(ap, uint64_t) : va_arg(ap, unsigned), 10, width, pad, 0);
      break;
    case 'x':
      put_uint(lng ? va_arg(ap, uint64_t) : va_arg(ap, unsigned), 16, width, pad, 0);
      break;
    case 's': {
      const char *s = va_arg(ap, const char *);
      while (*s)
        bsp_putchar(*s++);
      break;
    }
    case 'c':
      bsp_putchar((char)va_arg(ap, int));
      break;
    default:
      bsp_putchar(*fmt);
    }
  }
  va_end(ap);
}

/* GCC may emit calls to these even with -ffreestanding */
void *memcpy(void *d, const void *s, size_t n)
{
  uint8_t *dp = d;
  const uint8_t *sp = s;
  while (n--)
    *dp++ = *sp++;
  return d;
}

void *memset(void *d, int c, size_t n)
{
  uint8_t *dp = d;
  while (n--)
    *dp++ = (uint8_t)c;
  return d;
}
