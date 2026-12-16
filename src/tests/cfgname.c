/* cfg_name for programs that do not link src/main.c */
#include "nn/xqnn.h"
#if CFG == 0
const char *const cfg_name = "B0";
#elif CFG == 1
const char *const cfg_name = "B1";
#elif CFG == 2
const char *const cfg_name = "X1";
#else
const char *const cfg_name = "X2";
#endif
