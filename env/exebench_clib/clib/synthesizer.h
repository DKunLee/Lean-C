/* MIT License — ExeBench FACC synthesizer runtime helpers. */
#ifndef EXEBENCH_CLIB_SYNTHESIZER_H
#define EXEBENCH_CLIB_SYNTHESIZER_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_STRING_SIZE 2048

#define POWER_OF_TWO(x) (((x) > 0) && (((x) & ((x) - 1)) == 0))
#define GREATER_THAN(x, y) ((x) > (y))
#define GREATER_THAN_OR_EQUAL(x, y) ((x) >= (y))
#define LESS_THAN(x, y) ((x) < (y))
#define LESS_THAN_OR_EQUAL(x, y) ((x) <= (y))
#define PRIM_EQUAL(x, y) ((x) == (y))
#define FLOAT_EQUAL(x, y) (fabs((double)(x) - (double)(y)) < 1e-4)

#define Pow2(x) (1 << (x))
#define IntDivide(x, y) ((x) / (y))
#define Multiply(x, y) ((x) * (y))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  float f32_1;
  float f32_2;
} facc_2xf32_t;

typedef struct {
  float f64_1;
  float f64_2;
} facc_2xf64_t;

void *facc_malloc(size_t alignment, size_t size);
void facc_free(void *pointer);
void facc_strcopy(char *str_in, char *str_out);

#ifdef __cplusplus
}
#endif

#endif /* EXEBENCH_CLIB_SYNTHESIZER_H */
