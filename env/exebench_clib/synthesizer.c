/* MIT License — ExeBench FACC synthesizer runtime helpers. */
#include "clib/synthesizer.h"

void *facc_malloc(size_t alignment, size_t size) {
  size_t align = alignment;
  if (align < sizeof(void *)) {
    align = sizeof(void *);
  } else if (align % sizeof(void *) != 0) {
    size_t rem_a = align % sizeof(void *);
    if (align > SIZE_MAX - (sizeof(void *) - rem_a)) {
      return NULL;
    }
    align += sizeof(void *) - rem_a;
  }
  size_t payload = size > 0 ? size : 1;
  if (payload > SIZE_MAX - align || payload + align > SIZE_MAX - sizeof(void *)) {
    return NULL;
  }
  size_t total = payload + align + sizeof(void *);
  void *raw = malloc(total);
  if (raw == NULL) {
    return NULL;
  }
  uintptr_t base = (uintptr_t)raw + sizeof(void *);
  size_t rem = base % align;
  uintptr_t aligned = rem == 0 ? base : (base + (align - rem));
  ((void **)aligned)[-1] = raw;
  return (void *)aligned;
}

void facc_free(void *pointer) {
  if (pointer == NULL) {
    return;
  }
  void *raw = ((void **)pointer)[-1];
  free(raw);
}

void facc_strcopy(char *str_in, char *str_out) {
  if (str_in == NULL || str_out == NULL) {
    return;
  }
  strcpy(str_out, str_in);
}
