#ifndef BIGRAM_LM_H
#define BIGRAM_LM_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct bg_model bg_model;
typedef enum { BG_OK, BG_INVALID, BG_LIMIT, BG_NOMEM } bg_status;

/* Model owns its tables. Release with bg_free. Vocabulary 2..512. */
bg_status bg_create(uint32_t vocab, bg_model **out);
void bg_free(bg_model *model);
uint32_t bg_vocab(const bg_model *model);
/* One ordered edge. No implied start, end, or prior context. */
bg_status bg_observe(bg_model *model, uint32_t from, uint32_t to);
bg_status bg_loss(const bg_model *model, uint32_t from, uint32_t to, double *nats);
bg_status bg_greedy(const bg_model *model, uint32_t from, uint32_t *next);
/* In/out state and output ID must be distinct locations. */
bg_status bg_sample(const bg_model *model, uint32_t from, uint32_t *state, uint32_t *next);
/* Caller frees a successful dump with free. Load makes an independent copy. */
bg_status bg_dump(const bg_model *model, uint8_t **data, size_t *size);
bg_status bg_load(const uint8_t *data, size_t size, bg_model **out);

#ifdef __cplusplus
}
#endif
#endif
