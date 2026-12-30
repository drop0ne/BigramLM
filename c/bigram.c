#include "bigram.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(SIZE_MAX >= UINT32_MAX, "BigramLM needs at least 32-bit size_t");
struct bg_model {
    uint32_t v;
    uint32_t totals[512];
    uint32_t cells[];
};

bg_status bg_create(uint32_t v, bg_model **out)
{
    if (!out) return BG_INVALID;
    *out = NULL;
    if (v < 2 || v > 512) return BG_INVALID;
    bg_model *model = calloc(1, sizeof *model + v * v * sizeof(uint32_t));
    if (!model) return BG_NOMEM;
    model->v = v;
    *out = model;
    return BG_OK;
}

void bg_free(bg_model *m) { free(m); }
uint32_t bg_vocab(const bg_model *m) { return m ? m->v : 0; }

bg_status bg_observe(bg_model *m, uint32_t from, uint32_t to)
{
    if (!m || from >= m->v || to >= m->v) return BG_INVALID;
    /* Keep space for one pseudocount per class. */
    if (m->totals[from] == UINT32_MAX - m->v) return BG_LIMIT;
    ++m->cells[from * m->v + to];
    ++m->totals[from];
    return BG_OK;
}

bg_status bg_loss(const bg_model *m, uint32_t from, uint32_t to, double *nats)
{
    if (!m || !nats || from >= m->v || to >= m->v) return BG_INVALID;
    uint32_t weight = m->cells[from * m->v + to] + 1;
    *nats = log((double)(m->totals[from] + m->v) / weight);
    return BG_OK;
}

bg_status bg_greedy(const bg_model *m, uint32_t from, uint32_t *next)
{
    if (!m || !next || from >= m->v) return BG_INVALID;
    const uint32_t *row = m->cells + from * m->v;
    uint32_t winner = 0;
    for (uint32_t i = 1; i < m->v; ++i)
        if (row[i] > row[winner]) winner = i;
    *next = winner;
    return BG_OK;
}

bg_status bg_sample(const bg_model *m, uint32_t from, uint32_t *state, uint32_t *next)
{
    if (!m || !state || !next || state == next || from >= m->v) return BG_INVALID;
    *state = (uint32_t)(UINT64_C(1664525) * *state + 1013904223u);
    uint32_t total = m->totals[from] + m->v;
    uint32_t target = (uint32_t)(((uint64_t)*state * total) >> 32);
    const uint32_t *row = m->cells + from * m->v;
    for (uint32_t i = 0; i < m->v; ++i) {
        if (target <= row[i]) {
            *next = i;
            return BG_OK;
        }
        target -= row[i] + 1;
    }
    return BG_INVALID;  /* Unreachable for a consistent count matrix. */
}

static uint32_t checksum(const uint8_t *p, size_t n)
{
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    return ~crc;
}

static void put32(uint8_t *p, uint32_t x)
{
    for (unsigned i = 0; i < 4; ++i) p[i] = (uint8_t)(x >> (8 * i));
}

static uint32_t get32(const uint8_t *p)
{
    uint32_t x = 0;
    for (unsigned i = 0; i < 4; ++i) x |= (uint32_t)p[i] << (8 * i);
    return x;
}

bg_status bg_dump(const bg_model *m, uint8_t **data, size_t *size)
{
    if (data) *data = NULL;
    if (size) *size = 0;
    if (!m || !data || !size) return BG_INVALID;
    size_t count = m->v * m->v;
    size_t n = 12 + 4 * count;
    uint8_t *p = malloc(n);
    if (!p) return BG_NOMEM;
    memcpy(p, "BGM1", 4);
    put32(p + 4, m->v);
    for (size_t i = 0; i < count; ++i) put32(p + 8 + 4 * i, m->cells[i]);
    put32(p + n - 4, checksum(p, n - 4));
    *data = p;
    *size = n;
    return BG_OK;
}

bg_status bg_load(const uint8_t *data, size_t n, bg_model **out)
{
    if (!out) return BG_INVALID;
    *out = NULL;
    if (!data || n < 12 || memcmp(data, "BGM1", 4)) return BG_INVALID;
    uint32_t v = get32(data + 4);
    if (v < 2 || v > 512 || n != 12 + 4 * v * v ||
        get32(data + n - 4) != checksum(data, n - 4)) return BG_INVALID;
    bg_model *m;
    bg_status status = bg_create(v, &m);
    if (status != BG_OK) return status;
    for (size_t i = 0; i < v * v; ++i) {
        uint32_t value = get32(data + 8 + 4 * i);
        if (value > UINT32_MAX - v - m->totals[i / v]) {
            free(m);
            return BG_INVALID;
        }
        m->cells[i] = value;
        m->totals[i / v] += value;
    }
    *out = m;
    return BG_OK;
}
