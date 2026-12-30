#include "bigram.h"
#include <stdio.h>
#include <stdlib.h>

typedef bg_model *app_model;
static int translate(bg_status s) { return s == BG_OK ? 0 : s == BG_NOMEM ? 1 : 2; }
static int app_create(app_model *m, uint32_t v) { return translate(bg_create(v, m)); }
static int app_load(app_model *m, const uint8_t *data, size_t n) {
    return translate(bg_load(data, n, m));
}
static uint32_t app_vocab(app_model *m) { return bg_vocab(*m); }
static int app_observe(app_model *m, uint32_t a, uint32_t b) {
    return translate(bg_observe(*m, a, b));
}
/* The driver validates IDs before querying this loaded model. */
static double app_loss(app_model *m, uint32_t a, uint32_t b) {
    double result = 0;
    bg_loss(*m, a, b, &result);
    return result;
}
static uint32_t app_greedy(app_model *m, uint32_t id) {
    uint32_t result = 0;
    bg_greedy(*m, id, &result);
    return result;
}
static uint32_t app_sample(app_model *m, uint32_t id, uint32_t *state) {
    uint32_t result = 0;
    bg_sample(*m, id, state, &result);
    return result;
}
static int app_dump(app_model *m) {
    uint8_t *data;
    size_t n;
    int status = translate(bg_dump(*m, &data, &n));
    if (!status && fwrite(data, 1, n, stdout) != n) status = 1;
    free(data);
    return status;
}
#include "../common/driver.h"
int main(int argc, char **argv) {
    app_model model = NULL;
    int status = drive(argc, argv, &model);
    bg_free(model);
    return status;
}
