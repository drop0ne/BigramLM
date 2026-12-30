#include "bigram.hpp"
#include <cstdio>
#include <optional>
#include <stdint.h>

using app_model = std::optional<bigram::Model>;
static int app_create(app_model *m, uint32_t v) { m->emplace(v); return 0; }
static int app_load(app_model *m, const uint8_t *data, size_t n) {
    m->emplace(bigram::Model::load({reinterpret_cast<const char *>(data), n}));
    return 0;
}
static uint32_t app_vocab(app_model *m) { return (*m)->vocab(); }
static int app_observe(app_model *m, uint32_t a, uint32_t b) {
    (*m)->observe(a, b);
    return 0;
}
static double app_loss(app_model *m, uint32_t a, uint32_t b) { return (*m)->loss(a, b); }
static uint32_t app_greedy(app_model *m, uint32_t id) { return (*m)->greedy(id); }
static uint32_t app_sample(app_model *m, uint32_t id, uint32_t *state) {
    return (*m)->sample(id, *state);
}
static int app_dump(app_model *m) {
    const auto raw = (*m)->dump();
    return std::fwrite(raw.data(), 1, raw.size(), stdout) != raw.size();
}
#include "../common/driver.h"
int main(int argc, char **argv) {
    try {
        app_model model;
        return drive(argc, argv, &model);
    } catch (const std::bad_alloc &) {
        std::fputs("Allocation failure\n", stderr);
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
