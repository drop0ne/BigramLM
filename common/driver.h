#ifndef BIGRAM_LM_CLI_H
#define BIGRAM_LM_CLI_H
/* Native CLI plumbing. No library includes this file. */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
static const char usage[] =
    "Usage: lm train VOCAB | resume MODEL | evaluate MODEL | greedy MODEL ID | generate MODEL ID STEPS SEED\n"
    "train/resume: read LF-delimited ID documents and write binary BGM1.\n";

static int number(const char *s, uint32_t limit, uint32_t *out)
{
    if (!*s || (s[0] == '0' && s[1])) return 0;
    uint64_t x = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9') return 0;
        x = 10 * x + (unsigned)(*s - '0');
        if (x > limit) return 0;
    }
    *out = (uint32_t)x;
    return 1;
}

static int consume(app_model *m, int evaluate)
{
    uint32_t id = 0, last = UINT32_MAX, v = app_vocab(m);
    int have = 0;
    uint64_t count = 0;
    double total = 0, compensation = 0;
    for (;;) {
        int ch = getchar();
        if (ch >= '0' && ch <= '9') {
            if (have && !id) return 2;
            id = id * 10u + (unsigned)(ch - '0');
            if (id >= v) return 2;
            have = 1;
            continue;
        }
        if (ch == EOF && ferror(stdin)) return 1;
        if (ch != EOF && ch != 32 && (ch < 9 || ch > 13)) return 2;
        if (have) {
            if (last != UINT32_MAX) {
                if (evaluate) {
                    if (count == UINT64_C(9007199254740992)) return 2;
                    double adjusted = app_loss(m, last, id) - compensation;
                    double next = total + adjusted;
                    compensation = (next - total) - adjusted;
                    total = next;
                    ++count;
                } else if (app_observe(m, last, id)) return 2;
            }
            last = id;
            id = 0;
            have = 0;
        }
        if (ch == '\n') last = UINT32_MAX;
        if (ch == EOF) break;
    }
    if (!evaluate) return app_dump(m);
    if (!count) return 2;
    return printf("%.17g\n", total / (double)count) < 0;
}

static int run(int argc, char **argv, app_model *m)
{
    if (argc == 2 && !strcmp(argv[1], "--help")) return fputs(usage, stdout) == EOF;
    if (argc < 3) return 2;
    const char *op = argv[1];
    uint32_t v = 0, id = 0, steps = 0, state = 0;
    int train = !strcmp(op, "train"), resume = !strcmp(op, "resume");
    int evaluate = !strcmp(op, "evaluate"), greedy = !strcmp(op, "greedy");
    if (train || resume || evaluate) {
        if (argc != 3) return 2;
    } else if (greedy || !strcmp(op, "generate")) {
        if (argc != (greedy ? 4 : 6) || !number(argv[3], 511, &id)) return 2;
        if (!greedy && (!number(argv[4], 65536, &steps) ||
                        !number(argv[5], UINT32_MAX, &state))) return 2;
    } else return 2;
    int status;
    if (train) {
        if (!number(argv[2], 512, &v) || v < 2) return 2;
        status = app_create(m, v);
    } else {
        static uint8_t wire[12 + 4 * 512 * 512 + 1];
        FILE *f = fopen(argv[2], "rb");
        if (!f) return 1;
        size_t size = fread(wire, 1, sizeof wire, f);
        int failed = ferror(f);
        if (fclose(f) || failed) return 1;
        status = app_load(m, wire, size);
    }
    if (status) return status;
    if (train || resume || evaluate) return consume(m, evaluate);
    if (id >= app_vocab(m)) return 2;
    if (greedy) return printf("%" PRIu32 "\n", app_greedy(m, id)) < 0;
    for (uint32_t i = 0; i < steps; ++i) {
        id = app_sample(m, id, &state);
        if (printf("%s%" PRIu32, i ? " " : "", id) < 0) return 1;
    }
    return putchar('\n') == EOF;
}

static int drive(int argc, char **argv, app_model *m)
{
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0)
        return 1;
#endif
    int status = run(argc, argv, m);
    if (fflush(stdout) || ferror(stdout)) status = 1;
    if (status == 1) fputs("I/O or allocation failure\n", stderr);
    if (status == 2) fputs("Invalid arguments, model, ID stream or transition count.\n", stderr);
    return status;
}
#endif
