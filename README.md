# BigramLM 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Train, save, restore and sample a first-order count language model. This
CPU-only baseline estimates the next token from exactly one previous token.
It stores a dense matrix of learned integer transition counts. There are no
neural weights, gradients, external packages, network calls or pretrained data.

## Quick start

Use Python 3.9+ on its own or build the native CLIs with Make, C11 and C++17
in a POSIX shell. Use fresh output names. Redirection overwrites files before
the program runs, so keep each input checkpoint separate from its output.

~~~sh
make
printf '0 1 2\n0 1 3\n' | ./build/lm-c train 4 > first.bgm
printf '0 1 2 0\n' | ./build/lm-cpp evaluate first.bgm
python3 python/lm_cli.py greedy first.bgm 0
./build/lm-c generate first.bgm 0 12 42
printf '1 2\n' | python3 python/lm_cli.py resume first.bgm > second.bgm
~~~

The mean loss is about **1.0593512768** nats per transition. Greedy prediction
returns **1**. The generated line is **1 0 1 1 2 0 1 0 3 3 3 1**.

## CLI contract

All three commands share a protocol. Replace **lm** with **./build/lm-c**,
**./build/lm-cpp** or **python3 python/lm_cli.py**.

| Command | Standard input | Standard output |
| --- | --- | --- |
| lm train VOCAB | ID documents | New binary checkpoint |
| lm resume MODEL | Additional whole documents | Updated binary checkpoint |
| lm evaluate MODEL | ID documents | Mean negative log likelihood, natural log |
| lm greedy MODEL ID | Unused | Most likely next ID, ties to lowest ID |
| lm generate MODEL ID STEPS SEED | Unused | STEPS sampled IDs after the initial ID, separated by spaces and terminated with LF |

MODEL is a binary checkpoint path. VOCAB ranges from 2 to 512. IDs range
from zero through VOCAB minus one. Use unsigned ASCII decimal integers
without leading zeroes. ASCII whitespace separates IDs. Only LF ends a
document. CRLF works, while CR alone leaves the same context. A final
unterminated document is accepted. For empty or single-token documents there
are zero transitions. Empty training creates a uniform model. Evaluation
requires at least one transition and accepts at most 2^53 transitions.

There is no inferred start or end token. Include those IDs explicitly in
each document if desired. Resuming adds counts from whole documents without
a transition from the previous run. To reproduce training exactly, checkpoint
at a document boundary, record the data position and use the same mapping
of IDs to tokens. There is no mid-document cursor or optimizer state.

Status 0 denotes success, 1 an I/O or allocation error, and 2 an invalid
argument, checkpoint, ID stream or count. Check the exit code before adopting
an output. Input documents are processed incrementally without a line-size
cap. Bound the input stream and runtime externally for untrusted jobs.

## Model and sampling

For vocabulary size V, the probability of token j following i is
**(count[i,j] + 1) / (row_total[i] + V)**. Training increments one cell per
observed adjacent pair. Evaluating computes the arithmetic mean of the
negative natural logarithm of those probabilities over observed pairs, using
compensated floating-point accumulation. Tiny platform-dependent differences
in logs are possible. Row totals must not exceed 4,294,967,295 minus V.

STEPS ranges from 0 to 65,536. SEED is an unsigned 32-bit integer. Sampling
does not stop at any special token. For every draw perform the following.

1. Advance state from its initial seed using (1664525 × state + 1013904223)
   modulo 2^32.
2. Compute floor(state × (row_total + V) / 2^32) with an integer product.
3. Visit IDs in ascending order, accumulating count + 1. Choose the first
   ID where the cumulative weight exceeds that target.

This reproducible generator has finite resolution and is unsuitable for
security. A small corpus and heavy add-one smoothing can give diffuse
predictions. Low training loss alone does not establish generalization.

## Reuse the libraries

| Language | Files and constructor | Operations |
| --- | --- | --- |
| C11 | c/bigram.h and c/bigram.c, link -lm. bg_create(v, &m) | bg_vocab, bg_observe, bg_loss, bg_greedy, bg_sample, bg_dump, bg_load, bg_free |
| C++17 | cpp/bigram.hpp, bigram::Model m(v) | vocab(), observe, loss, greedy, sample, dump, static load |
| Python | python/bigram.py, Model(v) | vocab property, observe, loss, greedy, sample, dump, Model.load |

The common directory serves only the native CLIs. Observe and loss take a
source ID and destination ID. Greedy takes a source ID. Sample takes a source
ID and generator state. C uses the output pointers described in the header.
Release dump buffers with free and models with bg_free. C++ updates state by
reference. Python returns a pair of the next token and updated state.

C returns BG_OK, BG_INVALID, BG_LIMIT or BG_NOMEM. C++ throws standard
exceptions including invalid_argument, overflow_error and bad_alloc.
Python raises TypeError, ValueError, OverflowError or MemoryError. Check
integer ranges before converting to unsigned native API types. Model updates
are local to each object. Synchronize concurrent writes externally.

## BGM1 portable format

The binary file starts with four literal ASCII bytes BGM1, followed by a
little-endian unsigned 32-bit V, then V × V little-endian unsigned 32-bit
counts in source-major row order. A final little-endian unsigned 32-bit
CRC-32 covers every preceding byte, using the zlib.crc32 convention. The
exact length is 12 + 4V² bytes, at most 1,048,588. Loaders validate framing,
version, dimensions, CRC and row totals. The checksum detects accidental
damage. It does not authenticate the source. Keep vocabulary and tokenizer
metadata alongside the model. Counts can expose training patterns.

## Verification and local timing

~~~sh
make test
make bench
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 make sanitize
make clean
~~~

Tests passed 141 CLI invocations per normal and native sanitizer run, with
leak checking disabled under tracing. They include all nine trainer-to-reader
combinations, exact resumed checkpoints versus uninterrupted training,
analytical loss, reproducible draws, document and input block boundaries,
corruption, count overflow, malformed IDs and absent files. The sanitizer
target uses Linux GCC-compatible flags.

A local Linux x86-64 run measured about 28.70, 18.65 and 1.28 million
training transitions per second for C, C++ and Python respectively. GCC/G++
14.2 used -O2. Python was 3.12. Timings include process startup, stdin and
checkpoint output, taking the median of three runs over 50,000 synthetic
ten-token documents with 32 classes. Re-run for deployment measurements.
