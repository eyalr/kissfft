/*
 * This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 * SPDX-License-Identifier: BSD-3-Clause
 * See COPYING file for more information.
 */

#include "kiss_partfir.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static float *read_impulse(const char *name, size_t *taps)
{
    FILE *file = fopen(name, "rb");
    float buf[1024];
    float *impulse = NULL;
    size_t capacity = 0, bytes;

    if (!file)
        return NULL;
    *taps = 0;
    while ((bytes = fread(buf, 1, sizeof(buf), file)) != 0) {
        size_t count = bytes / sizeof(float);
        if (bytes % sizeof(float) || *taps > SIZE_MAX / sizeof(float) - count)
            goto fail;
        if (*taps + count > capacity) {
            size_t needed = *taps + count;
            float *grown;
            if (capacity <= SIZE_MAX / sizeof(float) / 2 && capacity * 2 > needed)
                needed = capacity * 2;
            grown = realloc(impulse, needed * sizeof(float));
            if (!grown)
                goto fail;
            impulse = grown;
            capacity = needed;
        }
        memcpy(impulse + *taps, buf, bytes);
        *taps += count;
    }
    if (ferror(file) || !*taps)
        goto fail;
    fclose(file);
    return impulse;

fail:
    fclose(file);
    free(impulse);
    return NULL;
}

static int filter(kiss_partfir *fir, float *input, float *output, size_t block,
                  size_t tail)
{
    const size_t block_bytes = block * sizeof(float);
    size_t bytes;
    int seen_input = 0;

    while ((bytes = fread(input, 1, block_bytes, stdin)) != 0) {
        size_t count = bytes / sizeof(float);
        size_t extra = block - count < tail ? block - count : tail;
        if (ferror(stdin) || bytes % sizeof(float))
            return 0;
        seen_input = 1;
        memset(input + count, 0, block_bytes - bytes);
        kiss_partfir_block(fir, input, output);
        if (fwrite(output, sizeof(float), count + extra, stdout) != count + extra)
            return 0;
        tail -= extra;
        if (count < block)
            break;
    }
    if (ferror(stdin))
        return 0;
    memset(input, 0, block_bytes);
    while (seen_input && tail) {
        size_t count = block < tail ? block : tail;
        kiss_partfir_block(fir, input, output);
        if (fwrite(output, sizeof(float), count, stdout) != count)
            return 0;
        tail -= count;
    }
    return fflush(stdout) == 0;
}

int main(int argc, char **argv)
{
    kiss_partfir *fir;
    float *impulse, *input, *output;
    size_t taps, block;
    unsigned long long parsed;
    char *end;
    int uniform = argc > 1 && !strcmp(argv[1], "-u");
    int ok;

    if (argc != 3 + uniform) {
        fprintf(stderr, "usage: %s [-u] block impulse.f32 < input.f32 > output.f32\n",
                argv[0]);
        return 1;
    }
    errno = 0;
    parsed = strtoull(argv[1 + uniform], &end, 10);
    if (errno || parsed > SIZE_MAX || *end ||
        argv[1 + uniform][0] < '1' || argv[1 + uniform][0] > '9') {
        fprintf(stderr, "invalid block size\n");
        return 1;
    }
    block = (size_t)parsed;
    impulse = read_impulse(argv[2 + uniform], &taps);
    if (!impulse) {
        fprintf(stderr, "could not read a nonempty, complete float impulse\n");
        return 1;
    }
    fir = kiss_partfir_alloc(impulse, taps, block, uniform);
    free(impulse);
    if (!fir) {
        fprintf(stderr, "unsupported block size or insufficient memory\n");
        return 1;
    }

#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) {
        kiss_partfir_free(fir);
        return 1;
    }
#endif

    input = malloc(block * sizeof(float));
    output = malloc(block * sizeof(float));
    ok = input && output && filter(fir, input, output, block, taps - 1);
    if (!ok)
        fprintf(stderr, "incomplete float sample, I/O error, or insufficient memory\n");
    free(output);
    free(input);
    kiss_partfir_free(fir);
    return !ok;
}
