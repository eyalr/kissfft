/*
 * This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 * SPDX-License-Identifier: BSD-3-Clause
 * See COPYING file for more information.
 */

#include "../tools/kiss_partfir.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

static void check(size_t block, size_t taps, int uniform, int in_place)
{
    const size_t samples = 9 * block + 3;
    const size_t length = samples + taps - 1;
    float *raw = malloc(samples * sizeof(*raw));
    float *impulse = malloc(taps * sizeof(*impulse));
    float *input = malloc(block * sizeof(*input));
    float *output = malloc(block * sizeof(*output));
    kiss_partfir *fir;
    size_t i, offset;
    unsigned pass;
    require(raw && impulse && input && output, "test allocation failed");

    for (i = 0; i < samples; ++i)
        raw[i] = ((int)(i * 139 % 43) - 21) / 32.0f;
    for (i = 0; i < taps; ++i)
        impulse[i] = ((int)(i * 113 % 59) - 29) / 1024.0f;
    fir = kiss_partfir_alloc(impulse, taps, block, uniform);
    require(fir != NULL, "FIR plan allocation failed");

    /* Reset with a partially filled tail group and outstanding output. */
    for (i = 0; i < 9; ++i)
        kiss_partfir_block(fir, raw + i * block, output);
    kiss_partfir_reset(fir);

    for (pass = 0; pass < 2; ++pass) {
        float *result = in_place ? input : output;
        for (offset = 0; offset < length; offset += block) {
            for (i = 0; i < block; ++i)
                input[i] = offset + i < samples ? raw[offset + i] : 0.f;
            kiss_partfir_block(fir, input, result);
            for (i = 0; i < block && offset + i < length; ++i) {
                const size_t time = offset + i;
                const size_t first = time >= samples ? time - samples + 1 : 0;
                const size_t last = time < taps - 1 ? time : taps - 1;
                double expected = 0;
                size_t j;
                for (j = first; j <= last; ++j)
                    expected += (double)impulse[j] * raw[time - j];
                if (!(fabs(result[i] - expected) < 2e-5)) {
                    fprintf(stderr, "block=%zu taps=%zu sample=%zu: %.9g != %.9g\n",
                            block, taps, time, (double)result[i], expected);
                    exit(1);
                }
            }
        }
        kiss_partfir_reset(fir);
    }
    kiss_partfir_free(fir);
    free(output);
    free(input);
    free(impulse);
    free(raw);
}

int main(void)
{
    float impulse = 1.0f;
    require(!kiss_partfir_alloc(NULL, 1, 128, 0), "accepted null impulse");
    require(!kiss_partfir_alloc(&impulse, 0, 128, 0), "accepted empty impulse");
    require(!kiss_partfir_alloc(&impulse, 1, 0, 0), "accepted empty block");
    require(!kiss_partfir_alloc(&impulse, 1, 1, 0), "accepted block of one sample");
    require(!kiss_partfir_alloc(&impulse, 1, 3, 0), "accepted non-power-of-two block");
    require(!kiss_partfir_alloc(&impulse, SIZE_MAX, 128, 0), "accepted overflowing impulse");
    require(!kiss_partfir_alloc(&impulse, 1, SIZE_MAX / 2 + 1, 0), "accepted oversized block");

    check(2, 1, 0, 0);
    check(8, 8, 0, 0);
    check(8, 9, 0, 1);
    check(16, 64 * 16, 0, 1);
    check(16, 64 * 16 + 1, 0, 0);
    check(32, 11101, 0, 1);
    check(32, 11101, 1, 0);
    puts("kiss_partfir: bounds, uniform and two-tier convolution, reset and tail passed");
    return 0;
}
