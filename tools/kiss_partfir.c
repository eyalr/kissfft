/*
 * This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 * SPDX-License-Identifier: BSD-3-Clause
 * See COPYING file for more information.
 */

#include "kiss_partfir.h"
#include "kiss_fftr.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(FIXED_POINT) || defined(USE_SIMD)
#error The partitioned FIR sample requires a scalar float build
#endif
#ifdef _MSC_VER
#define PARTFIR_RESTRICT __restrict
#else
#define PARTFIR_RESTRICT restrict
#endif
typedef char partfir_requires_float[sizeof(kiss_fft_scalar) == sizeof(float) ? 1 : -1];

enum { TAIL_FACTOR = 8, UNIFORM_LIMIT = 64 };

struct tier {
    unsigned int block;
    size_t count, head;
    kiss_fftr_cfg forward, inverse;
    float *input, *output;
    kiss_fft_cpx *filter, *history, *sum;
};

struct kiss_partfir {
    struct tier early, late;
    size_t late_offset;
};

static void tier_free(struct tier *tier)
{
    kiss_fftr_free(tier->forward);
    kiss_fftr_free(tier->inverse);
    free(tier->input);
    free(tier->output);
    free(tier->filter);
    free(tier->history);
    free(tier->sum);
}

static int tier_init(struct tier *tier, const float *impulse, size_t taps,
                     size_t block)
{
    const size_t bins = block + 1;
    const int fft_size = (int)(2 * block);
    const float scale = 1.0f / (float)fft_size;
    size_t partition;

    tier->block = (unsigned int)block;
    tier->count = 1 + (taps - 1) / block;
    if (tier->count > SIZE_MAX / sizeof(kiss_fft_cpx) / bins)
        return 0;

    tier->forward = kiss_fftr_alloc(fft_size, 0, NULL, NULL);
    tier->inverse = kiss_fftr_alloc(fft_size, 1, NULL, NULL);
    tier->input = calloc((size_t)fft_size, sizeof(*tier->input));
    tier->output = calloc((size_t)fft_size, sizeof(*tier->output));
    tier->filter = malloc(tier->count * bins * sizeof(*tier->filter));
    tier->history = calloc(tier->count * bins, sizeof(*tier->history));
    tier->sum = malloc(bins * sizeof(*tier->sum));
    if (!tier->forward || !tier->inverse || !tier->input || !tier->output ||
        !tier->filter || !tier->history || !tier->sum)
        return 0;

    for (partition = 0; partition < tier->count; ++partition) {
        kiss_fft_cpx *filter = tier->filter + partition * bins;
        size_t available = taps - partition * block;
        size_t count = available < block ? available : block;
        size_t i;

        memcpy(tier->input, impulse + partition * block, count * sizeof(float));
        memset(tier->input + count, 0, (block - count) * sizeof(float));
        kiss_fftr(tier->forward, tier->input, filter);
        for (i = 0; i < bins; ++i) {
            filter[i].r *= scale;
            filter[i].i *= scale;
        }
    }
    memset(tier->input, 0, block * sizeof(float));
    return 1;
}

kiss_partfir *kiss_partfir_alloc(const float *impulse, size_t taps, size_t block,
                               int uniform)
{
    kiss_partfir *fir;
    size_t early_taps = taps;

    /* Leave room for the real FFT state and its complex working arrays. */
    const size_t max_block = SIZE_MAX / (8 * sizeof(kiss_fft_cpx));
    if (!impulse || !taps || taps > SIZE_MAX / sizeof(float) ||
        block < 2 || (block & (block - 1)) || block > INT_MAX / 2 ||
        block > max_block)
        return NULL;

    if (!uniform && (taps - 1) / block >= UNIFORM_LIMIT &&
        block <= INT_MAX / (2 * TAIL_FACTOR) && block <= max_block / TAIL_FACTOR)
        early_taps = TAIL_FACTOR * block;

    fir = calloc(1, sizeof(*fir));
    if (!fir)
        return NULL;
    if (!tier_init(&fir->early, impulse, early_taps, block) ||
        (early_taps < taps && !tier_init(&fir->late, impulse + early_taps,
                                       taps - early_taps, early_taps))) {
        kiss_partfir_free(fir);
        return NULL;
    }
    return fir;
}

void kiss_partfir_free(kiss_partfir *fir)
{
    if (fir) {
        tier_free(&fir->late);
        tier_free(&fir->early);
        free(fir);
    }
}

static void tier_reset(struct tier *tier)
{
    size_t block = tier->block;

    if (!block)
        return;
    memset(tier->input, 0, 2 * block * sizeof(float));
    memset(tier->output, 0, 2 * block * sizeof(float));
    memset(tier->history, 0, tier->count * (block + 1) * sizeof(kiss_fft_cpx));
    tier->head = 0;
}

void kiss_partfir_reset(kiss_partfir *fir)
{
    tier_reset(&fir->early);
    tier_reset(&fir->late);
    fir->late_offset = 0;
}

static void tier_block(struct tier *tier)
{
    const size_t block = tier->block;
    const size_t bins = block + 1;
    kiss_fft_cpx *PARTFIR_RESTRICT sum = tier->sum;
    size_t slot = tier->head;
    size_t partition, i;

    /* The second half of input is permanently zero. */
    kiss_fftr(tier->forward, tier->input, tier->history + slot * bins);
    memset(sum, 0, bins * sizeof(*sum));

    for (partition = 0; partition < tier->count; ++partition) {
        const kiss_fft_cpx *x = tier->history + slot * bins;
        const kiss_fft_cpx *h = tier->filter + partition * bins;
        for (i = 0; i < bins; ++i) {
            sum[i].r += x[i].r * h[i].r - x[i].i * h[i].i;
            sum[i].i += x[i].r * h[i].i + x[i].i * h[i].r;
        }
        slot = slot ? slot - 1 : tier->count - 1;
    }

    /* Reuse the consumed input half to save the previous overlap. */
    memcpy(tier->input, tier->output + block, block * sizeof(float));
    kiss_fftri(tier->inverse, sum, tier->output);
    for (i = 0; i < block; ++i)
        tier->output[i] += tier->input[i];

    if (++tier->head == tier->count)
        tier->head = 0;
}

void kiss_partfir_block(kiss_partfir *fir, const float *input, float *output)
{
    const size_t block = fir->early.block;
    size_t i;

    memcpy(fir->early.input, input, block * sizeof(float));
    tier_block(&fir->early);

    if (!fir->late.block) {
        memcpy(output, fir->early.output, block * sizeof(float));
        return;
    }

    memcpy(fir->late.input + fir->late_offset, input, block * sizeof(float));
    /* The tail starts one large block late, so use the previous result
     * before replacing it with the transform of this group. */
    for (i = 0; i < block; ++i)
        output[i] = fir->early.output[i] + fir->late.output[fir->late_offset + i];

    fir->late_offset += block;
    if (fir->late_offset == fir->late.block) {
        tier_block(&fir->late);
        fir->late_offset = 0;
    }
}
