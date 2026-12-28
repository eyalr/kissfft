/*
 * This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 * SPDX-License-Identifier: BSD-3-Clause
 * See COPYING file for more information.
 */

#ifndef KISS_PARTFIR_H
#define KISS_PARTFIR_H

#include <stddef.h>

/* Private to the float-only sample. This header is not installed. */
typedef struct kiss_partfir kiss_partfir;

/* Copies the impulse into FFT partitions. block must be a power of two >= 2.
 * Set uniform to use only block-sized partitions. Returns NULL on failure. */
kiss_partfir *kiss_partfir_alloc(const float *impulse, size_t taps, size_t block,
                               int uniform);
void kiss_partfir_free(kiss_partfir *fir);

/* Clears sample history, retaining the impulse and all allocated storage. */
void kiss_partfir_reset(kiss_partfir *fir);

/* Consumes and produces exactly block samples, with no allocations.
 * Exact in-place processing is supported. Use zero blocks to drain the tail. */
void kiss_partfir_block(kiss_partfir *fir, const float *input, float *output);

#endif
