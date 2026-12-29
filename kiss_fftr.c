/*
 *  Copyright (c) 2003-2004, Mark Borgerding. All rights reserved.
 *  This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 *
 *  SPDX-License-Identifier: BSD-3-Clause
 *  See COPYING file for more information.
 */

#include "kiss_fftr.h"
#include "_kiss_fft_guts.h"

struct kiss_fftr_state{
    kiss_fft_cfg substate;
    kiss_fft_cpx * tmpbuf;
    kiss_fft_cpx * super_twiddles;
#ifdef USE_SIMD
    void * pad;
#endif
};

/* Pack ordinary float bin pairs with the target's 128-bit vector unit. */
#if defined(KISS_FFT_FAST_RADICES) && defined(__OPTIMIZE__) && !defined(__OPTIMIZE_SIZE__) && \
        ((defined(__SSE2__) && defined(__SSE_MATH__)) || \
         (defined(__aarch64__) && defined(__ARM_NEON))) && \
        !defined(__cplusplus) && \
        (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12))
#define KF_REAL_SIMD
#include <stdint.h>

typedef float kf_real_vec __attribute__((vector_size(16)));
typedef uint32_t kf_real_bits __attribute__((vector_size(16)));

static inline kf_real_vec kf_real_load(const kiss_fft_cpx *src)
{
    kf_real_vec v;
    memcpy(&v, src, sizeof(v));
    return v;
}

static inline kf_real_vec kf_real_load_bin(const kiss_fft_cpx *src, int separate)
{
    if (separate)
        return (kf_real_vec){src->r, src->i};

    /* Copy exactly one complex float into the low lanes. A final twiddle
     * may end at the allocation boundary. */
    typedef uint64_t kf_real_words __attribute__((vector_size(16)));
    uint64_t word;
    memcpy(&word, src, sizeof(word));
    return (kf_real_vec)(kf_real_words){word, 0};
}

static inline void kf_real_store_bin(kiss_fft_cpx *dst, kf_real_vec v)
{
    memcpy(dst, &v, sizeof(uint64_t));
}

static inline void kf_real_store(kiss_fft_cpx *dst, kf_real_vec v)
{
    memcpy(dst, &v, sizeof(v));
}

static inline kf_real_vec kf_real_conj(kf_real_vec v)
{
    const kf_real_bits sign = {0, 0x80000000u, 0, 0x80000000u};
    return (kf_real_vec)((kf_real_bits)v ^ sign);
}

static inline kf_real_vec kf_real_reverse(kf_real_vec v)
{
    return __builtin_shufflevector(v, v, 2, 3, 0, 1);
}

static inline void kf_real_bin_pairs(const kiss_fft_cpx *src, kiss_fft_cpx *dst,
                                    const kiss_fft_cpx *twiddles, int ncfft, int inverse)
{
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__)
    /* Match the separate float stores in the first column of the packed
     * radix-3 butterfly when reading the complex FFT's output. */
    const int separate = !inverse;
#else
    const int separate = 0;
#endif

    /* The low and mirrored bins run in opposite directions. For an odd
     * pair count, the last iteration has only one valid twiddle. */
    for (int k = 1; k <= ncfft / 2; k += 2) {
        const int single = k == ncfft / 2;
        const int mirror = ncfft - k;
        kf_real_vec low, high, tw;

        if (single) {
            low  = kf_real_load_bin(src + k, separate);
            high = kf_real_load_bin(src + mirror, separate);
            tw   = kf_real_load_bin(twiddles + k - 1, 0);
        } else {
            low  = kf_real_load(src + k);
            high = kf_real_reverse(kf_real_load(src + mirror - 1));
            tw   = kf_real_load(twiddles + k - 1);
        }

        high = kf_real_conj(high);
        kf_real_vec sum = low + high;
        kf_real_vec diff = low - high;
        kf_real_vec real = __builtin_shufflevector(diff, diff, 0, 0, 2, 2);
        kf_real_vec imag = __builtin_shufflevector(diff, diff, 1, 1, 3, 3);
        kf_real_vec swapped = __builtin_shufflevector(tw, tw, 1, 0, 3, 2);
        /* Subtract in the real lanes and add in the imaginary lanes. */
        kf_real_vec product = real * tw - kf_real_conj(imag * swapped);

        low = sum + product;
        if (inverse) {
            high = kf_real_conj(sum - product);
        } else {
            /* Negate the operands before subtracting to preserve signed zero. */
            high = (kf_real_conj(sum) - kf_real_conj(product)) * 0.5f;
            low *= 0.5f;
        }

        if (single) {
            kf_real_store_bin(dst + k, low);
            kf_real_store_bin(dst + mirror, high);
        } else {
            kf_real_store(dst + k, low);
            kf_real_store(dst + mirror - 1, kf_real_reverse(high));
        }
    }
}
#endif

kiss_fftr_cfg kiss_fftr_alloc(int nfft,int inverse_fft,void * mem,size_t * lenmem)
{
	KISS_FFT_ALIGN_CHECK(mem)

    int i;
    kiss_fftr_cfg st = NULL;
    size_t subsize = 0, memneeded;

    if (nfft <= 0 || (nfft & 1)) {
        KISS_FFT_ERROR("Real FFT optimization must be even and positive.");
        return NULL;
    }
    nfft >>= 1;

    kiss_fft_alloc (nfft, inverse_fft, NULL, &subsize);
    memneeded = sizeof(struct kiss_fftr_state) + subsize + sizeof(kiss_fft_cpx) * ( (size_t)nfft * 3 / 2);

    if (lenmem == NULL) {
        st = (kiss_fftr_cfg) KISS_FFT_MALLOC (memneeded);
    } else {
        if (*lenmem >= memneeded)
            st = (kiss_fftr_cfg) mem;
        *lenmem = memneeded;
    }
    if (!st)
        return NULL;

    st->substate = (kiss_fft_cfg) (st + 1); /*just beyond kiss_fftr_state struct */
    st->tmpbuf = (kiss_fft_cpx *) (((char *) st->substate) + subsize);
    st->super_twiddles = st->tmpbuf + nfft;
    kiss_fft_alloc(nfft, inverse_fft, st->substate, &subsize);

    for (i = 0; i < nfft/2; ++i) {
        double phase =
            -3.14159265358979323846264338327 * ((double) (i+1) / nfft + .5);
        if (inverse_fft)
            phase *= -1;
        kf_cexp (st->super_twiddles+i,phase);
    }
    return st;
}

void kiss_fftr(kiss_fftr_cfg st,const kiss_fft_scalar *timedata,kiss_fft_cpx *freqdata)
{
    /* input buffer timedata is stored row-wise */
    int k,ncfft;
    kiss_fft_cpx fpnk,fpk,f1k,f2k,tw,tdc;

    if ( st->substate->inverse) {
        KISS_FFT_ERROR("kiss fft usage error: improper alloc");
        return;/* The caller did not call the correct function */
    }

    ncfft = st->substate->nfft;

#ifdef KF_REAL_SIMD
    /* For two samples the complex FFT is the identity. Read both inputs
     * before writing the bins, since the buffers may coincide. */
    if (__builtin_types_compatible_p(kiss_fft_scalar, float) &&
            __builtin_expect(ncfft == 1, 0)) {
        const kiss_fft_scalar even = timedata[0], odd = timedata[1];
        kf_real_store(freqdata, (kf_real_vec){even + odd, 0, even - odd, 0});
        return;
    }
#endif

    /*perform the parallel fft of two real signals packed in real,imag*/
    kiss_fft( st->substate , (const kiss_fft_cpx*)timedata, st->tmpbuf );
    /* The real part of the DC element of the frequency spectrum in st->tmpbuf
     * contains the sum of the even-numbered elements of the input time sequence
     * The imag part is the sum of the odd-numbered elements
     *
     * The sum of tdc.r and tdc.i is the sum of the input time sequence.
     *      yielding DC of input time sequence
     * The difference of tdc.r - tdc.i is the sum of the input (dot product) [1,-1,1,-1...
     *      yielding Nyquist bin of input time sequence
     */

    tdc.r = st->tmpbuf[0].r;
    tdc.i = st->tmpbuf[0].i;
    C_FIXDIV(tdc,2);
    CHECK_OVERFLOW_OP(tdc.r ,+, tdc.i);
    CHECK_OVERFLOW_OP(tdc.r ,-, tdc.i);
    freqdata[0].r = tdc.r + tdc.i;
    freqdata[ncfft].r = tdc.r - tdc.i;
#ifdef USE_SIMD
#ifdef HAVE_LASX
    freqdata[0].i = (__m256)(__lasx_xvreplgr2vr_w(0));
    freqdata[ncfft].i = freqdata[0].i;
#elif defined(HAVE_LSX)
    freqdata[0].i = (__m128)(__lsx_vreplgr2vr_w(0));
    freqdata[ncfft].i = freqdata[0].i;
#else
    freqdata[ncfft].i = freqdata[0].i = _mm_set1_ps(0);
#endif
#else
    freqdata[ncfft].i = freqdata[0].i = 0;
#endif

#ifdef KF_REAL_SIMD
    if (__builtin_types_compatible_p(kiss_fft_scalar, float)) {
        kf_real_bin_pairs(st->tmpbuf, freqdata, st->super_twiddles, ncfft, 0);
        return;
    }
#endif
    for ( k=1;k <= ncfft/2 ; ++k ) {
        fpk    = st->tmpbuf[k];
        fpnk.r =   st->tmpbuf[ncfft-k].r;
        fpnk.i = - st->tmpbuf[ncfft-k].i;
        C_FIXDIV(fpk,2);
        C_FIXDIV(fpnk,2);

        C_ADD( f1k, fpk , fpnk );
        C_SUB( f2k, fpk , fpnk );
        C_MUL( tw , f2k , st->super_twiddles[k-1]);

        freqdata[k].r = HALF_OF(f1k.r + tw.r);
        freqdata[k].i = HALF_OF(f1k.i + tw.i);
        freqdata[ncfft-k].r = HALF_OF(f1k.r - tw.r);
        freqdata[ncfft-k].i = HALF_OF(tw.i - f1k.i);
    }
}

void kiss_fftri(kiss_fftr_cfg st,const kiss_fft_cpx *freqdata,kiss_fft_scalar *timedata)
{
    /* input buffer timedata is stored row-wise */
    int k, ncfft;

    if (st->substate->inverse == 0) {
        KISS_FFT_ERROR("kiss fft usage error: improper alloc");
        return;/* The caller did not call the correct function */
    }

    ncfft = st->substate->nfft;

    st->tmpbuf[0].r = freqdata[0].r + freqdata[ncfft].r;
    st->tmpbuf[0].i = freqdata[0].r - freqdata[ncfft].r;
    C_FIXDIV(st->tmpbuf[0],2);

#ifdef KF_REAL_SIMD
    if (__builtin_types_compatible_p(kiss_fft_scalar, float)) {
        const kiss_fft_cfg substate = st->substate;
        kiss_fft_cpx *tmpbuf = st->tmpbuf;
        /* DC and Nyquist already give both samples in this case. */
        if (ncfft == 1) {
            memcpy(timedata, tmpbuf, sizeof(*tmpbuf));
            return;
        }
        kf_real_bin_pairs(freqdata, tmpbuf, st->super_twiddles, ncfft, 1);
        kiss_fft(substate, tmpbuf, (kiss_fft_cpx *)timedata);
        return;
    }
#endif
    for (k = 1; k <= ncfft / 2; ++k) {
        kiss_fft_cpx fk, fnkc, fek, fok, tmp;
        fk = freqdata[k];
        fnkc.r = freqdata[ncfft - k].r;
        fnkc.i = -freqdata[ncfft - k].i;
        C_FIXDIV( fk , 2 );
        C_FIXDIV( fnkc , 2 );

        C_ADD (fek, fk, fnkc);
        C_SUB (tmp, fk, fnkc);
        C_MUL (fok, tmp, st->super_twiddles[k-1]);
        C_ADD (st->tmpbuf[k],     fek, fok);
        C_SUB (st->tmpbuf[ncfft - k], fek, fok);
#ifdef USE_SIMD
#ifdef HAVE_LASX
        __m256 neg_one = (__m256)__lasx_xvreplgr2vr_w(0xBF800000); // -1.0f
        st->tmpbuf[ncfft - k].i = __lasx_xvfmul_s(st->tmpbuf[ncfft - k].i, neg_one);
#elif defined(HAVE_LSX)
        __m128 neg_one = (__m128)__lsx_vreplgr2vr_w(0xBF800000); // -1.0f
        st->tmpbuf[ncfft - k].i = __lsx_vfmul_s(st->tmpbuf[ncfft - k].i, neg_one);
#else
        st->tmpbuf[ncfft - k].i *= _mm_set1_ps(-1.0);
#endif
#else
        st->tmpbuf[ncfft - k].i *= -1;
#endif
    }
    kiss_fft (st->substate, st->tmpbuf, (kiss_fft_cpx *) timedata);
}
