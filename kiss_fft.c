/*
 *  Copyright (c) 2003-2010, Mark Borgerding. All rights reserved.
 *  This file is part of KISS FFT - https://github.com/mborgerding/kissfft
 *
 *  SPDX-License-Identifier: BSD-3-Clause
 *  See COPYING file for more information.
 */

#include <stdint.h>
#include "_kiss_fft_guts.h"
/* The guts header contains all the multiplication and addition macros that are defined for
 fixed or floating point complex numbers.  It also delares the kf_ internal functions.
 */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#define KF_RESTRICT restrict
#else
#define KF_RESTRICT
#endif

static void kf_bfly2(
        kiss_fft_cpx * Fout,
        const size_t fstride,
        const kiss_fft_cfg st,
        int m
        )
{
    const kiss_fft_cpx *tw1 = st->twiddles + (m - 1)*fstride;
    kiss_fft_cpx *Fout2;
    kiss_fft_cpx t;

    /* The columns are independent, so walk backwards to avoid duplicate
     * loops for unit and non-unit twiddle strides. */
    Fout += m - 1;
    Fout2 = Fout + m;
    for (;;) {
        C_FIXDIV(*Fout,2); C_FIXDIV(*Fout2,2);

        C_MUL (t,  *Fout2 , *tw1);
        C_SUB( *Fout2 ,  *Fout , t );
        C_ADDTO( *Fout ,  t );
        if (--m == 0)
            break;
        --Fout2;
        --Fout;
        tw1 -= fstride;
    }
}

#ifdef KISS_FFT_FAST_RADICES
/* At zero phase the real part is one. Keep the imaginary signed zero. */
static inline kiss_fft_cpx kf_mul_zero_phase(kiss_fft_cpx value, kiss_fft_scalar imag)
{
    const kiss_fft_cpx result = {
        value.r - value.i*imag,
        value.r*imag + value.i
    };
    return result;
}
#endif

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
/* Keep the real and imaginary parts of a column in one vector. */
typedef kiss_fft_scalar kf_radix_pair
    __attribute__((vector_size(2*sizeof(kiss_fft_scalar))));

static inline kf_radix_pair kf_radix_load(const kiss_fft_cpx *src)
{
    kf_radix_pair x;
    memcpy(&x, src, sizeof(x));
    return x;
}

static inline kf_radix_pair kf_radix_swap(kf_radix_pair x)
{
    return __builtin_shufflevector(x, x, 1, 0);
}

static inline kf_radix_pair kf_radix_mul(kf_radix_pair x, const kiss_fft_cpx *tw)
{
    const kf_radix_pair real = {tw->r, tw->r};
    const kf_radix_pair imag = {-tw->i, tw->i};
    return x*real + kf_radix_swap(x)*imag;
}

static inline kf_radix_pair kf_radix_mul_zero(kf_radix_pair x, kf_radix_pair imag)
{
    return x + kf_radix_swap(x)*imag;
}

static inline void kf_radix_store(kiss_fft_cpx *dst, kf_radix_pair x)
{
    memcpy(dst, &x, sizeof(x));
}



static inline void kf_bfly4_packed(kiss_fft_cpx *out, size_t step, kiss_fft_cfg st, size_t m)
{
    const kiss_fft_cpx *tw1 = st->twiddles;
    const kiss_fft_cpx *tw2 = tw1, *tw3 = tw1;
    const kiss_fft_scalar sign = st->inverse ? -1 : 1;
    const kf_radix_pair signs = {sign, -sign};
    const kf_radix_pair imag = {-tw1->i, tw1->i};
    const size_t m2 = 2*m, m3 = 3*m;
    size_t k = m;
    do {
        kf_radix_pair a = kf_radix_load(out + m);
        kf_radix_pair b = kf_radix_load(out + m2);
        kf_radix_pair c = kf_radix_load(out + m3);
        if (k == m) {
            a = kf_radix_mul_zero(a, imag);
            b = kf_radix_mul_zero(b, imag);
            c = kf_radix_mul_zero(c, imag);
        } else {
            a = kf_radix_mul(a, tw1);
            b = kf_radix_mul(b, tw2);
            c = kf_radix_mul(c, tw3);
        }
        const kf_radix_pair x = kf_radix_load(out);
        const kf_radix_pair outer = x + b, inner = a + c;
        const kf_radix_pair mid = x - b, odd = kf_radix_swap(a - c)*signs;
        kf_radix_store(out, outer + inner);
        kf_radix_store(out + m, mid + odd);
        kf_radix_store(out + m2, outer - inner);
        kf_radix_store(out + m3, mid - odd);
        ++out;
        tw1 += step;
        tw2 += 2*step;
        tw3 += 3*step;
    } while (--k);
}
#endif

static void kf_bfly4(
        kiss_fft_cpx * Fout,
        const size_t fstride,
        const kiss_fft_cfg st,
        const size_t m
        )
{
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
    if (sizeof(kiss_fft_scalar) == sizeof(double) &&
            sizeof(kiss_fft_cpx) == 2*sizeof(double)) {
        kf_bfly4_packed(Fout, fstride, st, m);
        return;
    }
#endif

    kiss_fft_cpx *tw1,*tw2,*tw3;
    kiss_fft_cpx scratch[6];
    size_t k=m;
    const size_t m2=2*m;
    const size_t m3=3*m;
    kiss_fft_cpx *plus = Fout + (st->inverse ? m3 : m);
    kiss_fft_cpx *minus = Fout + (st->inverse ? m : m3);

    tw3 = tw2 = tw1 = st->twiddles;

    do {
        C_FIXDIV(*Fout,4); C_FIXDIV(Fout[m],4); C_FIXDIV(Fout[m2],4); C_FIXDIV(Fout[m3],4);

#ifdef KF_GCC_SPEED_PATHS
        if (k == m) {
            const kiss_fft_scalar imag = tw1->i;
            scratch[0] = kf_mul_zero_phase(Fout[m], imag);
            scratch[1] = kf_mul_zero_phase(Fout[m2], imag);
            scratch[2] = kf_mul_zero_phase(Fout[m3], imag);
        } else
#endif
        {
            C_MUL(scratch[0],Fout[m] , *tw1 );
            C_MUL(scratch[1],Fout[m2] , *tw2 );
            C_MUL(scratch[2],Fout[m3] , *tw3 );
        }

        C_SUB( scratch[5] , *Fout, scratch[1] );
        C_ADDTO(*Fout, scratch[1]);
        C_ADD( scratch[3] , scratch[0] , scratch[2] );
        C_SUB( scratch[4] , scratch[0] , scratch[2] );
        C_SUB( Fout[m2], *Fout, scratch[3] );
        tw1 += fstride;
        tw2 += fstride*2;
        tw3 += fstride*3;
        C_ADDTO( *Fout , scratch[3] );

        plus->r = scratch[5].r + scratch[4].i;
        plus->i = scratch[5].i - scratch[4].r;
        minus->r = scratch[5].r - scratch[4].i;
        minus->i = scratch[5].i + scratch[4].r;
        ++plus;
        ++minus;
        ++Fout;
    }while(--k);
}

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
static inline void kf_bfly3_packed(kiss_fft_cpx *out, size_t step, kiss_fft_cfg st, size_t m)
{
    const kiss_fft_cpx *tw1 = st->twiddles;
    const kiss_fft_cpx *tw2 = tw1;
    const kiss_fft_scalar sine = tw1[step*m].i;
    const kf_radix_pair signs = {-sine, sine};
    const size_t m2 = 2*m;
    size_t k = m;

    do {
        const kf_radix_pair a = kf_radix_mul(kf_radix_load(out + m), tw1);
        const kf_radix_pair b = kf_radix_mul(kf_radix_load(out + m2), tw2);
        const kf_radix_pair x = kf_radix_load(out);
        const kf_radix_pair sum = a + b;
        const kf_radix_pair odd = kf_radix_swap(a - b)*signs;
        const kf_radix_pair mid = x - (kiss_fft_scalar)0.5*sum;
        kf_radix_store(out, x + sum);
        kf_radix_store(out + m, mid + odd);
        kf_radix_store(out + m2, mid - odd);
        ++out;
        tw1 += step;
        tw2 += 2*step;
    } while (--k);
}
#endif

/* The output columns and the plan twiddles occupy disjoint ranges. */
static void kf_bfly3(
         kiss_fft_cpx *KF_RESTRICT Fout,
         const size_t fstride,
         const kiss_fft_cfg st,
         size_t m
         )
{
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
    if (sizeof(kiss_fft_scalar) == sizeof(double) &&
            sizeof(kiss_fft_cpx) == 2*sizeof(double)) {
        kf_bfly3_packed(Fout, fstride, st, m);
        return;
    }
#endif

     size_t k=m;
     const size_t m2 = 2*m;
     kiss_fft_cpx *tw1,*tw2;
     kiss_fft_cpx scratch[5];
     kiss_fft_cpx epi3;
     epi3 = st->twiddles[fstride*m];

     tw1=tw2=st->twiddles;

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
    if (sizeof(kiss_fft_scalar) == sizeof(float) &&
            sizeof(kiss_fft_cpx) == 2*sizeof(float)) {
        typedef kiss_fft_scalar kf_radix3_vector
            __attribute__((vector_size(4*sizeof(kiss_fft_scalar))));
        const kf_radix3_vector sine = {-epi3.i, epi3.i, -epi3.i, epi3.i};
        const kf_radix3_vector half = {0.5f, 0.5f, 0.5f, 0.5f};
        const kiss_fft_cpx t1 = kf_mul_zero_phase(Fout[m], tw1->i);
        const kiss_fft_cpx t2 = kf_mul_zero_phase(Fout[m2], tw2->i);
        const kiss_fft_cpx sum = {t1.r + t2.r, t1.i + t2.i};
        const kiss_fft_cpx diff = {(t1.r - t2.r)*epi3.i, (t1.i - t2.i)*epi3.i};
        const kiss_fft_cpx center = {Fout->r - HALF_OF(sum.r), Fout->i - HALF_OF(sum.i)};
        Fout->r += sum.r;
        Fout->i += sum.i;
        Fout[m].r = center.r - diff.i;
        Fout[m].i = center.i + diff.r;
        Fout[m2].r = center.r + diff.i;
        Fout[m2].i = center.i - diff.r;

        ++Fout;
        tw1 += fstride;
        tw2 += fstride*2;
        /* Factorization removes all factors of two before radix three.
         * The unity column leaves an even number of columns. */
        for (k = 1; k < m; k += 2) {
            kf_radix3_vector x, y, dc;
            const kiss_fft_cpx w1a = tw1[0], w1b = tw1[fstride];
            const kiss_fft_cpx w2a = tw2[0], w2b = tw2[2*fstride];
            const kf_radix3_vector wr1 = {w1a.r, w1a.r, w1b.r, w1b.r};
            const kf_radix3_vector wr2 = {w2a.r, w2a.r, w2b.r, w2b.r};
            const kf_radix3_vector wi1 = {-w1a.i, w1a.i, -w1b.i, w1b.i};
            const kf_radix3_vector wi2 = {-w2a.i, w2a.i, -w2b.i, w2b.i};
            memcpy(&x, Fout + m, sizeof(x));
            memcpy(&y, Fout + m2, sizeof(y));
            memcpy(&dc, Fout, sizeof(dc));
            const kf_radix3_vector a = x*wr1 + __builtin_shufflevector(x, x, 1, 0, 3, 2)*wi1;
            const kf_radix3_vector b = y*wr2 + __builtin_shufflevector(y, y, 1, 0, 3, 2)*wi2;
            const kf_radix3_vector both = a + b;
            const kf_radix3_vector odd = sine*__builtin_shufflevector(a - b, a - b, 1, 0, 3, 2);
            const kf_radix3_vector middle = dc - half*both;
            const kf_radix3_vector out0 = dc + both;
            const kf_radix3_vector out1 = middle + odd;
            const kf_radix3_vector out2 = middle - odd;
            memcpy(Fout, &out0, sizeof(out0));
            memcpy(Fout + m, &out1, sizeof(out1));
            memcpy(Fout + m2, &out2, sizeof(out2));
            Fout += 2;
            tw1 += 2*fstride;
            tw2 += 4*fstride;
        }
        return;
    }
#endif

     do{
         kiss_fft_cpx center;
         C_FIXDIV(*Fout,3); C_FIXDIV(Fout[m],3); C_FIXDIV(Fout[m2],3);

         C_MUL(scratch[1],Fout[m] , *tw1);
         C_MUL(scratch[2],Fout[m2] , *tw2);

         C_ADD(scratch[3],scratch[1],scratch[2]);
         C_SUB(scratch[0],scratch[1],scratch[2]);
         tw1 += fstride;
         tw2 += fstride*2;

         center.r = Fout->r - HALF_OF(scratch[3].r);
         center.i = Fout->i - HALF_OF(scratch[3].i);

         C_MULBYSCALAR( scratch[0] , epi3.i );

         C_ADDTO(*Fout,scratch[3]);

         Fout[m2].r = center.r + scratch[0].i;
         Fout[m2].i = center.i - scratch[0].r;

         Fout[m].r = center.r - scratch[0].i;
         Fout[m].i = center.i + scratch[0].r;

         ++Fout;
     }while(--k);
}

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
static inline void kf_bfly5_packed(kiss_fft_cpx *Fout, unsigned step,
        kiss_fft_cfg st, int m)
{
    const kiss_fft_cpx *tw = st->twiddles;
    const kiss_fft_cpx a = tw[m*step], b = tw[2*m*step];
    const kf_radix_pair ai = {a.i, -a.i}, bi = {b.i, -b.i};
    unsigned phase = 0;
    int u;

    for (u = 0; u < m; ++u, phase += step, ++Fout) {
        const kf_radix_pair dc = kf_radix_load(Fout);
        kf_radix_pair b1, b2, b3, b4;
        if (!phase) {
            const kf_radix_pair imag = {-tw->i, tw->i};
            b1 = kf_radix_mul_zero(kf_radix_load(Fout + m), imag);
            b2 = kf_radix_mul_zero(kf_radix_load(Fout + 2*m), imag);
            b3 = kf_radix_mul_zero(kf_radix_load(Fout + 3*m), imag);
            b4 = kf_radix_mul_zero(kf_radix_load(Fout + 4*m), imag);
        } else {
            b1 = kf_radix_mul(kf_radix_load(Fout + m), tw + phase);
            b2 = kf_radix_mul(kf_radix_load(Fout + 2*m), tw + 2*phase);
            b3 = kf_radix_mul(kf_radix_load(Fout + 3*m), tw + 3*phase);
            b4 = kf_radix_mul(kf_radix_load(Fout + 4*m), tw + 4*phase);
        }
        const kf_radix_pair outer = b1 + b4, inner = b2 + b3;
        const kf_radix_pair outer_diff = kf_radix_swap(b1 - b4);
        const kf_radix_pair inner_diff = kf_radix_swap(b2 - b3);
        const kf_radix_pair center1 = dc + a.r*outer + b.r*inner;
        const kf_radix_pair center2 = dc + b.r*outer + a.r*inner;
        const kf_radix_pair odd1 = ai*outer_diff + bi*inner_diff;
        const kf_radix_pair odd2 = ai*inner_diff - bi*outer_diff;

        kf_radix_store(Fout, dc + outer + inner);
        kf_radix_store(Fout + m, center1 - odd1);
        kf_radix_store(Fout + 2*m, center2 + odd2);
        kf_radix_store(Fout + 3*m, center2 - odd2);
        kf_radix_store(Fout + 4*m, center1 + odd1);
    }
}
#endif

static void kf_bfly5(
        kiss_fft_cpx * Fout,
        const size_t fstride,
        const kiss_fft_cfg st,
        int m
        )
{
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__) && __GNUC__ >= 12
    if ((sizeof(kiss_fft_scalar) == sizeof(float) ||
            sizeof(kiss_fft_scalar) == sizeof(double)) &&
            sizeof(kiss_fft_cpx) == 2*sizeof(kiss_fft_scalar)) {
        kf_bfly5_packed(Fout, (unsigned)fstride, st, m);
        return;
    }
#endif

    kiss_fft_cpx *Fout0,*Fout1,*Fout2,*Fout3,*Fout4;
    int u;
    /* A radix-5 stage satisfies 5*m*fstride == st->nfft.
     * The narrower phase avoids expensive unused SIMD lanes in GCC builds. */
#ifdef KF_GCC_SPEED_PATHS
    const unsigned step = (unsigned)fstride;
    unsigned phase = 0;
#else
    const size_t step = fstride;
    size_t phase = 0;
#endif
    kiss_fft_cpx scratch[13];
    kiss_fft_cpx * twiddles = st->twiddles;
    kiss_fft_cpx *tw;
    kiss_fft_cpx ya,yb;
    ya = twiddles[fstride*m];
    yb = twiddles[fstride*2*m];

    Fout0=Fout;
    Fout1=Fout0+m;
    Fout2=Fout0+2*m;
    Fout3=Fout0+3*m;
    Fout4=Fout0+4*m;

    tw=st->twiddles;
    for (u = 0; u < m; ++u, phase += step) {
        C_FIXDIV( *Fout0,5); C_FIXDIV( *Fout1,5); C_FIXDIV( *Fout2,5); C_FIXDIV( *Fout3,5); C_FIXDIV( *Fout4,5);
        scratch[0] = *Fout0;

#ifdef KISS_FFT_FAST_RADICES
        if (!u) {
            const kiss_fft_scalar imag = tw[0].i;
            scratch[1] = kf_mul_zero_phase(*Fout1, imag);
            scratch[2] = kf_mul_zero_phase(*Fout2, imag);
            scratch[3] = kf_mul_zero_phase(*Fout3, imag);
            scratch[4] = kf_mul_zero_phase(*Fout4, imag);
        } else
#endif
        {
            C_MUL(scratch[1] ,*Fout1, tw[phase]);
            C_MUL(scratch[2] ,*Fout2, tw[2*phase]);
            C_MUL(scratch[3] ,*Fout3, tw[3*phase]);
            C_MUL(scratch[4] ,*Fout4, tw[4*phase]);
        }

        C_ADD( scratch[7],scratch[1],scratch[4]);
        C_SUB( scratch[10],scratch[1],scratch[4]);
        C_ADD( scratch[8],scratch[2],scratch[3]);
        C_SUB( scratch[9],scratch[2],scratch[3]);

        Fout0->r += scratch[7].r + scratch[8].r;
        Fout0->i += scratch[7].i + scratch[8].i;

        scratch[5].r = scratch[0].r + S_MUL(scratch[7].r,ya.r) + S_MUL(scratch[8].r,yb.r);
        scratch[5].i = scratch[0].i + S_MUL(scratch[7].i,ya.r) + S_MUL(scratch[8].i,yb.r);

        scratch[6].r =  S_MUL(scratch[10].i,ya.i) + S_MUL(scratch[9].i,yb.i);
        scratch[6].i = -S_MUL(scratch[10].r,ya.i) - S_MUL(scratch[9].r,yb.i);

        C_SUB(*Fout1,scratch[5],scratch[6]);
        C_ADD(*Fout4,scratch[5],scratch[6]);

        scratch[11].r = scratch[0].r + S_MUL(scratch[7].r,yb.r) + S_MUL(scratch[8].r,ya.r);
        scratch[11].i = scratch[0].i + S_MUL(scratch[7].i,yb.r) + S_MUL(scratch[8].i,ya.r);
        scratch[12].r = - S_MUL(scratch[10].i,yb.i) + S_MUL(scratch[9].i,ya.i);
        scratch[12].i = S_MUL(scratch[10].r,yb.i) - S_MUL(scratch[9].r,ya.i);

        C_ADD(*Fout2,scratch[11],scratch[12]);
        C_SUB(*Fout3,scratch[11],scratch[12]);

        ++Fout0;++Fout1;++Fout2;++Fout3;++Fout4;
    }
}

#ifdef KISS_FFT_FAST_RADICES
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__)
/* Row k-1 contains (k*j) % p for j=1 through p/2. The roots
 * themselves come from the plan, including exact conjugate pairs. */
static const unsigned char kf_odd_grids[3][6][6] = {
    {
        { 1, 2, 3 },
        { 2, 4, 6 },
        { 3, 6, 2 },
    },
    {
        { 1, 2, 3, 4, 5 },
        { 2, 4, 6, 8, 10 },
        { 3, 6, 9, 1, 4 },
        { 4, 8, 1, 5, 9 },
        { 5, 10, 4, 9, 3 },
    },
    {
        { 1, 2, 3, 4, 5, 6 },
        { 2, 4, 6, 8, 10, 12 },
        { 3, 6, 9, 12, 2, 5 },
        { 4, 8, 12, 3, 7, 11 },
        { 5, 10, 2, 7, 12, 4 },
        { 6, 12, 5, 11, 4, 10 },
    },
};

/* Accumulate the even real/imaginary and odd real/imaginary sums
 * together. Fast-math permits the shared dot product's reordered additions. */
typedef kiss_fft_scalar kf_odd_vector
    __attribute__((vector_size(4*sizeof(kiss_fft_scalar))));
typedef kiss_fft_scalar kf_odd_half_vector
    __attribute__((vector_size(2*sizeof(kiss_fft_scalar))));
#if __GNUC__ >= 12
/* Load adjacent real and imaginary lanes together without assuming alignment. */
__attribute__((always_inline))
static inline void kf_odd_pack(kf_odd_vector *packed,
        const kiss_fft_cpx *left, const kiss_fft_cpx *right)
{
    kf_odd_half_vector x, y;
    memcpy(&x, left, sizeof(x));
    memcpy(&y, right, sizeof(y));
    *packed = __builtin_shufflevector(x, y, 0, 1, 2, 3);
}
__attribute__((always_inline))
static inline void kf_odd_pair(kf_odd_vector *pair, const kf_odd_vector *packed)
{
    const kf_odd_vector both = *packed;
    const kf_odd_vector high = __builtin_shufflevector(both, both, 2, 3, 0, 1);
    const kf_odd_vector sum = both + high, diff = both - high;
    *pair = __builtin_shufflevector(sum, diff, 0, 1, 5, 4);
}
#endif

__attribute__((always_inline))
static inline void kf_odd_root(kf_odd_vector *roots, const kiss_fft_cpx *tw,
        size_t step, int p, int j)
{
#if __GNUC__ >= 12
    kf_odd_half_vector c;
    memcpy(&c, tw + j*step, sizeof(c));
    const kf_odd_vector root = __builtin_shufflevector(c, c, 0, 0, 1, 1);
    const kf_odd_vector sign = {1, 1, -1, -1};
    roots[j] = root;
    roots[p - j] = root*sign;
#else
    const kiss_fft_cpx c = tw[j*step];
    const kf_odd_vector root = {c.r, c.r, c.i, c.i};
    roots[j] = root;
    const kf_odd_vector conjugate = {c.r, c.r, -c.i, -c.i};
    roots[p - j] = conjugate;
#endif
}

__attribute__((always_inline))
static inline void kf_odd_emit(kiss_fft_cpx *out, const unsigned char *row,
        const kf_odd_vector *roots, const kf_odd_vector *pairs,
        kiss_fft_cpx dc, int m, int p, int half, int k)
{
    kf_odd_vector t = {dc.r, dc.i, 0, 0};
    switch (half) {
    case 6: t += roots[row[5]] * pairs[5]; /* fall through */
    case 5: t += roots[row[4]] * pairs[4];
            t += roots[row[3]] * pairs[3]; /* fall through */
    default: t += roots[row[2]] * pairs[2];
             t += roots[row[1]] * pairs[1];
             t += roots[row[0]] * pairs[0];
    }
    const kiss_fft_cpx positive = {t[0] - t[2], t[1] + t[3]};
    out[(k + 1)*m] = positive;
    const kiss_fft_cpx negative = {t[0] + t[2], t[1] - t[3]};
    out[(p - k - 1)*m] = negative;
}

__attribute__((always_inline))
static inline void kf_bfly_small_odd_body(kiss_fft_cpx *out, size_t fstride,
        const kiss_fft_cfg st, int m, int p, int leaf)
{
    const int half = p/2;
    const unsigned char (*grid)[6] = kf_odd_grids[p == 7 ? 0 : p == 11 ? 1 : 2];
    const kiss_fft_cpx *tw = st->twiddles;
    const size_t step = fstride*m;
    /* Active grid entries use roots 1 through p-1 and pairs 0 through half-1. */
    kf_odd_vector roots[13];
    /* Let GCC specialize the single radix-7 column fully. */
    if (leaf) {
        for (int j = 1; j <= half; ++j)
            kf_odd_root(roots, tw, step, p, j);
    } else {
#if __GNUC__ >= 8
#pragma GCC unroll 1
#endif
        for (int j = 1; j <= half; ++j)
            kf_odd_root(roots, tw, step, p, j);
    }

    unsigned phase = 0;
    for (int u = 0; u < m; ++u, ++out, phase += (unsigned)fstride) {
        const kiss_fft_cpx dc = *out;
        kiss_fft_cpx sum = dc;
        /* Each output row reads only the half pairs filled below. */
        kf_odd_vector pairs[6];
        if (leaf) {
            for (int j = 1; j <= half; ++j) {
#if __GNUC__ >= 12
                kf_odd_vector both, pair;
                kf_odd_pack(&both, out + j*m, out + (p - j)*m);
                kf_odd_pair(&pair, &both);
                const kiss_fft_cpx s = {pair[0], pair[1]};
#else
                const kiss_fft_cpx x = out[j*m], y = out[(p - j)*m];
                const kiss_fft_cpx s = {x.r + y.r, x.i + y.i};
                const kiss_fft_cpx d = {x.r - y.r, x.i - y.i};
                const kf_odd_vector pair = {s.r, s.i, d.i, d.r};
#endif
                pairs[j - 1] = pair;
                C_ADDTO(sum, s);
            }
        } else {
            const kiss_fft_cpx *low_data = out + m, *high_data = out + (p - 1)*m;
            const kiss_fft_cpx *low_twiddle = tw + phase, *high_twiddle = tw + (p - 1)*phase;
            for (int j = 1; j <= half; ++j) {
#if __GNUC__ >= 12
                kf_odd_vector both, pair;
                kf_odd_pack(&both, low_data, high_data);
                if (phase) {
                    kf_odd_vector twiddles;
                    kf_odd_pack(&twiddles, low_twiddle, high_twiddle);
                    const kf_odd_vector real = __builtin_shufflevector(twiddles, twiddles, 0, 0, 2, 2);
                    const kf_odd_vector imag = __builtin_shufflevector(twiddles, twiddles, 1, 1, 3, 3);
                    const kf_odd_vector swapped = __builtin_shufflevector(both, both, 1, 0, 3, 2);
                    const kf_odd_vector sign = {-1, 1, -1, 1};
                    both = both*real + swapped*imag*sign;
                }
                kf_odd_pair(&pair, &both);
#else
                kiss_fft_cpx x = *low_data, y = *high_data;
                kf_odd_vector both = {x.r, y.r, x.i, y.i};
                if (phase) {
                    /* Pack the complementary products in [xr, yr, xi, yi] order. */
                    const kiss_fft_cpx a = *low_twiddle, b = *high_twiddle;
                    const kf_odd_vector real = {a.r, b.r, a.r, b.r};
                    const kf_odd_vector imag = {-a.i, -b.i, a.i, b.i};
                    const kf_odd_vector swapped = {both[2], both[3], both[0], both[1]};
                    both = both*real + swapped*imag;
                }
                const kf_odd_vector left = {both[0], both[2], both[2], both[0]};
                const kf_odd_vector right = {both[1], both[3], both[3], both[1]};
                const kf_odd_vector sign = {1, 1, -1, -1};
                const kf_odd_vector pair = left + right*sign;
#endif
                const kiss_fft_cpx s = {pair[0], pair[1]};
                pairs[j - 1] = pair;
                C_ADDTO(sum, s);
                low_data += m;
                high_data -= m;
                low_twiddle += phase;
                high_twiddle -= phase;
            }
        }
        *out = sum;
        if (leaf) {
            for (int k = 0; k < half; ++k)
                kf_odd_emit(out, grid[k], roots, pairs, dc, m, p, half, k);
        } else {
#if __GNUC__ >= 8
#pragma GCC unroll 1
#endif
            for (int k = 0; k < half; ++k)
                kf_odd_emit(out, grid[k], roots, pairs, dc, m, p, half, k);
        }
    }
}
#if __GNUC__ >= 12
/* One shared loop also handles the unit-stride columns of radix 11 and 13. */
__attribute__((noinline, optimize("no-unswitch-loops", "no-version-loops-for-strides")))
#else
__attribute__((noinline, optimize("no-unswitch-loops")))
#endif
static void kf_bfly_small_odd_fast(kiss_fft_cpx *out, size_t fstride,
        const kiss_fft_cfg st, int m, int p)
{
    kf_bfly_small_odd_body(out, fstride, st, m, p, 0);
}

/* Keep the cosine and sine accumulators in separate SSE2 registers. */
typedef kiss_fft_scalar kf_odd_double_vector
    __attribute__((vector_size(2*sizeof(kiss_fft_scalar))));

static inline kf_odd_double_vector kf_odd_load(const kiss_fft_cpx *point)
{
    kf_odd_double_vector value;
    memcpy(&value, point, sizeof(value));
    return value;
}

static inline kf_odd_double_vector kf_odd_twiddle(kf_odd_double_vector value,
        const kiss_fft_cpx *tw)
{
    const kf_odd_double_vector cosine = {tw->r, tw->r};
    const kf_odd_double_vector sine = {-tw->i, tw->i};
    const kf_odd_double_vector swap = {value[1], value[0]};
    return value*cosine + swap*sine;
}

#if __GNUC__ >= 12
__attribute__((noinline, optimize("no-unswitch-loops", "no-version-loops-for-strides")))
#else
__attribute__((noinline, optimize("no-unswitch-loops")))
#endif
static void kf_bfly_small_odd_double(kiss_fft_cpx *out, size_t fstride,
        const kiss_fft_cfg st, int m, int p)
{
    const int half = p/2;
    const unsigned char (*grid)[6] = kf_odd_grids[p == 7 ? 0 : p == 11 ? 1 : 2];
    const kiss_fft_cpx *tw = st->twiddles;
    const size_t step = fstride*m;
    /* Each active grid entry is a root index from 1 through p - 1. */
    kf_odd_double_vector cosines[13], sines[13];
#if __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    for (int j = 1; j <= half; ++j) {
        const kiss_fft_cpx root = tw[j*step];
        const kf_odd_double_vector cosine = {root.r, root.r};
        const kf_odd_double_vector sine = {-root.i, root.i};
        cosines[j] = cosine;
        cosines[p - j] = cosine;
        sines[j] = sine;
        sines[p - j] = -sine;
    }
    /* p*m*fstride == st->nfft bounds phase and its multiples. */
    unsigned phase = 0;
    for (int u = 0; u < m; ++u, ++out, phase += (unsigned)fstride) {
        const kf_odd_double_vector dc = kf_odd_load(out);
        kf_odd_double_vector sum = dc, sums[6], diffs[6];
        const kiss_fft_cpx *lo = out + m, *hi = out + (p - 1)*m;
        const kiss_fft_cpx *lo_tw = tw + phase, *hi_tw = tw + (p - 1)*phase;
#if __GNUC__ >= 8
#pragma GCC unroll 1
#endif
        for (int j = 0; j < half; ++j) {
            kf_odd_double_vector x = kf_odd_load(lo), y = kf_odd_load(hi);
            if (phase) {
                x = kf_odd_twiddle(x, lo_tw);
                y = kf_odd_twiddle(y, hi_tw);
            }
            const kf_odd_double_vector diff = x - y;
            const kf_odd_double_vector swap = {diff[1], diff[0]};
            sums[j] = x + y;
            diffs[j] = swap;
            sum += sums[j];
            lo += m;
            hi -= m;
            lo_tw += phase;
            hi_tw -= phase;
        }
        memcpy(out, &sum, sizeof(sum));
#if __GNUC__ >= 8
#pragma GCC unroll 1
#endif
        for (int k = 0; k < half; ++k) {
            kf_odd_double_vector even = dc, odd = {0, 0};
            const unsigned char *row = grid[k];
            even += cosines[row[0]] * sums[0];
            odd += sines[row[0]] * diffs[0];
            even += cosines[row[1]] * sums[1];
            odd += sines[row[1]] * diffs[1];
            even += cosines[row[2]] * sums[2];
            odd += sines[row[2]] * diffs[2];
            if (half > 3) {
                even += cosines[row[3]] * sums[3];
                odd += sines[row[3]] * diffs[3];
                even += cosines[row[4]] * sums[4];
                odd += sines[row[4]] * diffs[4];
                if (half == 6) {
                    even += cosines[row[5]] * sums[5];
                    odd += sines[row[5]] * diffs[5];
                }
            }
            const kf_odd_double_vector pos = even + odd, neg = even - odd;
            memcpy(out + (k + 1)*m, &pos, sizeof(pos));
            memcpy(out + (p - k - 1)*m, &neg, sizeof(neg));
        }
    }
}

#else

/* A small odd radix has conjugate coefficients for opposing outputs.
 * Reuse each complementary input pair's sum and difference. */
static void kf_bfly_small_odd(kiss_fft_cpx *Fout, size_t fstride,
        const kiss_fft_cfg st, int m, int p)
{
    const kiss_fft_cpx *tw = st->twiddles;
    const size_t step = fstride*m;
    const int half = p/2;
    /* Narrow induction saves code in GCC fast-math builds.
     * Since p*m*fstride == st->nfft, the phase and its multiples fit. */
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__)
    const unsigned phase_stride = (unsigned)fstride;
    unsigned phase = 0;
#endif
    kiss_fft_cpx roots[13];
    int j, k, u;

    for (j = 1; j <= half; ++j) {
        roots[j] = tw[j*step];
        roots[p - j].r = roots[j].r;
        roots[p - j].i = -roots[j].i;
    }
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__)
    for (u = 0; u < m; ++u, ++Fout, phase += phase_stride) {
#else
    for (u = 0; u < m; ++u, ++Fout) {
        const size_t phase = u*fstride;
#endif
        const kiss_fft_cpx dc = *Fout;

        kiss_fft_cpx sum[6], diff[6];
        for (j = 1; j <= half; ++j) {
            kiss_fft_cpx first, second;
            if (phase) {
                C_MUL(first, Fout[j*m], tw[j*phase]);
                C_MUL(second, Fout[(p - j)*m], tw[(p - j)*phase]);
            } else {
                first = Fout[j*m];
                second = Fout[(p - j)*m];
            }
            C_ADD(sum[j - 1], first, second);
            C_SUB(diff[j - 1], first, second);
            C_ADDTO(*Fout, sum[j - 1]);
        }

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__)
        if (sizeof(kiss_fft_scalar) == sizeof(double) && p == 11) {
            static const unsigned char rows[5][5] = {
                {1, 2, 3, 4, 5}, {2, 4, 6, 8, 10}, {3, 6, 9, 1, 4},
                {4, 8, 1, 5, 9}, {5, 10, 4, 9, 3}
            };
            for (k = 0; k < 5; ++k) {
                kiss_fft_cpx even = dc;
                kiss_fft_cpx odd = {0, 0};
                for (j = 0; j < 5; ++j) {
                    const kiss_fft_cpx w = roots[rows[k][j]];
                    even.r += w.r*sum[j].r;
                    even.i += w.r*sum[j].i;
                    odd.r += w.i*diff[j].i;
                    odd.i += w.i*diff[j].r;
                }
                Fout[(k + 1)*m].r = even.r - odd.r;
                Fout[(k + 1)*m].i = even.i + odd.i;
                Fout[(10 - k)*m].r = even.r + odd.r;
                Fout[(10 - k)*m].i = even.i - odd.i;
            }
            continue;
        }
#endif
        for (k = 1; k <= half; ++k) {
            kiss_fft_cpx even = dc;
            kiss_fft_cpx odd = { 0, 0 };
            int idx = k;
            for (j = 0; j < half; ++j) {
                const kiss_fft_cpx w = roots[idx];
                even.r += w.r*sum[j].r;
                even.i += w.r*sum[j].i;
                odd.r += w.i*diff[j].i;
                odd.i += w.i*diff[j].r;
                idx += k;
                if (idx >= p)
                    idx -= p;
            }
            Fout[k*m].r = even.r - odd.r;
            Fout[k*m].i = even.i + odd.i;
            Fout[(p - k)*m].r = even.r + odd.r;
            Fout[(p - k)*m].i = even.i - odd.i;
        }
    }
}
#endif
#endif

#ifdef KISS_FFT_FAST_RADICES
/* A 32-bit length has at most 19 stages: at most one radix 2, and
 * every other radix is at least 3. Use the last three factor slots
 * for convolution metadata. The kernel offset is relative to twiddles[nfft]. */
enum {
    KF_CONVOLUTION_RADIX = 2*MAXFACTORS - 3,
    KF_CONVOLUTION_PADDED,
    KF_CONVOLUTION_KERNEL_OFFSET
};
#if defined(__GNUC__)
__attribute__((noinline))
#endif
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
/* Keep the convolution phase cases in shared loops. */
__attribute__((optimize("no-unswitch-loops")))
#endif
static int kf_bfly_convolution(kiss_fft_cpx *Fout, const kiss_fft_cpx *input,
        size_t stride, const kiss_fft_cfg st, int m, int radix);
#endif

/* perform the butterfly for one stage of a mixed radix FFT */
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__)
__attribute__((noinline))
#endif
static void kf_bfly_generic(
        kiss_fft_cpx * Fout,
        const size_t fstride,
        const kiss_fft_cfg st,
        int m,
        int p
        )
{
    int u, q1, q;
    kiss_fft_cpx * twiddles = st->twiddles;
    const unsigned nfft = (unsigned)st->nfft;
#ifndef KISS_FFT_USE_ALLOCA
    /* Small unsupported radices recur at the leaves of mixed-radix FFTs. */
    kiss_fft_cpx scratch_local[16];
#endif
    kiss_fft_cpx *scratch;

#ifdef KISS_FFT_FAST_RADICES
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__)
    if (sizeof(kiss_fft_scalar) == sizeof(float)) {
        /* A single radix-7 column specializes the common dot product. */
        if (p == 7 && m == 1) {
            kf_bfly_small_odd_body(Fout, fstride, st, 1, 7, 1);
            return;
        }
        if (p == 7 || p == 11 || p == 13) {
            kf_bfly_small_odd_fast(Fout, fstride, st, m, p);
            return;
        }
    }
#else
    switch (p) {
        case 7: kf_bfly_small_odd(Fout, fstride, st, m, 7); return;
        case 11: kf_bfly_small_odd(Fout, fstride, st, m, 11); return;
        case 13: kf_bfly_small_odd(Fout, fstride, st, m, 13); return;
    }
#endif
    if (p == st->factors[KF_CONVOLUTION_RADIX] &&
            (m != 1 || st->factors[KF_CONVOLUTION_PADDED] >= p) &&
            kf_bfly_convolution(Fout, NULL, fstride, st, m, p))
        return;
#endif

#ifndef KISS_FFT_USE_ALLOCA
    scratch = p <= (int)(sizeof(scratch_local) / sizeof(*scratch_local))
        ? scratch_local : (kiss_fft_cpx*)KISS_FFT_TMP_ALLOC(sizeof(kiss_fft_cpx)*p);
#else
    scratch = (kiss_fft_cpx*)KISS_FFT_TMP_ALLOC(sizeof(kiss_fft_cpx)*p);
#endif
    if (scratch == NULL){
        KISS_FFT_ERROR("Memory allocation failed.");
        return;
    }

    for (u = 0; u < m; ++u) {
        for (q = p; q-- > 0;) {
            scratch[q] = Fout[u + q*m];
            C_FIXDIV(scratch[q], p);
        }

        for (q1 = 0; q1 < p; ++q1) {
            const int k = u + q1*m;
            /* Both terms are below nfft, so their sum fits unsigned. */
            const unsigned step = (unsigned)(fstride*k);
            unsigned index = 0;
            kiss_fft_cpx sum = scratch[0];
            for (q = 1; q < p; ++q) {
                kiss_fft_cpx term;
                index += step;
                if (index >= nfft)
                    index -= nfft;
                C_MUL(term, scratch[q], twiddles[index]);
                C_ADDTO(sum, term);
            }
            Fout[k] = sum;
        }
    }
#ifndef KISS_FFT_USE_ALLOCA
    if (scratch != scratch_local)
        KISS_FFT_TMP_FREE(scratch);
#endif
}

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
/* Reuse the butterfly loops across unit and non-unit twiddle strides. */
__attribute__((optimize("no-version-loops-for-strides")))
#endif
static
void kf_work(
        kiss_fft_cpx * Fout,
        const kiss_fft_cpx * f,
        const size_t fstride,
        int in_stride,
        int * factors,
        const kiss_fft_cfg st
        )
{
    kiss_fft_cpx * Fout_beg=Fout;
    const int p=*factors++; /* the radix  */
    const int m=*factors++; /* stage's fft length/p */
    const kiss_fft_cpx * Fout_end = Fout + p*m;

#ifdef _OPENMP
    // use openmp extensions at the
    // top-level (not recursive)
    if (fstride==1 && p<=5 && m!=1
#ifdef KISS_FFT_FAST_RADICES
            && st->factors[KF_CONVOLUTION_PADDED] >= 0
#endif
            )
    {
        int k;

        // execute the p different work units in different threads
#       pragma omp parallel for
        for (k=0;k<p;++k)
            kf_work( Fout +k*m, f+ fstride*in_stride*k,fstride*p,in_stride,factors,st);
        /* Recombine below after all threads have joined. */
    } else
#endif
    if (m==1) {
#ifdef KISS_FFT_FAST_RADICES
        if (p >= 257 && p == st->factors[KF_CONVOLUTION_RADIX] &&
                st->factors[KF_CONVOLUTION_PADDED] < p &&
                kf_bfly_convolution(Fout, f, fstride*in_stride, st, 1, p))
            return;
#endif
        do{
            *Fout = *f;
            f += fstride*in_stride;
        }while(++Fout != Fout_end );
    }else{
        do{
            // recursive call:
            // DFT of size m*p performed by doing
            // p instances of smaller DFTs of size m,
            // each one takes a decimated version of the input
            kf_work( Fout , f, fstride*p, in_stride, factors,st);
            f += fstride*in_stride;
        }while( (Fout += m) != Fout_end );
    }

    Fout=Fout_beg;

    // recombine the p smaller DFTs
    switch (p) {
        case 2: kf_bfly2(Fout,fstride,st,m); break;
        case 3: kf_bfly3(Fout,fstride,st,m); break;
        case 4: kf_bfly4(Fout,fstride,st,m); break;
        case 5: kf_bfly5(Fout,fstride,st,m); break;
        default:
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && defined(__SSE2__)
            /* Dispatch these stages before entering the generic butterfly. */
            if (sizeof(kiss_fft_scalar) != sizeof(float) &&
                    (p == 7 || p == 11 || p == 13))
                kf_bfly_small_odd_double(Fout, fstride, st, m, p);
            else
#endif
                kf_bfly_generic(Fout,fstride,st,m,p);
            break;
    }
}

/* Share the 2/3/5-smooth check used for plan selection and padding. */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
__attribute__((optimize("Os")))
#endif
static int kf_is_smooth(int rest)
{
    while (rest % 2 == 0)
        rest /= 2;
    while (rest % 3 == 0)
        rest /= 3;
    while (rest % 5 == 0)
        rest /= 5;
    return rest == 1;
}

#ifdef KISS_FFT_FAST_RADICES
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
__attribute__((noinline))
#endif
static int kf_rader_mod_pow(int base, int exponent, int modulus)
{
    /* Both factors are below radix, which is at most 65536. */
    uint32_t value = 1, power = base;
    while (exponent) {
        if (exponent & 1)
            value = value*power % modulus;
        power = power*power % modulus;
        exponent >>= 1;
    }
    return (int)value;
}

/* The radix is prime and radix - 1 is 2/3/5-smooth. Test the
 * maximal proper divisors of the group order to find a generator. */
static int kf_rader_generator(int radix)
{
    const int order = radix - 1;
    int candidate;
    for (candidate = 2; candidate < radix; ++candidate) {
        if (kf_rader_mod_pow(candidate, order/2, radix) != 1 &&
                (order % 3 || kf_rader_mod_pow(candidate, order/3, radix) != 1) &&
                (order % 5 || kf_rader_mod_pow(candidate, order/5, radix) != 1))
            return candidate;
    }
    return 0;
}

static int kf_rader_index(const unsigned char *map, int i)
{
    uint16_t index;
    memcpy(&index, map + i*sizeof(index), sizeof(index));
    return index;
}

static void kf_rader_set_index(unsigned char *map, int i, uint16_t index)
{
    memcpy(map + i*sizeof(index), &index, sizeof(index));
}

static size_t kf_convolution_kernel_offset(int nfft, int radix, int padded)
{
    const size_t extra = padded < radix
        ? (((size_t)padded + 1)*sizeof(uint16_t) + sizeof(kiss_fft_cpx) - 1)/sizeof(kiss_fft_cpx)
        : (size_t)radix;
    const size_t twiddle_and_chirp = (size_t)nfft + extra;
    return twiddle_and_chirp > (size_t)padded ? twiddle_and_chirp : (size_t)padded;
}

static size_t kf_convolution_state_offset(size_t coeffs)
{
    return KISS_FFT_PACK_SIZE_UP(sizeof(struct kiss_fft_state) +
                                (coeffs - 1)*sizeof(kiss_fft_cpx));
}

/* The writable work planes and the kernel occupy disjoint ranges. */
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
__attribute__((noinline))
#endif
static kiss_fft_cpx kf_convolve(kiss_fft_cpx *KF_RESTRICT buf, kiss_fft_cpx *spectrum,
        const kiss_fft_cpx *kernel, kiss_fft_cfg conv)
{
    int i;
    kiss_fft_cpx dc;

    kiss_fft(conv, buf, spectrum);
    dc = spectrum[0];
    /* Conjugate before and after the second forward FFT to invert it. */
    for (i = 0; i < conv->nfft; ++i) {
        C_MUL(buf[i], spectrum[i], kernel[i]);
        buf[i].i = -buf[i].i;
    }
    kiss_fft(conv, buf, spectrum);
    return dc;
}

static inline void kf_bluestein_gather(kiss_fft_cpx *KF_RESTRICT buf,
        const kiss_fft_cpx *src, const kiss_fft_cpx *chirp,
        const kiss_fft_cpx *twiddles, int radix, int stride, size_t phase)
{
    int i;
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
    if (phase) {
        for (i = 0; i < radix; ++i) {
            const kiss_fft_cpx sample = src[i*stride];
            kiss_fft_cpx value;
            C_MUL(value, sample, twiddles[i*phase]);
            C_MUL(buf[i], value, chirp[i]);
        }
    } else {
        for (i = 0; i < radix; ++i)
            C_MUL(buf[i], src[i*stride], chirp[i]);
    }
#else
    for (i = 0; i < radix; ++i) {
        const kiss_fft_cpx sample = src[i*stride];
        kiss_fft_cpx value = sample;
        if (phase)
            C_MUL(value, sample, twiddles[i*phase]);
        C_MUL(buf[i], value, chirp[i]);
    }
#endif
}

static inline void kf_bluestein_scatter(kiss_fft_cpx *KF_RESTRICT out,
        const kiss_fft_cpx *spectrum, const kiss_fft_cpx *chirp,
        int radix, int stride)
{
    int i;
    for (i = 0; i < radix; ++i) {
        const kiss_fft_cpx value = { spectrum[i].r, -spectrum[i].i };
        C_MUL(out[i*stride], value, chirp[i]);
    }
}

#undef KF_RESTRICT

static inline void kf_rader_scatter(kiss_fft_cpx *out, int stride,
        const kiss_fft_cpx *spectrum, const unsigned char *map, int len,
        kiss_fft_cpx first)
{
    int i;
    for (i = 0; i < len; ++i) {
        const int j = kf_rader_index(map, i);
        out[j*stride].r = first.r + spectrum[i].r;
        out[j*stride].i = first.i - spectrum[i].i;
    }
}

/* A leaf with separate input can borrow its output as one work plane.
 * Other stages allocate both planes to keep the shared plan immutable. */
static int kf_bfly_convolution(kiss_fft_cpx *Fout, const kiss_fft_cpx *input,
        size_t stride, const kiss_fft_cfg st, int m, int radix)
{
    const int padded = st->factors[KF_CONVOLUTION_PADDED];
    const size_t kernel_offset = (size_t)st->nfft + st->factors[KF_CONVOLUTION_KERNEL_OFFSET];
    const size_t offset = kf_convolution_state_offset(kernel_offset + padded);
    const kiss_fft_cfg conv = (kiss_fft_cfg)((char*)st + offset);
    const kiss_fft_cpx *chirp = st->twiddles + st->nfft;
    const kiss_fft_cpx *kernel = st->twiddles + kernel_offset;
    const size_t work_len = (input ? 1 : 2)*(size_t)padded;
    kiss_fft_cpx *work = (kiss_fft_cpx*)KISS_FFT_TMP_ALLOC(work_len*sizeof(*work));
    kiss_fft_cpx *buf, *spectrum;
    int i, u;

    if (!work)
        return 0;
    buf = input ? Fout : work;
    spectrum = input ? work : work + padded;

    for (u = 0; u < m; ++u) {
        const size_t phase = u*stride;
        const kiss_fft_cpx *src = input ? input : Fout + u;
        kiss_fft_cpx dc;

        if (padded < radix) {
            const unsigned char *map = (const unsigned char *)chirp;
            const size_t input_stride = input ? stride : (size_t)m;

            if (phase) {
                for (i = 0; i < padded; ++i) {
                    const int j = kf_rader_index(map, padded - i);
                    const kiss_fft_cpx sample = src[j*input_stride];
                    const kiss_fft_cpx twiddle = st->twiddles[j*phase];
                    C_MUL(buf[i], sample, twiddle);
                }
            } else {
                for (i = 0; i < padded; ++i)
                    buf[i] = src[kf_rader_index(map, padded - i)*input_stride];
            }
        } else {
            /* Bluestein uses two temporary planes disjoint from Fout and the plan. */
            kf_bluestein_gather(buf, Fout + u, chirp, st->twiddles, radix, m, phase);
            memset(buf + radix, 0, (padded - radix)*sizeof(*buf));
        }

        dc = kf_convolve(buf, spectrum, kernel, conv);

        if (padded < radix) {
            const unsigned char *map = (const unsigned char *)chirp;
            const kiss_fft_cpx first = src[0];
            C_ADD(Fout[u], first, dc);
            if (m == 1)
                kf_rader_scatter(Fout, 1, spectrum, map, padded, first);
            else
                kf_rader_scatter(Fout + u, m, spectrum, map, padded, first);
        } else {
            kf_bluestein_scatter(Fout + u, spectrum, chirp, radix, m);
        }
    }
    KISS_FFT_TMP_FREE(work);
    return 1;
}
#endif

/*  facbuf is populated by p1,m1,p2,m2, ...
    where
    p[i] * m[i] = m[i-1]
    m0 = n                  */
static
int *kf_factor(int n,int * facbuf)
{
    int p=4;
    const double root = sqrt((double)n);
    const int floor_sqrt = (int)root;
    /*factor out powers of 4, powers of 2, then any remaining primes */
    do {
        while (n % p) {
            switch (p) {
                case 4: p = 2; break;
                case 2: p = 3; break;
                default: p += 2; break;
            }
            if (p > floor_sqrt)
                p = n;          /* no more factors, skip to end */
        }
        n /= p;
        *facbuf++ = p;
        *facbuf++ = n;
    } while (n > 1);
    return facbuf;
}

static const double kf_pi = 3.141592653589793238462643383279502884197169399375105820974944;

/* Share the outer and convolution table initialization in fast builds. */
#if defined(__GNUC__) && defined(KISS_FFT_FAST_RADICES)
__attribute__((noinline))
#endif
static void kf_init(kiss_fft_cfg st, int nfft, int inverse_fft, int twiddle_count)
{
    const double phase = inverse_fft ? 2*kf_pi : -2*kf_pi;
    int i;
    st->nfft = nfft;
    st->inverse = inverse_fft;
    for (i = 0; i < twiddle_count; ++i)
        kf_cexp(st->twiddles + i, phase*i / nfft);
}

#ifdef KISS_FFT_FAST_RADICES
/* For a smooth FFT stage, fstride * radix * m == padded. The greatest
 * twiddle step is (radix - 1) * fstride, and the stage uses m entries
 * from that sequence. Its final pointer increment can reach one past
 * the table, at (radix - 1) * padded / radix. */
static int kf_convolution_twiddle_count(int padded)
{
    const int largest = padded % 5 == 0 ? 5 :
                        padded % 4 == 0 ? 4 :
                        padded % 3 == 0 ? 3 : 2;
    return padded - padded/largest;
}

static int kf_convolution_size(int nfft, int radix, size_t *total, size_t *kernel_offset)
{
    int padded;
    size_t coeffs, child_size;

    /* Leave headroom for the enclosing real or multidimensional plan. */
    if (radix < 257 || radix > 65536 ||
            (size_t)nfft > SIZE_MAX/(8*sizeof(kiss_fft_cpx)))
        return 0;

    padded = kf_is_smooth(radix - 1) ? radix - 1 :
             kiss_fft_next_fast_size(2*radix - 1);
    *kernel_offset = kf_convolution_kernel_offset(nfft, radix, padded);
    coeffs = *kernel_offset + padded;
    child_size = sizeof(struct kiss_fft_state) +
        (kf_convolution_twiddle_count(padded) - 1)*sizeof(kiss_fft_cpx);

#ifdef KISS_FFT_USE_ALLOCA
    if (2*(size_t)padded*sizeof(kiss_fft_cpx) > 64*1024)
        return 0;
#endif
    if (coeffs > (SIZE_MAX - child_size - 2*sizeof(struct kiss_fft_state))/
                 sizeof(kiss_fft_cpx))
        return 0;
    *total = kf_convolution_state_offset(coeffs) + child_size;
    return padded;
}

#if defined(__GNUC__)
__attribute__((cold))
#endif
static void kf_init_convolution(kiss_fft_cfg st, int nfft, int inverse_fft,
        int radix, int padded, size_t kernel_offset)
{
    const size_t offset = kf_convolution_state_offset(kernel_offset + padded);
    const double phase = (inverse_fft ? -kf_pi : kf_pi) / radix;
    const kiss_fft_scalar norm = (kiss_fft_scalar)1 / padded;
    kiss_fft_cfg conv = (kiss_fft_cfg)((char*)st + offset);
    kiss_fft_cpx *initial = st->twiddles;
    kiss_fft_cpx *chirp = initial + nfft;
    kiss_fft_cpx *kernel = initial + kernel_offset;
    int i;

    st->factors[KF_CONVOLUTION_RADIX] = radix;
    st->factors[KF_CONVOLUTION_PADDED] = padded;
    st->factors[KF_CONVOLUTION_KERNEL_OFFSET] = (int)(kernel_offset - nfft);
    conv->factors[KF_CONVOLUTION_RADIX] = 0;
    conv->factors[KF_CONVOLUTION_PADDED] = -1; /* Keep inner convolution FFTs serial. */
    kf_factor(padded, conv->factors);
    kf_init(conv, padded, 0, kf_convolution_twiddle_count(padded));

    if (padded < radix) {
        const int generator = kf_rader_generator(radix);
        unsigned char *output_map = (unsigned char *)chirp;
        const double step = -2*phase;
        int j = 1;

        /* Inverse powers give the output order and kernel coefficients.
         * Read the same table backwards for the input. Duplicate the first
         * entry at the end to start both orders at index 1. */
        kf_rader_set_index(output_map, padded, 1);
        for (i = 0; i < padded; ++i) {
            const double angle = step*j;
            kf_rader_set_index(output_map, i, j);
            kf_cexp(initial + i, angle);
            j = (int)((uint32_t)j*generator % radix);
        }
    } else {
        /* Borrow the outer tables to build the padded Bluestein kernel. */
        memset(initial + radix, 0, (padded - 2*radix + 1)*sizeof(*initial));
        for (i = 0; i < radix; ++i) {
            const double angle = phase*((int64_t)i*i % (2*radix));
            kf_cexp(initial + i, angle);
            if (i)
                initial[padded - i] = initial[i];
        }
    }

    kiss_fft(conv, initial, kernel);
    for (i = 0; i < padded; ++i)
        C_MULBYSCALAR(kernel[i], norm);
    if (padded >= radix) {
        for (i = 0; i < radix; ++i) {
            chirp[i].r = initial[i].r;
            chirp[i].i = -initial[i].i;
        }
    }
#ifdef KF_GCC_SPEED_PATHS
    else if (nfft == radix) {
        /* A prime-length Rader plan uses its outer twiddles only for
         * the allocation-failure fallback. Reuse the kernel roots.
         * The first half of the powers contains one member of each
         * conjugate pair. Save them above the unread kernel samples. */
        const unsigned char *map = (const unsigned char *)chirp;
        const int half = padded/2;
        for (i = 0; i < half; ++i) {
            int j = kf_rader_index(map, i);
            kiss_fft_cpx value = initial[i];
            if (j <= half) {
                value.i = -value.i;
                j = radix - j;
            }
            initial[j] = value;
        }
        initial[0].r = 1;
        initial[0].i = inverse_fft ? 0.0 : -0.0;
        for (i = 1; i <= half; ++i) {
            initial[i].r = initial[radix - i].r;
            initial[i].i = -initial[radix - i].i;
        }
    }
#endif
}
#endif

/*
 *
 * User-callable function to allocate all necessary storage space for the fft.
 *
 * The return value is a contiguous block of memory, allocated with malloc.  As such,
 * It can be freed with free(), rather than a kiss_fft-specific function.
 * */
#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
static inline __attribute__((always_inline))
kiss_fft_cfg kf_fft_alloc_impl(int nfft,int inverse_fft,void * mem,size_t * lenmem )
#else
kiss_fft_cfg kiss_fft_alloc(int nfft,int inverse_fft,void * mem,size_t * lenmem )
#endif
{
    KISS_FFT_ALIGN_CHECK(mem)

    kiss_fft_cfg st=NULL;
    // reject empty/negative sizes and the overflow condition {memneeded > SIZE_MAX}.
    if (nfft <= 0 || (size_t)nfft >= (SIZE_MAX - 2*sizeof(struct kiss_fft_state))/sizeof(kiss_fft_cpx))
        return NULL;

    size_t memneeded = KISS_FFT_ALIGN_SIZE_UP(sizeof(struct kiss_fft_state)
        + sizeof(kiss_fft_cpx)*(nfft-1)); /* twiddle factors*/

#ifdef KISS_FFT_FAST_RADICES
    const size_t direct_size = memneeded;
    int factors[2*MAXFACTORS];
    const int *end = kf_factor(nfft, factors);
    const int radix = end[-2];
    size_t kernel_offset;
    int padded = kf_convolution_size(nfft, radix, &memneeded, &kernel_offset);
#endif

    if ( lenmem==NULL ) {
        st = ( kiss_fft_cfg)KISS_FFT_MALLOC( memneeded );
#ifdef KISS_FFT_FAST_RADICES
        if (!st && padded) {
            padded = 0;
            st = (kiss_fft_cfg)KISS_FFT_MALLOC(direct_size);
        }
#endif
    }else{
        if (mem != NULL && *lenmem >= memneeded)
            st = (kiss_fft_cfg)mem;
        *lenmem = memneeded;
    }
    if (st) {
#ifdef KISS_FFT_FAST_RADICES
        memcpy(st->factors, factors, (end - factors)*sizeof(*factors));
        st->factors[KF_CONVOLUTION_RADIX] = 0;
        st->factors[KF_CONVOLUTION_PADDED] = 0;
        if (padded)
            kf_init_convolution(st, nfft, inverse_fft, radix, padded, kernel_offset);
#else
        kf_factor(nfft, st->factors);
#endif
#ifdef KF_GCC_SPEED_PATHS
        kf_init(st, nfft, inverse_fft, padded && nfft == radix && padded < radix ? 0 : nfft);
#else
        kf_init(st, nfft, inverse_fft, nfft);
#endif
    }
    return st;
}

#if defined(KF_GCC_SPEED_PATHS) && defined(__FAST_MATH__) && __GNUC__ >= 12
/* Keep float plan allocation compact without size-optimizing double setup. */
__attribute__((optimize("Os")))
static kiss_fft_cfg kf_fft_alloc_small(int nfft, int inverse_fft, void *mem, size_t *lenmem)
{
    return kf_fft_alloc_impl(nfft, inverse_fft, mem, lenmem);
}

kiss_fft_cfg kiss_fft_alloc(int nfft,int inverse_fft,void * mem,size_t * lenmem )
{
    if (sizeof(kiss_fft_scalar) == sizeof(float))
        return kf_fft_alloc_small(nfft, inverse_fft, mem, lenmem);
    return kf_fft_alloc_impl(nfft, inverse_fft, mem, lenmem);
}
#endif


/* Keep stride and in-place dispatch shared by the public wrappers. */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void kiss_fft_stride(kiss_fft_cfg st,const kiss_fft_cpx *fin,kiss_fft_cpx *fout,int in_stride)
{
    if (fin == fout) {
        //NOTE: this is not really an in-place FFT algorithm.
        //It just performs an out-of-place FFT into a temp buffer
        if (fout == NULL){
            KISS_FFT_ERROR("fout buffer NULL.");
        return;
        }

        kiss_fft_cpx * tmpbuf = (kiss_fft_cpx*)KISS_FFT_TMP_ALLOC( sizeof(kiss_fft_cpx)*st->nfft);
        if (tmpbuf == NULL){
            KISS_FFT_ERROR("Memory allocation error.");
        return;
        }



        kf_work(tmpbuf,fin,1,in_stride, st->factors,st);
        memcpy(fout,tmpbuf,sizeof(kiss_fft_cpx)*st->nfft);
        KISS_FFT_TMP_FREE(tmpbuf);
    }else{
        kf_work( fout, fin, 1,in_stride, st->factors,st );
    }
}

void kiss_fft(kiss_fft_cfg cfg,const kiss_fft_cpx *fin,kiss_fft_cpx *fout)
{
    kiss_fft_stride(cfg,fin,fout,1);
}


void kiss_fft_cleanup(void)
{
    // nothing needed any more
}

int kiss_fft_next_fast_size(int n)
{
    if (n <= 0) /* nothing to factor; avoid infinite loop for n<=0 */
        return 1;
    if (n > 2125764000) /* 2^5 * 3^12 * 5^3 is the largest 2,3,5-smooth int; n++ would overflow */
        return n;
    while (!kf_is_smooth(n))
        ++n;
    return n;
}
