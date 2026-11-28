/*
 * fp16_util.h — plain-C float <-> IEEE-754 binary16 conversion.
 *
 * Used by the Stage 2/3 host code (compiled with gcc, no nvcc /
 * cuda_fp16.h) so host data can be stored as __half bits (uint16_t)
 * without pulling in any CUDA header.
 *
 * Round-to-nearest-even on float->half. Subnormals are handled;
 * finite overflow saturates to +/-inf; infinities / NaNs pass through
 * as half inf / quiet NaN.
 */
#ifndef DRIVER_ONLY_FP16_UTIL_H
#define DRIVER_ONLY_FP16_UTIL_H

#include <stdint.h>
#include <string.h>

static inline float fp16_half_to_float(uint16_t h)
{
    uint32_t sign = ((uint32_t)h >> 15) & 1u;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            /* Exact for mant in [1, 1023]: (-1)^sign * mant * 2^-24. */
            float v = (float)mant * (1.0f / 16777216.0f);
            memcpy(&f, &v, sizeof(f));
            f |= sign << 31;
        }
    } else if (exp == 31) {
        /* Inf if mant == 0; quiet NaN preserving payload if mant != 0. */
        f = (sign << 31) | (0xffu << 23) | (mant ? (0x00400000u | (mant << 13)) : 0u);
    } else {
        f = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t fp16_float_to_half(float x)
{
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    uint32_t sign    = (f >> 16) & 0x8000u;
    uint32_t raw_exp = (f >> 23) & 0xffu;
    uint32_t mant    = f & 0x7fffffu;
    if (raw_exp == 0xffu) {
        /* Float Inf -> half Inf; Float NaN -> quiet half NaN. */
        return (uint16_t)(sign | 0x7c00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    int32_t exp = (int32_t)raw_exp - 127 + 15;
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00u); /* Finite overflow -> +/-Inf. */
    if (exp <= 0) {
        if (exp < -10)
            return (uint16_t)sign;
        /* Subnormal half: shift mantissa, round to nearest even. */
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = mant >> shift;
        uint32_t round_bit = 1u << (shift - 1);
        if ((mant & round_bit) && ((mant & (round_bit - 1)) || (half & 1u)))
            half++;
        return (uint16_t)(sign | half);
    }
    /* Normal: round mantissa to 10 bits, round-to-nearest-even. */
    uint32_t half = ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t round_bit = 0x1000u;
    if ((mant & round_bit) && ((mant & (round_bit - 1)) || (half & 1u)))
        half++;
    return (uint16_t)(sign | half);
}

#endif /* DRIVER_ONLY_FP16_UTIL_H */
