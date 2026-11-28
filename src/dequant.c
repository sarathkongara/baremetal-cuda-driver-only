/*
 * dequant.c — Stage 3 SKELETON: Q8_0 dequantisation (implemented),
 * Q4_K / Q6_K (stubs, NOT DONE).
 *
 * Q8_0 block layout (34 bytes): half scale `d`, then 32 int8 `qs`.
 *   x[i] = qs[i] * d
 * The half is stored little-endian IEEE-754 binary16 and converted via
 * fp16_util.h (no <cuda_fp16.h> on the host side) so the reference
 * dequantiser compiles with plain gcc.
 *
 * Test vector to check against before trusting it: take a tensor
 * from a real GGUF, dequantise with this code and with llama.cpp's
 * ggml, and compare element-for-element. That check has NOT been
 * run in this workspace (no GGUF file and no llama.cpp here).
 */
#include "dequant.h"
#include "fp16_util.h"
#include <string.h>

static inline void dequant_q8_0_block_unchecked(const uint8_t *block,
                                                float *out32)
{
    uint16_t h = (uint16_t)block[0] | ((uint16_t)block[1] << 8);
    float d = fp16_half_to_float(h);
    int8_t qs[32];
    memcpy(qs, block + 2, sizeof(qs));
    for (int i = 0; i < 32; i++)
        out32[i] = (float)qs[i] * d;
}

int dequant_q8_0_block(const uint8_t *block, float *out32)
{
    if (!block || !out32)
        return -1;
    dequant_q8_0_block_unchecked(block, out32);
    return 0;
}

int dequant_q8_0(const uint8_t *data, size_t n_elems, float *out)
{
    if (!data || !out || n_elems % 32 != 0)
        return -1;
    size_t n_blocks = n_elems / 32;
    for (size_t b = 0; b < n_blocks; b++)
        dequant_q8_0_block_unchecked(data + b * 34, out + b * 32);
    return 0;
}

int dequant_q4_k_block(const uint8_t *block, float *out256)
{
    /* TODO — see dequant.h. Do NOT guess the layout. */
    (void)block; (void)out256;
    return -1;
}

int dequant_q6_k_block(const uint8_t *block, float *out256)
{
    /* TODO — see dequant.h. */
    (void)block; (void)out256;
    return -1;
}
