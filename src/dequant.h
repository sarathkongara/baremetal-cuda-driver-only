/*
 * dequant.h — Stage 3 SKELETON ONLY (NOT DONE).
 *
 * Dequantisation outline for GGUF quantised weights.
 * Only Q8_0 is implemented (it is the simple one). Everything else
 * is a declared TODO returning -1.
 *
 * Q8_0 block (32 elements), as used by llama.cpp / ggml:
 *   struct block_q8_0 { half d; int8_t qs[32]; };
 *   x[i] = qs[i] * d
 * The implementation in dequant.c follows that layout exactly.
 *
 * Q4_K block (256 elements) — TODO, layout NOT reproduced here from
 * memory because getting a single field wrong silently corrupts
 * weights. The real layout (per ggml) is: a float scale `d`, a float
 * min `dmin`, 12 scale/min bytes, and 128 bytes of 4-bit qs.
 * Implement it only from the ggml source / a verified test vector
 * (dequantise a known tensor on CPU and compare against llama.cpp),
 * never from this comment alone.
 *
 * These are HOST-side reference dequantisers for checking a GPU
 * kernel against. A real inference path needs the same math in a
 * CUDA kernel, fused into the GEMM (dequantise on the fly, in
 * shared memory / registers), not a separate host pass — otherwise
 * the GPU would be starved by HtoD traffic.
 */
#ifndef DRIVER_ONLY_DEQUANT_H
#define DRIVER_ONLY_DEQUANT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dequantise one Q8_0 block (32 int8 + 1 half scale) to float.
 * `block` points at 34 bytes: 2-byte half scale, then 32 int8.
 * Returns 0 on success. Implemented in dequant.c. */
int dequant_q8_0_block(const uint8_t *block, float *out32);

/* Dequantise a whole Q8_0 tensor: n_elems must be a multiple of 32.
 * Returns 0 on success, -1 on bad size. Implemented in dequant.c. */
int dequant_q8_0(const uint8_t *data, size_t n_elems, float *out);

/* TODO: Q4_K (256 elements per block). Stub: returns -1. */
int dequant_q4_k_block(const uint8_t *block, float *out256);

/* TODO: Q6_K. Stub: returns -1. */
int dequant_q6_k_block(const uint8_t *block, float *out256);

#ifdef __cplusplus
}
#endif
#endif /* DRIVER_ONLY_DEQUANT_H */
