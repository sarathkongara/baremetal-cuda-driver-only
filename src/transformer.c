/*
 * transformer.c — Stage 3 SKELETON ONLY (NOT DONE).
 *
 * Only sampler_argmax is real (trivial CPU code). Everything else
 * is a stub returning -1, so that no one can mistake this for a
 * working model. The stubs exist to fix the shape of the API that
 * Stage 3 will eventually fill in — see transformer.h for the
 * per-piece work list and the Flash gap.
 *
 * Compiles with plain gcc (no CUDA needed) so the shape can be
 * syntax-checked in this workspace. That proves the C is well-formed,
 * nothing more.
 */
#include "transformer.h"
#include <math.h>
#include <stdio.h>

int transformer_load(Transformer *t, const char *gguf_path)
{
    (void)t; (void)gguf_path;
    fprintf(stderr, "transformer_load: NOT IMPLEMENTED (Stage 3 skeleton)\n");
    return -1;
}

int transformer_forward(Transformer *t, const int *tokens, int n_tokens,
                        int start_pos, float *logits_out)
{
    (void)t; (void)tokens; (void)n_tokens; (void)start_pos; (void)logits_out;
    fprintf(stderr, "transformer_forward: NOT IMPLEMENTED (Stage 3 skeleton)\n");
    return -1;
}

void transformer_free(Transformer *t)
{
    (void)t;
    /* TODO: cuMemFree every DeviceTensor + KV cache. */
}

int sampler_argmax(const float *logits, int vocab_size)
{
    if (!logits || vocab_size <= 0)
        return -1;
    int start = 0;
    while (start < vocab_size && isnan(logits[start]))
        start++;
    if (start == vocab_size)
        return -1;
    int best = start;
    float best_val = logits[start];
    for (int i = start + 1; i < vocab_size; i++) {
        float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best = i;
        }
    }
    return best;
}

int sampler_top_p(const float *logits, int vocab_size,
                  float temp, float topp, uint64_t *rng_state)
{
    (void)logits; (void)vocab_size; (void)temp; (void)topp; (void)rng_state;
    fprintf(stderr, "sampler_top_p: NOT IMPLEMENTED (Stage 3 skeleton)\n");
    return -1;
}
