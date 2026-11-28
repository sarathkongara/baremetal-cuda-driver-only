/*
 * transformer.h — Stage 3 SKELETON ONLY (NOT DONE).
 *
 * Structure, types and TODOs for a Qwen3-4B-class transformer
 * forward pass on the GPU. No forward pass is implemented here.
 * Every function that would do real work returns -1 / is a stub.
 *
 * Model shape (Qwen3-4B class — VERIFY against the actual model's
 * config.json / GGUF metadata before coding against these numbers):
 *   dim ~2560, hidden_dim ~9728, n_layers 36, n_heads 32,
 *   n_kv_heads 8 (GQA), head_dim 128, vocab ~151936, ctx 4096+.
 * Do NOT hard-code these; read them from the GGUF metadata at load.
 *
 * Per-layer work, in order:
 *   x = RMSNorm(x); q,k,v = Q/K/V proj (GEMM, dequant on the fly)
 *   q,k = QK-Norm; q,k = RoPE(q,k, pos); attn = GQA(q,k,v, kv_cache)
 *   x += attn @ o_proj; x = RMSNorm(x)
 *   x += down(silu(gate(x)) * up(x))            (SwiGLU MLP)
 * Final: RMSNorm, lm_head GEMM -> logits, sampler -> next token.
 *
 * What each piece needs (none of it is in this repo yet):
 *  - GEMM: Stage 2 tiled FP16 GEMM, extended to dequantised Q4_K/Q8_0
 *    weights (dequant in-kernel), plus a tensor-core mma.sync version.
 *  - Attention: fused GQA kernel with a paged/growing KV cache.
 *    A naive QK^T + softmax + PV in separate launches works first
 *    and is slow; the fused version is a separate kernel.
 *  - RoPE / RMSNorm / SiLU: small elementwise kernels (easy, still TODO).
 *  - Sampler: argmax is implemented in transformer.c (CPU, trivial);
 *    top-p / temperature sampling is TODO.
 *  - Tokenizer: BPE, from GGUF tokenizer metadata. TODO entirely.
 *    Without it you cannot feed text in or decode tokens out.
 *
 * Flash gap (read this before claiming anything about a decider):
 *  Flash is a Qwen3.5-4B-based typed decider with a custom readout
 *  head. It does NOT emit free text and does NOT use a plain lm_head
 *  sampler. A working Qwen3 forward pass would give you logits for
 *  a chat model; it would NOT give you Flash's choice / score /
 *  embeddings outputs. The readout head, the pooling-last
 *  embeddings path, and the typed-answer decoding are a separate
 *  design + implementation, on top of the transformer below.
 */
#ifndef DRIVER_ONLY_TRANSFORMER_H
#define DRIVER_ONLY_TRANSFORMER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int dim;         /* model width */
    int hidden_dim;  /* MLP intermediate */
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int max_seq_len;
    float rms_eps;
    float rope_theta;
} ModelConfig;

/* Device pointers (CUdeviceptr values, stored as uint64_t so this
 * header compiles without <cuda.h>). Host code must cast them. */
typedef struct {
    uint64_t ptr;    /* device address of the weight tensor */
    uint64_t n_elems;
    uint32_t ggml_type;
} DeviceTensor;

typedef struct {
    ModelConfig cfg;
    /* Per-layer weights, indexed [layer]: q/k/v/o proj, gate/up/down,
     * input/post norms, q_norm/k_norm. Allocated on device at load. */
    DeviceTensor *layers; /* n_layers entries x 11 tensors — layout TODO */
    DeviceTensor final_norm;
    DeviceTensor embed;   /* tied with lm_head in Qwen3 */
    uint64_t kv_k;        /* device KV cache, K */
    uint64_t kv_v;        /* device KV cache, V */
    int kv_len;           /* tokens currently in the cache */
} Transformer;

/* Load weights from a parsed GGUF file into VRAM. TODO: returns -1. */
int transformer_load(Transformer *t, const char *gguf_path);

/* One forward step: run `n_tokens` tokens starting at cache position
 * `start_pos`, return logits for the last token in `logits_out`
 * (host float array, vocab_size entries). TODO: returns -1. */
int transformer_forward(Transformer *t, const int *tokens, int n_tokens,
                        int start_pos, float *logits_out);

/* Free device memory. TODO. */
void transformer_free(Transformer *t);

/* Sampler helpers. argmax is implemented (CPU, transformer.c). */
int sampler_argmax(const float *logits, int vocab_size);
/* TODO: temperature + top-p sampling. Stub: returns -1. */
int sampler_top_p(const float *logits, int vocab_size,
                  float temp, float topp, uint64_t *rng_state);

#ifdef __cplusplus
}
#endif
#endif /* DRIVER_ONLY_TRANSFORMER_H */
