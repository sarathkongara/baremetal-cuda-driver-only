/*
 * gguf.h — Stage 3 SKELETON ONLY (NOT DONE).
 *
 * GGUF header / metadata / tensor-info parser in C.
 * The parser in gguf.c is real code for the container format
 * (header, metadata KV pairs, tensor infos) — it reads a file and
 * lists what is in it. It does NOT load weights onto the GPU,
 * does NOT dequantise, and does NOT run a model.
 *
 * What is still missing (months of work, see README.md):
 *  - weight loading into VRAM (cuMemAlloc + chunked HtoD, alignment)
 *  - Q4_K / Q6_K / Q8_0 dequantisation kernels (see dequant.h)
 *  - the transformer itself (see transformer.h)
 *  - tokenizer (BPE from GGUF metadata / tokenizer.json)
 *  - Flash: Flash is a Qwen3.5-4B-based typed decider with a custom
 *    readout head. Even a working Qwen3-4B forward pass would NOT
 *    be Flash — the readout / embeddings / pooling path is a
 *    separate, unbuilt piece. Do not claim otherwise.
 */
#ifndef DRIVER_ONLY_GGUF_H
#define DRIVER_ONLY_GGUF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GGML type ids, as in llama.cpp ggml.h.
 * VERIFY against the ggml version you build against before trusting
 * these for a real loader — ids have been stable, but do not hard-code
 * them into a production loader without that check. */
typedef enum {
    GGML_TYPE_F32   = 0,
    GGML_TYPE_F16   = 1,
    GGML_TYPE_Q4_0  = 2,
    GGML_TYPE_Q4_1  = 3,
    GGML_TYPE_Q5_0  = 6,
    GGML_TYPE_Q5_1  = 7,
    GGML_TYPE_Q8_0  = 8,
    GGML_TYPE_Q2_K  = 10,
    GGML_TYPE_Q3_K  = 11,
    GGML_TYPE_Q4_K  = 12,
    GGML_TYPE_Q5_K  = 13,
    GGML_TYPE_Q6_K  = 14,
    GGML_TYPE_Q8_K  = 15,
    GGML_TYPE_BF16  = 30
} GgmlType;

/* One metadata KV pair. Only the types a loader needs first are
 * represented; the parser stores the raw value offset for the rest. */
typedef struct {
    char     key[128];
    uint32_t value_type; /* GGUF metadata value type (see gguf.c) */
    uint64_t value_off;  /* file offset of the value, for lazy reading */
} GgufMetadata;

/* One tensor entry from the GGUF tensor-info table. */
typedef struct {
    char     name[256];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;       /* GgmlType */
    uint64_t offset;     /* offset into the weight data section */
    uint64_t n_elems;
    uint64_t n_bytes;    /* bytes in the file for this tensor */
} GgufTensorInfo;

typedef struct {
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_count;
    uint64_t alignment;  /* default 32 if absent */
    GgufMetadata  *metadata;  /* metadata_count entries, or NULL */
    GgufTensorInfo *tensors;  /* tensor_count entries, or NULL */
    uint64_t data_off;        /* file offset where weight data starts */
} GgufFile;

/* Parse header + metadata + tensor infos. Returns 0 on success,
 * -1 on I/O or format error (message printed to stderr).
 * Caller frees with gguf_free(). Weights are NOT read. */
int  gguf_parse(const char *path, GgufFile *out);
void gguf_free(GgufFile *f);
void gguf_print_summary(const GgufFile *f);
/* Block size (elements) for a quantised type, or 0 if unknown. */
size_t gguf_block_size(uint32_t type);
/* Bytes per block for a quantised type, or 0 if unknown. */
size_t gguf_type_size(uint32_t type);

#ifdef __cplusplus
}
#endif
#endif /* DRIVER_ONLY_GGUF_H */
