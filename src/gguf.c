#define _POSIX_C_SOURCE 200809L
/*
 * gguf.c — Stage 3 SKELETON: GGUF container parser (header/metadata/
 * tensor infos only). Real code, plain C, no CUDA needed.
 *
 * GGUF format (v2/v3), as documented in the GGUF spec / llama.cpp:
 *   uint32 magic "GGUF" (0x46554747)
 *   uint32 version (2 or 3)
 *   uint64 tensor_count
 *   uint64 metadata_kv_count
 *   then metadata KV pairs, then tensor infos, then (aligned) weight data.
 *
 * Metadata value types (v3): 0=UINT8, 1=INT8, 2=UINT16, 3=INT16,
 * 4=UINT32, 5=INT32, 6=FLOAT32, 7=BOOL, 8=STRING, 9=ARRAY, 10=UINT64,
 * 11=INT64, 12=FLOAT64.
 * Strings are uint64 length + bytes, no NUL. Arrays are uint32 elem
 * type + uint64 count + elements.
 *
 * This parser reads the whole header section and prints a summary.
 * It does NOT read weight data. Use it as:
 *   gcc -O3 -Wall -Wextra -DGGUF_DUMP_MAIN src/gguf.c -o build/gguf_dump
 *   ./build/gguf_dump model.gguf
 *
 * Careful: tensor `offset` is relative to the data section start,
 * not to the file start. data_off is the aligned file offset of
 * that section (alignment from general.alignment, default 32).
 */
#include "gguf.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */
#define GGUF_IO_BUF_SIZE 65536u
#define GGUF_MAX_ARRAY_DEPTH 16

typedef struct {
    FILE    *f;
    uint64_t pos;
    uint64_t size;
} GgufReader;

static int reader_read(GgufReader *r, void *dst, size_t n)
{
    if (n > r->size - r->pos)
        return -1;
    if (n == 0)
        return 0;
    if (fread(dst, 1, n, r->f) != n)
        return -1;
    r->pos += n;
    return 0;
}

static int reader_skip(GgufReader *r, uint64_t n)
{
    if (n > r->size - r->pos)
        return -1;
    if (n == 0)
        return 0;
    /* Drain small skips out of the 64 KiB stdio buffer to avoid lseek syscalls
     * across ~150k+ BPE vocabulary string entries. */
    if (n <= 4096u) {
        uint8_t scratch[256];
        uint64_t rem = n;
        while (rem > 0) {
            size_t chunk = (rem > sizeof(scratch)) ? sizeof(scratch) : (size_t)rem;
            if (fread(scratch, 1, chunk, r->f) != chunk)
                return -1;
            r->pos += chunk;
            rem -= chunk;
        }
        return 0;
    }
    uint64_t target = r->pos + n;
    if (target > (uint64_t)INT64_MAX)
        return -1;
    if (fseeko(r->f, (off_t)target, SEEK_SET) != 0)
        return -1;
    r->pos = target;
    return 0;
}

static int read_u32_r(GgufReader *r, uint32_t *out)
{
    return reader_read(r, out, sizeof(*out));
}

static int read_u64_r(GgufReader *r, uint64_t *out)
{
    return reader_read(r, out, sizeof(*out));
}

static size_t meta_scalar_size(uint32_t type)
{
    switch (type) {
    case 0: case 1: case 7: return 1;
    case 2: case 3:         return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default:                return 0;
    }
}

/* Skip one metadata value of the given type; returns 0 or -1. */
static int skip_value(GgufReader *r, uint32_t type, int depth)
{
    if (depth > GGUF_MAX_ARRAY_DEPTH) {
        fprintf(stderr, "gguf: array nesting too deep\n");
        return -1;
    }
    size_t ssize = meta_scalar_size(type);
    if (ssize != 0)
        return reader_skip(r, ssize);

    switch (type) {
    case 8: { /* STRING */
        uint64_t len = 0;
        if (read_u64_r(r, &len) != 0)
            return -1;
        return reader_skip(r, len);
    }
    case 9: { /* ARRAY */
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (read_u32_r(r, &elem_type) != 0 || read_u64_r(r, &count) != 0)
            return -1;
        size_t esize = meta_scalar_size(elem_type);
        if (esize != 0) {
            if (count > UINT64_MAX / esize)
                return -1;
            return reader_skip(r, count * esize);
        }
        for (uint64_t i = 0; i < count; i++) {
            if (skip_value(r, elem_type, depth + 1) != 0)
                return -1;
        }
        return 0;
    }
    default:
        fprintf(stderr, "gguf: unknown metadata value type %u\n", type);
        return -1;
    }
}

size_t gguf_block_size(uint32_t type)
{
    switch (type) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: return 1;
    case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0: return 32;
    case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_K: return 256;
    default: return 0;
    }
}

size_t gguf_type_size(uint32_t type)
{
    /* Bytes per block (not per element) for quantised types. */
    switch (type) {
    case GGML_TYPE_F32:  return 4;
    case GGML_TYPE_F16:  return 2;
    case GGML_TYPE_BF16: return 2;
    case GGML_TYPE_Q4_0: return 18;  /* 2 + 16 */
    case GGML_TYPE_Q4_1: return 20;  /* 2 + 2 + 16 */
    case GGML_TYPE_Q5_0: return 22;  /* 2 + 4 + 16 */
    case GGML_TYPE_Q5_1: return 24;  /* 2 + 2 + 4 + 16 */
    case GGML_TYPE_Q8_0: return 34;  /* 2 + 32 */
    case GGML_TYPE_Q2_K: return 84;
    case GGML_TYPE_Q3_K: return 110;
    case GGML_TYPE_Q4_K: return 144;
    case GGML_TYPE_Q5_K: return 176;
    case GGML_TYPE_Q6_K: return 210;
    case GGML_TYPE_Q8_K: return 292;
    default: return 0;
    }
}

int gguf_parse(const char *path, GgufFile *out)
{
    if (!path || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    out->alignment = 32;

    FILE *f = fopen(path, "rb");
    if (!f) {
        perror("gguf: fopen");
        return -1;
    }

    char *io_buf = malloc(GGUF_IO_BUF_SIZE);
    if (io_buf)
        setvbuf(f, io_buf, _IOFBF, GGUF_IO_BUF_SIZE);

    if (fseeko(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "gguf: fseeko failed\n");
        fclose(f);
        free(io_buf);
        return -1;
    }
    off_t fsz = ftello(f);
    if (fsz < 0 || fseeko(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "gguf: ftello failed\n");
        fclose(f);
        free(io_buf);
        return -1;
    }
    GgufReader r = { f, 0, (uint64_t)fsz };

    uint32_t magic = 0;
    if (read_u32_r(&r, &magic) != 0 || magic != GGUF_MAGIC) {
        fprintf(stderr, "gguf: bad magic 0x%08x (not a GGUF file)\n", magic);
        goto fail_quiet;
    }
    if (read_u32_r(&r, &out->version) != 0 || (out->version != 2 && out->version != 3)) {
        fprintf(stderr, "gguf: unsupported version %u (want 2 or 3)\n", out->version);
        goto fail_quiet;
    }
    if (read_u64_r(&r, &out->tensor_count) != 0 ||
        read_u64_r(&r, &out->metadata_count) != 0) {
        fprintf(stderr, "gguf: truncated header\n");
        goto fail_quiet;
    }
    if (out->metadata_count > r.size / 13u || out->tensor_count > r.size / 24u) {
        fprintf(stderr, "gguf: implausible header counts (corrupt file)\n");
        goto fail_quiet;
    }

    out->metadata = calloc(out->metadata_count ? out->metadata_count : 1,
                           sizeof(GgufMetadata));
    out->tensors = calloc(out->tensor_count ? out->tensor_count : 1,
                          sizeof(GgufTensorInfo));
    if (!out->metadata || !out->tensors) {
        fprintf(stderr, "gguf: malloc failed\n");
        goto fail_quiet;
    }

    /* Metadata KV pairs. */
    for (uint64_t i = 0; i < out->metadata_count; i++) {
        uint64_t klen = 0;
        if (read_u64_r(&r, &klen) != 0 || klen > r.size - r.pos) {
            fprintf(stderr, "gguf: bad metadata key at %llu\n",
                    (unsigned long long)i);
            goto fail;
        }
        size_t cap = sizeof(out->metadata[i].key) - 1u;
        size_t copy_len = (klen < cap) ? (size_t)klen : cap;
        bool key_truncated = (klen >= sizeof(out->metadata[i].key));
        if (reader_read(&r, out->metadata[i].key, copy_len) != 0)
            goto fail;
        out->metadata[i].key[copy_len] = '\0';
        if (klen > copy_len && reader_skip(&r, klen - copy_len) != 0)
            goto fail;

        uint32_t vtype = 0;
        if (read_u32_r(&r, &vtype) != 0)
            goto fail;
        out->metadata[i].value_type = vtype;
        out->metadata[i].value_off = r.pos;

        /* Capture general.alignment if present (uint32). */
        if (!key_truncated &&
            strcmp(out->metadata[i].key, "general.alignment") == 0 &&
            vtype == 4) {
            uint32_t al = 0;
            if (read_u32_r(&r, &al) != 0)
                goto fail;
            if (al == 0) {
                fprintf(stderr, "gguf: invalid general.alignment 0\n");
                goto fail;
            }
            out->alignment = al;
            continue;
        }
        if (skip_value(&r, vtype, 0) != 0)
            goto fail;
    }

    /* Tensor infos. */
    for (uint64_t i = 0; i < out->tensor_count; i++) {
        GgufTensorInfo *t = &out->tensors[i];
        uint64_t nlen = 0;
        if (read_u64_r(&r, &nlen) != 0 || nlen >= sizeof(t->name))
            goto fail;
        if (reader_read(&r, t->name, (size_t)nlen) != 0)
            goto fail;
        t->name[nlen] = '\0';

        uint32_t ndims = 0;
        if (read_u32_r(&r, &ndims) != 0 || ndims == 0 || ndims > 4)
            goto fail;
        t->n_dims = ndims;
        t->n_elems = 1;
        for (uint32_t d = 0; d < ndims; d++) {
            if (read_u64_r(&r, &t->dims[d]) != 0)
                goto fail;
            if (t->dims[d] != 0 && t->n_elems > UINT64_MAX / t->dims[d])
                goto fail;
            t->n_elems *= t->dims[d];
        }
        if (read_u32_r(&r, &t->type) != 0)
            goto fail;
        if (read_u64_r(&r, &t->offset) != 0)
            goto fail;

        size_t bs = gguf_block_size(t->type);
        size_t ts = gguf_type_size(t->type);
        if (bs == 0 || ts == 0) {
            fprintf(stderr, "gguf: tensor %s has unknown type %u\n",
                    t->name, t->type);
            goto fail;
        }
        if ((t->n_elems % bs) != 0 || (bs > 1 && (t->dims[0] % bs) != 0)) {
            fprintf(stderr, "gguf: tensor %s shape not divisible by block size %zu\n",
                    t->name, bs);
            goto fail;
        }
        uint64_t n_blocks = t->n_elems / bs;
        if (n_blocks > UINT64_MAX / ts)
            goto fail;
        t->n_bytes = n_blocks * ts;
    }

    /* Data section starts at the next alignment boundary. */
    {
        uint64_t al = out->alignment ? out->alignment : 32;
        if (r.pos > UINT64_MAX - (al - 1u))
            goto fail;
        out->data_off = ((r.pos + al - 1u) / al) * al;
    }
    fclose(f);
    free(io_buf);
    return 0;

fail:
    fprintf(stderr, "gguf: parse failed (truncated or malformed file)\n");
fail_quiet:
    fclose(f);
    free(io_buf);
    gguf_free(out);
    return -1;
}

void gguf_free(GgufFile *f)
{
    if (!f)
        return;
    free(f->metadata);
    free(f->tensors);
    f->metadata = NULL;
    f->tensors = NULL;
    f->metadata_count = 0;
    f->tensor_count = 0;
}

void gguf_print_summary(const GgufFile *f)
{
    if (!f)
        return;
    printf("GGUF version %u, tensors %llu, metadata %llu, alignment %llu, "
           "data at file offset %llu\n",
           f->version,
           (unsigned long long)f->tensor_count,
           (unsigned long long)f->metadata_count,
           (unsigned long long)f->alignment,
           (unsigned long long)f->data_off);
    for (uint64_t i = 0; i < f->metadata_count && i < 40; i++)
        printf("  meta: %s (type %u)\n", f->metadata[i].key, f->metadata[i].value_type);
    if (f->metadata_count > 40)
        printf("  meta: ... (%llu more)\n",
               (unsigned long long)(f->metadata_count - 40));
    uint64_t total = 0;
    for (uint64_t i = 0; i < f->tensor_count; i++) {
        const GgufTensorInfo *t = &f->tensors[i];
        printf("  tensor: %-48s type %2u dims", t->name, t->type);
        for (uint32_t d = 0; d < t->n_dims; d++)
            printf(" %llu", (unsigned long long)t->dims[d]);
        printf("  %llu bytes\n", (unsigned long long)t->n_bytes);
        total += t->n_bytes;
    }
    printf("total tensor bytes: %llu (%.2f GiB)\n",
           (unsigned long long)total,
           (double)total / (1024.0 * 1024.0 * 1024.0));
}

#ifdef GGUF_DUMP_MAIN
int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf\n", argv[0]);
        return 1;
    }
    GgufFile f;
    if (gguf_parse(argv[1], &f) != 0)
        return 1;
    gguf_print_summary(&f);
    gguf_free(&f);
    return 0;
}
#endif
