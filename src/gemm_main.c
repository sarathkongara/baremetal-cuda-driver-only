/*
 * gemm_main.c — Stage 2 host: tiled FP16 GEMM timing + correctness.
 *
 * Plain C, compiled with gcc, using ONLY the CUDA Driver API
 * (<cuda.h>, link -lcuda). No cudart, no cuBLAS, no llama.cpp.
 *
 * The kernel lives in gemm_fp16.cu and is compiled offline to a
 * cubin; this host loads it with cuModuleLoad and launches it with
 * cuLaunchKernel — exactly like Stage 1. This matters: the earlier
 * draft used nvcc triple-chevron launches, which need cudart and
 * would have contradicted the driver-only claim. That draft was
 * deleted, not shipped.
 *
 * Host __half data is stored as uint16_t bit patterns, converted
 * with fp16_util.h (plain C, no cuda_fp16.h needed on the host).
 *
 * Usage:
 *   ./build/gemm build/gemm_fp16.cubin [M] [N] [K] [repeats]
 *   default: 1024 1024 1024 20
 *
 * Correctness: CPU reference in float, compared in float after
 * converting the __half result back. Tolerance is loose (2e-2
 * absolute / relative) because FP16 accumulation is inexact;
 * a correct kernel lands well inside it, a wrong tiling does not.
 *
 * Timing: CUDA events (cuEventRecord / cuEventElapsedTime), driver
 * API only. Reports ms per GEMM and derived TFLOPS (2*M*N*K flops).
 * This is a CUDA-core FP16 kernel — see gemm_fp16.cu — so expect
 * far below the card's tensor-core peak. That is the point of the
 * measurement: it is a baseline, not a claim.
 *
 * NOT compiled or run on a GPU in this workspace (no nvcc / GPU here).
 */
#include <cuda.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fp16_util.h"

#define CHECK_CU(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char *msg = "unknown CUDA error"; \
        cuGetErrorString(_r, &msg); \
        fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", \
                __FILE__, __LINE__, msg, (int)_r); \
        goto cleanup; \
    } \
} while (0)

static int parse_pos_int(const char *s, int *out)
{
    if (!s || *s == '\0')
        return -1;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || v <= 0 || v > INT_MAX)
        return -1;
    *out = (int)v;
    return 0;
}

static float randf(void)
{
    return ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
}

int main(int argc, char **argv)
{
    const char *module_path = (argc > 1) ? argv[1] : "build/gemm_fp16.cubin";
    int M = 1024, N = 1024, K = 1024, repeats = 20;
    if ((argc > 2 && parse_pos_int(argv[2], &M) != 0) ||
        (argc > 3 && parse_pos_int(argv[3], &N) != 0) ||
        (argc > 4 && parse_pos_int(argv[4], &K) != 0) ||
        (argc > 5 && parse_pos_int(argv[5], &repeats) != 0)) {
        fprintf(stderr, "usage: %s [module.cubin] [M] [N] [K] [repeats]\n", argv[0]);
        return 1;
    }
    srand(42);

    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUevent start = NULL, stop = NULL;
    CUdeviceptr dA = 0, dB = 0, dC = 0;
    uint16_t *hA = NULL, *hB = NULL, *hC = NULL;
    float *hC_ref = NULL, *fA = NULL, *fB = NULL;
    int ret = 1;

    CHECK_CU(cuInit(0));
    int device_count = 0;
    CHECK_CU(cuDeviceGetCount(&device_count));
    if (device_count == 0) {
        fprintf(stderr, "no CUDA-capable device found\n");
        goto cleanup;
    }
    CUdevice dev;
    CHECK_CU(cuDeviceGet(&dev, 0));
    char name[256];
    CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));
    printf("device: %s\n", name);

    /* CUDA 13: cuCtxCreate is v4 — see driver_only.c for the note. */
    CUctxCreateParams ctx_params;
    memset(&ctx_params, 0, sizeof(ctx_params));
    CHECK_CU(cuCtxCreate(&ctx, &ctx_params, 0, dev));

    CHECK_CU(cuModuleLoad(&mod, module_path));
    CUfunction func;
    CHECK_CU(cuModuleGetFunction(&func, mod, "gemm_fp16_tiled"));
    printf("loaded module %s, function gemm_fp16_tiled\n", module_path);

    size_t nA = (size_t)M * (size_t)K;
    size_t nB = (size_t)K * (size_t)N;
    size_t nC = (size_t)M * (size_t)N;
    hA = malloc(nA * sizeof(uint16_t));
    hB = malloc(nB * sizeof(uint16_t));
    hC = malloc(nC * sizeof(uint16_t));
    hC_ref = malloc(nC * sizeof(float));
    fA = malloc(nA * sizeof(float));
    fB = malloc(nB * sizeof(float));
    if (!hA || !hB || !hC || !hC_ref || !fA || !fB) {
        fprintf(stderr, "host malloc failed\n");
        goto cleanup;
    }
    for (size_t i = 0; i < nA; i++)
        hA[i] = fp16_float_to_half(randf() * 0.5f);
    for (size_t i = 0; i < nB; i++)
        hB[i] = fp16_float_to_half(randf() * 0.5f);

    CHECK_CU(cuMemAlloc(&dA, nA * sizeof(uint16_t)));
    CHECK_CU(cuMemAlloc(&dB, nB * sizeof(uint16_t)));
    CHECK_CU(cuMemAlloc(&dC, nC * sizeof(uint16_t)));
    CHECK_CU(cuMemcpyHtoD(dA, hA, nA * sizeof(uint16_t)));
    CHECK_CU(cuMemcpyHtoD(dB, hB, nB * sizeof(uint16_t)));

    /* Launch config: one 16x8 block per 64x64 tile of C. */
    unsigned int grid_x = (unsigned int)(((size_t)N + 63u) / 64u);
    unsigned int grid_y = (unsigned int)(((size_t)M + 63u) / 64u);
    void *args[] = { &dA, &dB, &dC, &M, &N, &K };

    /* Correctness run. */
    CHECK_CU(cuLaunchKernel(func, grid_x, grid_y, 1, 16, 8, 1,
                            0, (CUstream)0, args, NULL));
    CHECK_CU(cuCtxSynchronize());
    CHECK_CU(cuMemcpyDtoH(hC, dC, nC * sizeof(uint16_t)));

    /* CPU reference, in float, from the same __half inputs (pre-converted
     * and loop-ordered m -> n0 -> k -> n for cache locality). */
    for (size_t i = 0; i < nA; i++)
        fA[i] = fp16_half_to_float(hA[i]);
    for (size_t i = 0; i < nB; i++)
        fB[i] = fp16_half_to_float(hB[i]);
    memset(hC_ref, 0, nC * sizeof(float));
    const int NB = 512;
    for (int m = 0; m < M; m++) {
        float *c_row = hC_ref + (size_t)m * (size_t)N;
        const float *a_row = fA + (size_t)m * (size_t)K;
        for (int n0 = 0; n0 < N; n0 += NB) {
            int n_end = (n0 + NB < N) ? (n0 + NB) : N;
            for (int k = 0; k < K; k++) {
                float a_mk = a_row[k];
                const float *b_row = fB + (size_t)k * (size_t)N;
                for (int n = n0; n < n_end; n++)
                    c_row[n] += a_mk * b_row[n];
            }
        }
    }

    size_t errors = 0;
    double max_rel = 0.0;
    for (size_t i = 0; i < nC; i++) {
        double got = fp16_half_to_float(hC[i]);
        double ref = hC_ref[i];
        double denom = fabs(ref) > 1.0 ? fabs(ref) : 1.0;
        double rel = fabs(got - ref) / denom;
        if (rel > max_rel)
            max_rel = rel;
        if (!isfinite(got) || !isfinite(ref) || rel > 2e-2) {
            if (errors < 5)
                fprintf(stderr, "mismatch i=%zu: got %f ref %f\n", i, got, ref);
            errors++;
        }
    }
    printf("GEMM %dx%dx%d: %s (errors=%zu, max_rel_err=%g)\n",
           M, N, K, errors == 0 ? "PASS" : "FAIL", errors, max_rel);
    if (errors != 0)
        goto cleanup;

    /* Warm up clocks/caches right before timed loop. */
    for (int w = 0; w < 3; w++)
        CHECK_CU(cuLaunchKernel(func, grid_x, grid_y, 1, 16, 8, 1,
                                0, (CUstream)0, args, NULL));
    CHECK_CU(cuCtxSynchronize());

    /* Timing loop, CUDA events, driver API only. */
    CHECK_CU(cuEventCreate(&start, 0));
    CHECK_CU(cuEventCreate(&stop, 0));
    CHECK_CU(cuEventRecord(start, (CUstream)0));
    for (int r = 0; r < repeats; r++)
        CHECK_CU(cuLaunchKernel(func, grid_x, grid_y, 1, 16, 8, 1,
                                0, (CUstream)0, args, NULL));
    CHECK_CU(cuEventRecord(stop, (CUstream)0));
    CHECK_CU(cuEventSynchronize(stop));
    float ms_total = 0.0f;
    CHECK_CU(cuEventElapsedTime(&ms_total, start, stop));
    double ms_per = (double)ms_total / repeats;
    double tflops = (2.0 * (double)M * N * K) / (ms_per * 1e-3) / 1e12;
    printf("timing: %.3f ms / GEMM over %d runs, %.3f TFLOPS "
           "(CUDA-core FP16, NOT tensor-core)\n",
           ms_per, repeats, tflops);

    ret = 0;

cleanup:
    if (start) cuEventDestroy(start);
    if (stop)  cuEventDestroy(stop);
    if (dA)    cuMemFree(dA);
    if (dB)    cuMemFree(dB);
    if (dC)    cuMemFree(dC);
    free(hA);
    free(hB);
    free(hC);
    free(hC_ref);
    free(fA);
    free(fB);
    if (mod) cuModuleUnload(mod);
    if (ctx) cuCtxDestroy(ctx);
    return ret;
}
