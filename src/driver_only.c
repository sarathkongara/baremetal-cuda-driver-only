/*
 * driver_only.c — Stage 1: driver-only CUDA program, no llama.cpp.
 *
 * Uses ONLY the CUDA Driver API (<cuda.h>, link -lcuda).
 * No cudart (no cudaMalloc / cudaMemcpy / cudaFree), no cuBLAS,
 * no llama.cpp, no Docker, no Python.
 *
 * What it does:
 *   1. cuInit, cuDeviceGetCount / cuDeviceGet
 *   2. Prints device name, compute capability, total memory
 *   3. cuCtxCreate
 *   4. cuModuleLoad a .cubin/.ptx, cuModuleGetFunction
 *   5. cuMemAlloc / cuMemcpyHtoD / cuLaunchKernel / cuCtxSynchronize
 *      / cuMemcpyDtoH, and verifies the result on the CPU.
 *
 * Build (needs nvcc + CUDA toolkit on a glibc Linux host, driver 595):
 *   make driver_only vec_add.cubin
 * Run (on Scissors, after a separate user go-ahead to boot it):
 *   ./build/driver_only build/vec_add.cubin [N]
 *
 * This file has NOT been compiled or run on a GPU in this workspace:
 * this VM has no nvcc, no cuda.h and no GPU. See README.md.
 */
#include <cuda.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void fill_vec(float *v, size_t n, float base)
{
    for (size_t i = 0; i < n; i++)
        v[i] = base + (float)(i % 97) * 0.25f;
}

int main(int argc, char **argv)
{
    const char *module_path = (argc > 1) ? argv[1] : "build/vec_add.cubin";
    int n_arg = 1 << 20;
    if (argc > 2 && parse_pos_int(argv[2], &n_arg) != 0) {
        fprintf(stderr, "usage: %s [module.cubin] [N]\n", argv[0]);
        return 1;
    }
    size_t n = (size_t)n_arg;

    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
    float *h_a = NULL, *h_b = NULL, *h_c = NULL;
    int ret = 1;

    /* --- 1. Initialise the driver, pick a device ---------------------- */
    CHECK_CU(cuInit(0));

    int device_count = 0;
    CHECK_CU(cuDeviceGetCount(&device_count));
    if (device_count == 0) {
        fprintf(stderr, "no CUDA-capable device found\n");
        goto cleanup;
    }
    printf("CUDA devices: %d\n", device_count);

    CUdevice dev;
    CHECK_CU(cuDeviceGet(&dev, 0));

    char name[256];
    CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));

    int cc_major = 0, cc_minor = 0;
    CHECK_CU(cuDeviceGetAttribute(&cc_major,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CHECK_CU(cuDeviceGetAttribute(&cc_minor,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));

    size_t total_mem = 0;
    CHECK_CU(cuDeviceTotalMem(&total_mem, dev));

    printf("device 0: %s\n", name);
    printf("compute capability: %d.%d  (expect 8.9 / sm_89 on RTX 4070 SUPER)\n",
           cc_major, cc_minor);
    printf("total memory: %zu bytes (%.2f GiB)\n",
           total_mem, (double)total_mem / (1024.0 * 1024.0 * 1024.0));

    /* --- 2. Create a context ------------------------------------------
     * CUDA 13 changed cuCtxCreate to v4:
     *   cuCtxCreate(&ctx, &params, flags, dev)
     * with CUctxCreateParams {execAffinityParams, numExecAffinityParams,
     * cigParams} — all zero/NULL for a plain context. The old 3-arg
     * form does not compile against CUDA 13 / driver 595. */
    CUctxCreateParams ctx_params;
    memset(&ctx_params, 0, sizeof(ctx_params));
    CHECK_CU(cuCtxCreate(&ctx, &ctx_params, 0, dev));

    /* --- 3. Load the module, get the kernel --------------------------- */
    CHECK_CU(cuModuleLoad(&mod, module_path));
    CUfunction func;
    CHECK_CU(cuModuleGetFunction(&func, mod, "vecAdd"));
    printf("loaded module %s, function vecAdd\n", module_path);

    /* --- 4. Allocate, copy in, launch, copy out ----------------------- */
    h_a = malloc(n * sizeof(float));
    h_b = malloc(n * sizeof(float));
    h_c = malloc(n * sizeof(float));
    if (!h_a || !h_b || !h_c) {
        fprintf(stderr, "host malloc failed\n");
        goto cleanup;
    }
    fill_vec(h_a, n, 1.0f);
    fill_vec(h_b, n, 2.0f);

    CHECK_CU(cuMemAlloc(&d_a, n * sizeof(float)));
    CHECK_CU(cuMemAlloc(&d_b, n * sizeof(float)));
    CHECK_CU(cuMemAlloc(&d_c, n * sizeof(float)));
    CHECK_CU(cuMemcpyHtoD(d_a, h_a, n * sizeof(float)));
    CHECK_CU(cuMemcpyHtoD(d_b, h_b, n * sizeof(float)));

    unsigned int block = 256u;
    size_t n_vec = (n + 3u) / 4u;
    unsigned int grid = (unsigned int)((n_vec + (size_t)block - 1u) / (size_t)block);
    if (grid == 0u)
        grid = 1u;

    void *args[] = { &d_a, &d_b, &d_c, &n_arg };
    CHECK_CU(cuLaunchKernel(func, grid, 1, 1, block, 1, 1,
                            0, (CUstream)0, args, NULL));
    CHECK_CU(cuCtxSynchronize());
    CHECK_CU(cuMemcpyDtoH(h_c, d_c, n * sizeof(float)));

    /* --- 5. Verify on the CPU ------------------------------------------ */
    size_t errors = 0;
    double max_abs_err = 0.0;
    for (size_t i = 0; i < n; i++) {
        float expect = h_a[i] + h_b[i];
        double err = fabs((double)h_c[i] - (double)expect);
        if (err > max_abs_err)
            max_abs_err = err;
        if (!isfinite(h_c[i]) || !isfinite(expect) || err > 1e-5) {
            if (errors < 5)
                fprintf(stderr, "mismatch i=%zu: got %f expected %f\n",
                        i, h_c[i], expect);
            errors++;
        }
    }
    printf("vecAdd N=%zu grid=%u block=%u: %s (errors=%zu, max_abs_err=%g)\n",
           n, grid, block, errors == 0 ? "PASS" : "FAIL", errors, max_abs_err);

    ret = (errors == 0) ? 0 : 1;

cleanup:
    if (d_a) cuMemFree(d_a);
    if (d_b) cuMemFree(d_b);
    if (d_c) cuMemFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    if (mod) cuModuleUnload(mod);
    if (ctx) cuCtxDestroy(ctx);
    return ret;
}
