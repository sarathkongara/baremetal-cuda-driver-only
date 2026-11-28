/*
 * vec_add.cu — Stage 1 device kernel.
 *
 * Compiled OFFLINE with nvcc to a cubin; the host program loads it
 * with cuModuleLoad, it is never linked into the host binary.
 *
 *   nvcc -arch=sm_89 -O3 -cubin src/vec_add.cu -o build/vec_add.cubin
 *
 * Kernel name must stay "vecAdd": driver_only.c looks it up with
 * cuModuleGetFunction(&func, mod, "vecAdd").
 *
 * Uses 128-bit vectorized float4 loads/stores when a, b, and c are all
 * 16-byte aligned, with a scalar grid-stride tail/fallback.
 */
#include <stdint.h>

extern "C" __global__ void vecAdd(const float * __restrict__ a,
                                  const float * __restrict__ b,
                                  float * __restrict__ c,
                                  int n)
{
    if (n <= 0)
        return;

    const size_t n_elem = (size_t)n;
    const size_t tid    = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;

    if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & 15u) == 0u) {
        const size_t n4 = n_elem >> 2;
        const float4 *a4 = reinterpret_cast<const float4 *>(a);
        const float4 *b4 = reinterpret_cast<const float4 *>(b);
        float4 *c4       = reinterpret_cast<float4 *>(c);

        for (size_t i = tid; i < n4; i += stride) {
            float4 va = a4[i];
            float4 vb = b4[i];
            c4[i] = make_float4(va.x + vb.x, va.y + vb.y,
                                va.z + vb.z, va.w + vb.w);
        }
        for (size_t i = (n4 << 2) + tid; i < n_elem; i += stride)
            c[i] = a[i] + b[i];
    } else {
        for (size_t i = tid; i < n_elem; i += stride)
            c[i] = a[i] + b[i];
    }
}
