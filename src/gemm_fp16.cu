/*
 * gemm_fp16.cu — Stage 2 device kernel: tiled FP16 GEMM, no cuBLAS.
 *
 *   C[M x N] = A[M x K] * B[K x N], all __half, row-major.
 *
 * This is a CORRECT, register-blocked CUDA-core FP16 GEMM, clearly
 * labelled as such. It is NOT a tensor-core kernel: it uses ordinary
 * FP32 FMA arithmetic (FP16 inputs converted to float in shared memory
 * and accumulated in float) and 2D shared-memory/register tiling.
 * Do NOT quote tensor-core performance for it.
 *
 * Tiling: one 16x8 thread block (128 threads) computes one 64x64 tile
 * of C; each thread computes an 8x4 sub-tile in registers, looping over
 * K in BK=16 chunks.
 * Double-buffered FP32 shared memory:
 *   As: 2 x 16 x 64 floats (transposed to [stage][k][m] for float4 LDS)
 *   Bs: 2 x 16 x 64 floats ([stage][k][n] for float4 LDS)
 *   Total shared memory: 16 KiB per block, 1 __syncthreads() per K-tile.
 *
 * TODO (follow-up, not done): warp-level tensor-core version using
 *   mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
 * That needs fragment loading (ldmatrix), per-warp tile ownership
 * (each warp computes a 16x8 fragment, not one element/sub-tile per
 * thread), and accumulator fragments in registers. Do not bolt
 * mma.sync onto this CUDA-core layout — it is a different kernel shape.
 *
 * Compiled OFFLINE with nvcc to a cubin; the host (gemm_main.c,
 * plain C, gcc) loads it with cuModuleLoad and launches it with
 * cuLaunchKernel, exactly like vecAdd in Stage 1.
 *
 *   nvcc -arch=sm_89 -O3 -cubin src/gemm_fp16.cu -o build/gemm_fp16.cubin
 */
#include <cuda_fp16.h>
#include <stdint.h>

#define BM 64
#define BN 64
#define BK 16
#define TM 8
#define TN 4

struct __align__(8) Half4 {
    __half2 a;
    __half2 b;
};

struct __align__(16) Half8 {
    __half2 a;
    __half2 b;
    __half2 c;
    __half2 d;
};

union SharedTile {
    float  f[2][BK][BM];       /* BM == BN == 64 */
    float4 v[2][BK][BM / 4];   /* guarantees 16-byte alignment */
};

static __device__ __forceinline__ Half8 load_a_tile(
    const __half * __restrict__ A, int M, int K,
    int g_row, int g_col, bool vec_ok)
{
    if (vec_ok && g_row < M && g_col + 7 < K)
        return *reinterpret_cast<const Half8 *>(
            A + (size_t)g_row * (size_t)K + (size_t)g_col);

    __half vals[8];
    const __half zero = __float2half(0.0f);
    if (g_row < M) {
        const __half *row_ptr = A + (size_t)g_row * (size_t)K;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            vals[i] = (g_col + i < K) ? row_ptr[g_col + i] : zero;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++)
            vals[i] = zero;
    }
    Half8 res;
    res.a = __halves2half2(vals[0], vals[1]);
    res.b = __halves2half2(vals[2], vals[3]);
    res.c = __halves2half2(vals[4], vals[5]);
    res.d = __halves2half2(vals[6], vals[7]);
    return res;
}

static __device__ __forceinline__ Half4 load_b_tile(
    const __half * __restrict__ B, int K, int N,
    int g_row, int g_col, bool vec_ok)
{
    if (vec_ok && g_row < K && g_col + 3 < N)
        return *reinterpret_cast<const Half4 *>(
            B + (size_t)g_row * (size_t)N + (size_t)g_col);

    __half vals[4];
    const __half zero = __float2half(0.0f);
    if (g_row < K) {
        const __half *row_ptr = B + (size_t)g_row * (size_t)N;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            vals[i] = (g_col + i < N) ? row_ptr[g_col + i] : zero;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            vals[i] = zero;
    }
    Half4 res;
    res.a = __halves2half2(vals[0], vals[1]);
    res.b = __halves2half2(vals[2], vals[3]);
    return res;
}

static __device__ __forceinline__ void store_a_shared(
    SharedTile &As, int stage, int a_row, int a_col, Half8 a_raw)
{
    float2 f0 = __half22float2(a_raw.a);
    float2 f1 = __half22float2(a_raw.b);
    float2 f2 = __half22float2(a_raw.c);
    float2 f3 = __half22float2(a_raw.d);
    As.f[stage][a_col + 0][a_row] = f0.x;
    As.f[stage][a_col + 1][a_row] = f0.y;
    As.f[stage][a_col + 2][a_row] = f1.x;
    As.f[stage][a_col + 3][a_row] = f1.y;
    As.f[stage][a_col + 4][a_row] = f2.x;
    As.f[stage][a_col + 5][a_row] = f2.y;
    As.f[stage][a_col + 6][a_row] = f3.x;
    As.f[stage][a_col + 7][a_row] = f3.y;
}

static __device__ __forceinline__ void store_b_shared(
    SharedTile &Bs, int stage, int b_row, int b_col_vec, Half4 b_raw)
{
    float2 f0 = __half22float2(b_raw.a);
    float2 f1 = __half22float2(b_raw.b);
    Bs.v[stage][b_row][b_col_vec] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

extern "C" __global__ __launch_bounds__(128, 4)
void gemm_fp16_tiled(const __half * __restrict__ A,
                     const __half * __restrict__ B,
                     __half * __restrict__ C,
                     int M, int N, int K)
{
    if (M <= 0 || N <= 0)
        return;

    __shared__ SharedTile As;
    __shared__ SharedTile Bs;

    const int tx  = (int)threadIdx.x; /* 0..15 */
    const int ty  = (int)threadIdx.y; /* 0..7  */
    const int tid = ty * 16 + tx;     /* 0..127 */

    const int block_row = (int)blockIdx.y * BM;
    const int block_col = (int)blockIdx.x * BN;

    /* Staging indices: A is 64x16 (128x Half8), B is 16x64 (256x Half4). */
    const int a_row     = tid >> 1;         /* 0..63 */
    const int a_col     = (tid & 1) << 3;   /* 0 or 8 */
    const int b_row0    = tid >> 4;         /* 0..7 */
    const int b_row1    = b_row0 + 8;       /* 8..15 */
    const int b_col_vec = tid & 15;         /* 0..15 */
    const int b_col     = b_col_vec << 2;   /* 0, 4, ..., 60 */

    const bool a_vec_ok = (((uintptr_t)A & 15u) == 0u) && ((K & 7) == 0);
    const bool b_vec_ok = (((uintptr_t)B & 7u) == 0u)  && ((N & 3) == 0);
    const bool c_vec_ok = (((uintptr_t)C & 7u) == 0u)  && ((N & 3) == 0);

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j++)
            acc[i][j] = 0.0f;
    }

    if (K > 0) {
        /* Prologue: stage tile tk = 0 into buffer 0. */
        Half8 a_raw  = load_a_tile(A, M, K, block_row + a_row, a_col, a_vec_ok);
        Half4 b_raw0 = load_b_tile(B, K, N, b_row0, block_col + b_col, b_vec_ok);
        Half4 b_raw1 = load_b_tile(B, K, N, b_row1, block_col + b_col, b_vec_ok);
        store_a_shared(As, 0, a_row, a_col, a_raw);
        store_b_shared(Bs, 0, b_row0, b_col_vec, b_raw0);
        store_b_shared(Bs, 0, b_row1, b_col_vec, b_raw1);
        __syncthreads();

        int stage = 0;
        for (int tk = 0; tk < K; tk += BK) {
            const int next_tk = tk + BK;
            Half8 a_next;
            Half4 b_next0, b_next1;
            if (next_tk < K) {
                a_next  = load_a_tile(A, M, K, block_row + a_row, next_tk + a_col, a_vec_ok);
                b_next0 = load_b_tile(B, K, N, next_tk + b_row0, block_col + b_col, b_vec_ok);
                b_next1 = load_b_tile(B, K, N, next_tk + b_row1, block_col + b_col, b_vec_ok);
            }

            #pragma unroll
            for (int k = 0; k < BK; k++) {
                float4 a0 = As.v[stage][k][ty * 2];
                float4 a1 = As.v[stage][k][ty * 2 + 1];
                float4 b0 = Bs.v[stage][k][tx];
                float a_reg[TM] = { a0.x, a0.y, a0.z, a0.w,
                                    a1.x, a1.y, a1.z, a1.w };
                #pragma unroll
                for (int i = 0; i < TM; i++) {
                    acc[i][0] = fmaf(a_reg[i], b0.x, acc[i][0]);
                    acc[i][1] = fmaf(a_reg[i], b0.y, acc[i][1]);
                    acc[i][2] = fmaf(a_reg[i], b0.z, acc[i][2]);
                    acc[i][3] = fmaf(a_reg[i], b0.w, acc[i][3]);
                }
            }

            if (next_tk < K) {
                const int next_stage = stage ^ 1;
                store_a_shared(As, next_stage, a_row, a_col, a_next);
                store_b_shared(Bs, next_stage, b_row0, b_col_vec, b_next0);
                store_b_shared(Bs, next_stage, b_row1, b_col_vec, b_next1);
                stage = next_stage;
                __syncthreads();
            }
        }
    }

    const int c_row0 = block_row + ty * TM;
    const int c_col0 = block_col + tx * TN;
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        const int r = c_row0 + i;
        if (r >= M)
            break;
        if (c_vec_ok && c_col0 + 3 < N) {
            Half4 out;
            out.a = __float22half2_rn(make_float2(acc[i][0], acc[i][1]));
            out.b = __float22half2_rn(make_float2(acc[i][2], acc[i][3]));
            *reinterpret_cast<Half4 *>(
                C + (size_t)r * (size_t)N + (size_t)c_col0) = out;
        } else {
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                const int c = c_col0 + j;
                if (c < N)
                    C[(size_t)r * (size_t)N + (size_t)c] = __float2half(acc[i][j]);
            }
        }
    }
}
