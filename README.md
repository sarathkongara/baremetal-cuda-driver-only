# Driver-only custom CUDA program — no llama.cpp

Target: **NVIDIA RTX 4070 SUPER, Ada AD104, sm_89, 12 GB VRAM, on Scissors.**

This is a code build only, in this workspace. Nothing here touches Dory, Nemo or Scissors, nothing boots Scissors, nothing was run on a GPU.

## The minimal stack (read this first)

```
glibc Linux kernel  (NOT bare-metal, NOT a unikernel)
  + NVIDIA driver 595.45.04  (nvidia.ko, nvidia-uvm.ko, libcuda.so, GSP firmware)
  + this program  (CUDA Driver API only, -lcuda)
```

* The NVIDIA driver is a **Linux kernel module**. It cannot run on a bare-metal kernel or a unikernel — that was the conclusion of the earlier deep research, and it still holds. The driver needs Linux's PCI, DMA, interrupts, firmware loader and memory management.
* `libcuda.so` needs **glibc**. Alpine/musl cannot host it directly — that is why the existing Alpine PXE setup carries CUDA inside a glibc container. A driver-only host must be glibc-based (minimal Debian, or a Buildroot glibc image).
* "Driver only" means: no llama.cpp, no CUDA *runtime* (`cudart`), no cuBLAS, no Docker, no desktop, no Python. It does **not** mean "no Linux" and it does **not** mean "no inference code" — the driver only exposes the GPU; the transformer still has to be written (Stage 3).

## What is in this repo

```
baremetal-cuda-driver-only/
  Makefile                  fails clearly if nvcc / cuda.h are absent
  README.md                 this file
  src/
    driver_only.c           Stage 1 host — Driver API only
    vec_add.cu              Stage 1 kernel — vecAdd
    gemm_fp16.cu            Stage 2 kernel — tiled FP16 GEMM, CUDA-core, no cuBLAS
    gemm_main.c             Stage 2 host — timing + CPU-reference check
    fp16_util.h             Plain-C float <-> binary16 conversion
    gguf.h / gguf.c         Stage 3 SKELETON — GGUF container parser
    dequant.h / dequant.c   Stage 3 SKELETON — Q8_0 done, Q4_K/Q6_K TODO
    transformer.h / .c      Stage 3 SKELETON — transformer outline, stubs only
```

### Stage 1 — driver-only vecAdd (must work in principle)

`driver_only.c` uses **only** the CUDA Driver API (`<cuda.h>`, `-lcuda`):

`cuInit` → `cuDeviceGetCount` / `cuDeviceGet` → print name / compute capability / total memory → `cuCtxCreate` → `cuModuleLoad` (`.cubin`) → `cuModuleGetFunction("vecAdd")` → `cuMemAlloc` / `cuMemcpyHtoD` / `cuLaunchKernel` / `cuCtxSynchronize` / `cuMemcpyDtoH` → verify on the CPU.

`vec_add.cu` is the kernel, compiled offline:

```
nvcc -arch=sm_89 -cubin src/vec_add.cu -o build/vec_add.cubin
```

**What Stage 1 proves:** the driver loads, the device is visible, a context can be created, a pre-compiled kernel can be loaded and launched, and data comes back correct. It proves the plumbing, nothing about LLMs.

### Stage 2 — tiled FP16 GEMM, no cuBLAS

`gemm_fp16.cu` is a **correct CUDA-core FP16 GEMM** (64×64 double-buffered shared-memory tiling, `16×8` thread block with `8×4` outputs per thread in registers, float accumulation). It is **not** a tensor-core kernel — do not quote tensor-core performance for it. The warp-level `mma.sync` version is a labelled TODO in that file; it is a different kernel shape (fragment loading, per-warp tiles) and must not be bolted onto this layout.

`gemm_main.c` (plain C, gcc, Driver API only — the kernel is loaded as a cubin via `cuModuleLoad` and launched with `cuLaunchKernel`, exactly like Stage 1) times it with CUDA events and checks it against a CPU float reference. Host-side `__half` values are plain `uint16_t` bit patterns converted with `src/fp16_util.h`, so the host needs no `cuda_fp16.h`. Usage: `./build/gemm build/gemm_fp16.cubin [M] [N] [K] [repeats]`, default 1024³, 20 repeats. It reports ms/GEMM and TFLOPS, labelled "CUDA-core FP16, NOT tensor-core".

**What Stage 2 proves:** a real matmul kernel can be written, launched and timed through the driver alone, and checked for correctness. A transformer is mostly GEMMs plus attention/norms — Stage 2 is the first, smallest piece of that, not a model.

### Stage 3 — skeleton only, NOT DONE

* `gguf.c` — a real parser for the GGUF *container* (header, metadata KV pairs, tensor infos, data offset). It lists what is in a `.gguf` file. It does not load weights to the GPU.
* `dequant.c` — Q8_0 dequantisation implemented (34-byte block: half scale + 32 int8). Q4_K / Q6_K are stubs returning -1; their layouts are deliberately **not** reproduced from memory — implement them only from the ggml source and a verified test vector.
* `transformer.h/.c` — the shape of a Qwen3-4B-class forward pass (RMSNorm, Q/K/V + QK-Norm, RoPE, GQA attention, SwiGLU MLP, KV cache, sampler). Every real function is a stub returning -1. Only `sampler_argmax` is implemented. There is no tokenizer at all.

**Flash gap — explicit:** Flash is a Qwen3.5-4B-based typed decider with a custom readout head. It does not emit free text and does not use a plain `lm_head` sampler. Even if Stage 3 were finished for a Qwen3 chat model, that would **not** be Flash. The readout head, the pooling-last embeddings path and the typed-answer decoding are a separate design and implementation on top of the transformer.

## How to build (on a glibc Linux host with driver 595)

```sh
# On the host that has the driver + CUDA toolkit (NOT this VM):
make check          # fails clearly if nvcc / cuda.h are missing
make                # driver_only + vec_add.cubin + gemm + gguf_dump
make stage3-check   # plain-gcc syntax check of the Stage 3 C files
```

The Makefile checks for `nvcc` and `cuda.h` first and exits with a clear message if they are absent. Both host programs are plain C compiled with gcc (`-lcuda` only); no cudart library is linked anywhere, and no `<<<>>>` launch syntax is used.

## How to run on Scissors

**Do NOT boot Scissors for this without the user's separate go-ahead.** The exact next step, once that go-ahead is given, is:

1. Boot Scissors into a glibc Linux image with NVIDIA driver 595.45.04 loaded (the existing Alpine PXE image carries the driver module; a glibc host image is the piece that still needs building — see "What is still missing" below).
2. Copy this repo (or just `build/`) to Scissors and run, in order:
   ```sh
   ./build/driver_only build/vec_add.cubin
   # expect: device 0: NVIDIA GeForce RTX 4070 SUPER, compute capability 8.9,
   #         vecAdd ... PASS
   ./build/gemm build/gemm_fp16.cubin 1024 1024 1024 20
   # expect: GEMM ... PASS, then ms/GEMM + TFLOPS (CUDA-core FP16)
   ./build/gguf_dump <path-to-a-qwen3-4b.gguf>
   # expect: GGUF summary listing tensors (parsing only, no GPU work)
   ```
3. If Stage 1 fails, the failure is in driver / device visibility, not in this code — check `nvidia-smi`, `ls /dev/nvidia*`, and that the loaded driver version matches the `libcuda.so` version (595.45.04).

## What was verified here — and what was NOT

Verified in this workspace (this VM has gcc, no nvcc, no `cuda.h`, no GPU):

* `gcc --version` — gcc 13.3.0 present; `nvcc` absent; no `cuda.h` under `/usr/local/cuda` or `/usr/include`.
* `make check` fails as designed (see Verification below) — that is the intended behaviour here, not a bug.
* Stage 3 C files (`gguf.c`, `dequant.c`, `transformer.c`) syntax-checked with `gcc -fsyntax-only` — plain C, no CUDA in those files.
* Stage 1 host code (`driver_only.c`) syntax-checked with a throwaway stub `cuda.h` in `/tmp` (not in this repo) defining only the Driver API types/functions it uses — this checks C syntax, not CUDA semantics.
* The `.cu` files were **not** compiled (no nvcc here) and were reviewed by hand only. The GEMM kernel's tiling, edge zero-padding and `__syncthreads()` placement were checked on paper; the first real run on Scissors is the actual test.

**NOT compiled or tested on a GPU:** `driver_only`, `vec_add.cubin`, `gemm`, any kernel launch, any timing, any GGUF file. Nothing in this repo has produced a GPU result. Do not present Stage 1/2 as "working on the 4070 Super" until the Scissors run above passes.

## What is still missing (months of work)

Per the earlier deep research on a true bare-metal GPU driver, and applied here to a driver-only *userspace* program:

* A glibc Linux host image for Scissors with driver 595 loaded (the Alpine image is musl; the CUDA container already proves the driver+CUDA side works in a container, but a driver-only host image is a separate build).
* Stage 2 follow-up: tensor-core `mma.sync` GEMM, then a dequantising GEMM (Q4_K/Q8_0 weights read straight from GGUF, dequantised in-kernel — otherwise HtoD traffic starves the GPU).
* Stage 3, the large piece: weight loading into VRAM, fused GQA attention + KV cache, RoPE / RMSNorm / SwiGLU kernels, BPE tokenizer, prompt processing, sampler, and an HTTP/API surface so Dory can call it. Then, separately, the Flash readout / embeddings path.
* Realistic effort for Stage 3 to a working 4B chat model is measured in months, not days — and the Flash decider on top of that is additional work. The driver-only route removes llama.cpp and Docker; it does not remove the transformer.
