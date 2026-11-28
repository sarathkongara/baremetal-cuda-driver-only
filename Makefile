# Makefile — driver-only CUDA program, no llama.cpp.
#
# Target: NVIDIA RTX 4070 SUPER, Ada AD104, sm_89, 12GB VRAM (Scissors).
# Minimal stack: Linux kernel + NVIDIA driver 595.45.04 + libcuda.so + glibc.
# NOT bare-metal, NOT a unikernel, NOT Docker.
#
# This Makefile FAILS with a clear message if nvcc / cuda.h are absent.
# That is intentional: this VM has no nvcc, no cuda.h and no GPU, so
# nothing here can be built or run here. Do NOT try to install CUDA
# or Docker on this VM to work around that — build on the glibc
# Linux host that has the driver (see README.md).
#
# Targets:
#   all           driver_only + vec_add.cubin + gemm (+ gguf_dump)
#   driver_only   Stage 1 host (gcc, -lcuda only)
#   vec_add.cubin Stage 1 kernel (nvcc -arch=sm_89 -cubin)
#   gemm          Stage 2 host + kernel (gcc -lcuda + nvcc -cubin)
#   gguf_dump     Stage 3 GGUF container parser (plain gcc, no CUDA)
#   stage3-check  syntax-check Stage 3 C files (plain gcc, no CUDA)
#   check         verify the toolchain, then stop
#   clean

CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CC        ?= gcc

BUILD     := build
CFLAGS    := -O3 -Wall -Wextra
NVCCFLAGS := -arch=sm_89 -O3

.PHONY: all check clean driver_only vec_add.cubin gemm_fp16.cubin gemm gguf_dump stage3-check

all: driver_only vec_add.cubin gemm_fp16.cubin gemm gguf_dump

# --- toolchain checks -------------------------------------------------
# `check` is the only target that may run without the toolkit; every
# real build target depends on it failing loudly when nvcc is missing.

check:
	@if ! command -v $(NVCC) >/dev/null 2>&1; then \
		echo "ERROR: nvcc not found at $(NVCC)."; \
		echo "  This project needs the CUDA toolkit on a glibc Linux host"; \
		echo "  with NVIDIA driver 595.45.04 (see README.md)."; \
		echo "  Set CUDA_HOME=/path/to/cuda or NVCC=/path/to/nvcc and retry."; \
		echo "  Do NOT install CUDA/Docker on the Muse VM to work around this."; \
		exit 1; \
	fi
	@if [ ! -f $(CUDA_HOME)/include/cuda.h ]; then \
		echo "ERROR: cuda.h not found at $(CUDA_HOME)/include/cuda.h."; \
		echo "  Install the CUDA toolkit (headers) matching driver 595."; \
		exit 1; \
	fi
	@echo "toolchain OK: $(NVCC) + $(CUDA_HOME)/include/cuda.h"

$(BUILD):
	mkdir -p $(BUILD)

# --- Stage 1 -----------------------------------------------------------
$(BUILD)/driver_only: src/driver_only.c | $(BUILD)
	$(CC) $(CFLAGS) -I$(CUDA_HOME)/include src/driver_only.c \
		-o $@ -L$(CUDA_HOME)/lib64 -lcuda -lm

driver_only: check $(BUILD)/driver_only

$(BUILD)/vec_add.cubin: src/vec_add.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -cubin src/vec_add.cu -o $@

vec_add.cubin: check $(BUILD)/vec_add.cubin

# --- Stage 2 -----------------------------------------------------------
# Host is plain C (gcc, -lcuda only); kernel is a separate cubin
# loaded with cuModuleLoad, exactly like Stage 1. No -cudart is
# involved at all: no <<<>>> launches, no cudaMalloc, no cuBLAS.
# (An earlier draft used <<<>>> launches with -cudart none, which
# would not link — that draft was deleted, not shipped.)
$(BUILD)/gemm_fp16.cubin: src/gemm_fp16.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -cubin src/gemm_fp16.cu -o $@

gemm_fp16.cubin: check $(BUILD)/gemm_fp16.cubin

$(BUILD)/gemm: src/gemm_main.c src/fp16_util.h | $(BUILD)
	$(CC) $(CFLAGS) -I$(CUDA_HOME)/include src/gemm_main.c \
		-o $@ -L$(CUDA_HOME)/lib64 -lcuda -lm

gemm: check $(BUILD)/gemm_fp16.cubin $(BUILD)/gemm

# --- Stage 3 (plain C, no CUDA — builds anywhere with gcc) -------------
$(BUILD)/gguf_dump: src/gguf.c src/gguf.h | $(BUILD)
	$(CC) $(CFLAGS) -DGGUF_DUMP_MAIN src/gguf.c -o $@

gguf_dump: $(BUILD)/gguf_dump

stage3-check:
	$(CC) $(CFLAGS) -fsyntax-only src/gguf.c
	$(CC) $(CFLAGS) -fsyntax-only src/dequant.c
	$(CC) $(CFLAGS) -fsyntax-only src/transformer.c
	@echo "Stage 3 C files: syntax OK (no GPU code in these files)"

clean:
	rm -rf $(BUILD)
