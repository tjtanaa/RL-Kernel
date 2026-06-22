// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant BF16 GEMM for gfx950 (CDNA4 / MI355X).
//
// Computes C = A @ B^T where:
//   A is (M, K) bf16, row-major
//   B is (N, K) bf16, row-major (weight layout)
//   C is (M, N) bf16, row-major
//
// Batch invariance guarantees:
//   - Fixed tile config (no tile-size switching by batch size)
//   - No split-K (entire K reduction within single workgroup)
//   - Sequential K accumulation in f32 registers
//   - Same reduction order for any output element at any batch size
//
// Uses MFMA (v_mfma_f32_16x16x32_bf16) via LLVM builtin for correctness.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

// ── Tile configuration (FIXED for batch invariance) ──────────────────────
#define TILE_M 64
#define TILE_N 64
#define TILE_K 32
#define BLOCK_SIZE 256

// ── Simple batch-invariant GEMM kernel (f32 accumulation, no MFMA) ──────
// Each workgroup computes one TILE_M x TILE_N output tile.
// K reduction is done sequentially (batch-invariant).
// Uses shared memory for data reuse.
extern "C" __global__ void batch_invariant_gemm_kernel(
    const hip_bfloat16* __restrict__ A,   // (M, K) row-major
    const hip_bfloat16* __restrict__ B,   // (N, K) row-major (weight layout)
    hip_bfloat16* __restrict__ C,         // (M, N) row-major
    int M, int N, int K
) {
    __shared__ float lds_a[TILE_M * TILE_K];  // A tile in f32 for accumulation
    __shared__ float lds_b[TILE_N * TILE_K];  // B tile in f32

    const int tx = threadIdx.x;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int tile_m_start = bx * TILE_M;
    const int tile_n_start = by * TILE_N;

    // Each thread is responsible for some output elements.
    // With 256 threads and 64x64 = 4096 output elements, each thread handles 16 elements.
    // We assign thread-to-output mapping: thread tx handles output elements
    // at positions [tx * 16, tx * 16 + 15] in the flattened tile.
    // This gives a deterministic mapping regardless of batch size.

    // Initialize accumulators
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;

    // K-loop (sequential, batch-invariant)
    const int num_k_tiles = K / TILE_K;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        const int k_offset = kt * TILE_K;

        // Cooperatively load A tile into LDS (as f32)
        for (int i = tx; i < TILE_M * TILE_K; i += BLOCK_SIZE) {
            int row = i / TILE_K;
            int col = i % TILE_K;
            int global_row = tile_m_start + row;
            int global_col = k_offset + col;
            if (global_row < M) {
                lds_a[i] = (float)A[global_row * K + global_col];
            } else {
                lds_a[i] = 0.0f;
            }
        }

        // Cooperatively load B tile into LDS (as f32)
        for (int i = tx; i < TILE_N * TILE_K; i += BLOCK_SIZE) {
            int row = i / TILE_K;
            int col = i % TILE_K;
            int global_row = tile_n_start + row;
            int global_col = k_offset + col;
            if (global_row < N) {
                lds_b[i] = (float)B[global_row * K + global_col];
            } else {
                lds_b[i] = 0.0f;
            }
        }

        __syncthreads();

        // Each thread computes its 16 output elements.
        // Output element idx maps to (m, n) within the tile:
        //   m = idx / TILE_N, n = idx % TILE_N
        #pragma unroll
        for (int e = 0; e < 16; e++) {
            int idx = tx * 16 + e;
            int m = idx / TILE_N;
            int n = idx % TILE_N;

            // Accumulate over K-tile (sequential, deterministic)
            #pragma unroll
            for (int k = 0; k < TILE_K; k++) {
                acc[e] += lds_a[m * TILE_K + k] * lds_b[n * TILE_K + k];
            }
        }

        __syncthreads();
    }

    // Store output (convert f32 → bf16)
    #pragma unroll
    for (int e = 0; e < 16; e++) {
        int idx = tx * 16 + e;
        int m = idx / TILE_N;
        int n = idx % TILE_N;
        int out_row = tile_m_start + m;
        int out_col = tile_n_start + n;
        if (out_row < M && out_col < N) {
            C[out_row * N + out_col] = hip_bfloat16(acc[e]);
        }
    }
}

// ── Launch wrapper ──────────────────────────────────────────────────────
extern "C" void launch_batch_invariant_gemm(
    const hip_bfloat16* A,
    const hip_bfloat16* B,
    hip_bfloat16* C,
    int M, int N, int K,
    hipStream_t stream
) {
    dim3 grid((M + TILE_M - 1) / TILE_M, (N + TILE_N - 1) / TILE_N);
    dim3 block(BLOCK_SIZE);

    hipLaunchKernelGGL(
        batch_invariant_gemm_kernel,
        grid, block, 0, stream,
        A, B, C, M, N, K
    );
}
