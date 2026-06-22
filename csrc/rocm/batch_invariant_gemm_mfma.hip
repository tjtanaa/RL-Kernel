// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant BF16 GEMM for gfx950 (CDNA4 / MI355X) — MFMA optimized.
//
// Computes C = A @ B^T where:
//   A is (M, K) bf16, row-major
//   B is (N, K) bf16, row-major (weight layout)
//   C is (M, N) bf16, row-major
//
// Batch invariance guarantees:
//   - Fixed tile config (64×64 output, K-step=16)
//   - No split-K (entire K reduction within single workgroup)
//   - Fixed MFMA: v_mfma_f32_16x16x16bf16_1k
//   - Sequential K accumulation in f32 registers
//
// Architecture:
//   - 4 waves × 64 lanes = 256 threads per workgroup
//   - Each wave handles 32×32 output = 2×2 MFMA blocks (16×16 each)
//   - TILE_K=64 → 4 MFMA K-steps per tile
//   - Double-buffered LDS ping-pong pipeline
//   - XOR16 LDS swizzle for bank-conflict-free access

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

// ── Tile configuration (FIXED for batch invariance) ──────────────────────
#define TILE_M   64
#define TILE_N   64
#define TILE_K   64    // Processed as 4 K-steps of 16
#define K_STEP   16    // MFMA K dimension

#define NUM_WAVES 4
#define WAVE_SIZE 64
#define BLOCK_SIZE (NUM_WAVES * WAVE_SIZE)  // 256

#define WMMA_M 32    // Output per wave: M
#define WMMA_N 32    // Output per wave: N
#define MFMA_M 16
#define MFMA_N 16
#define BLOCKS_M (WMMA_M / MFMA_M)  // 2
#define BLOCKS_N (WMMA_N / MFMA_N)  // 2
#define K_STEPS  (TILE_K / K_STEP)   // 4

// ── MFMA types ──────────────────────────────────────────────────────────
typedef float v4f32 __attribute__((ext_vector_type(4)));
typedef _Float16 v4bf16 __attribute__((ext_vector_type(4)));

// ── XOR16 swizzle for bank-conflict-free LDS ────────────────────────────
// For a matrix stored as [rows][cols] in LDS, where cols = TILE_K = 64 bf16
// = 128 bytes. XOR16 swizzles 16-byte (8 bf16) blocks.
__device__ __forceinline__ int swizzle_lds(int row, int col) {
    // 16-byte blocks: 8 bf16 elements per block
    int block = col / 8;
    int rem = col % 8;
    int k_blocks = TILE_K / 8;  // 8 blocks for TILE_K=64
    int swizzled = block ^ (row % k_blocks);
    return row * TILE_K + swizzled * 8 + rem;
}

// ── Batch-invariant GEMM kernel with MFMA ───────────────────────────────
extern "C" __global__ void batch_invariant_gemm_mfma_kernel(
    const hip_bfloat16* __restrict__ A,   // (M, K) row-major
    const hip_bfloat16* __restrict__ B,   // (N, K) row-major (weight layout)
    hip_bfloat16* __restrict__ C,         // (M, N) row-major
    int M, int N, int K
) {
    // Double-buffered LDS
    __shared__ short lds_a[2][TILE_M * TILE_K];  // A: 64×64 = 8192 short
    __shared__ short lds_b[2][TILE_N * TILE_K];  // B: 64×64 = 8192 short

    const int tx = threadIdx.x;
    const int wave_id = tx / WAVE_SIZE;     // 0-3
    const int lane_id = tx % WAVE_SIZE;     // 0-63
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int tile_m_start = bx * TILE_M;
    const int tile_n_start = by * TILE_N;

    // Wave layout: 2×2 grid of 32×32 output blocks
    const int wave_row_off = (wave_id / 2) * WMMA_M;  // 0 or 32
    const int wave_col_off = (wave_id % 2) * WMMA_N;  // 0 or 32

    // ── Accumulators: 2×2 MFMA blocks, each v4f32 ──
    v4f32 acc[BLOCKS_M][BLOCKS_N];
    #pragma unroll
    for (int bm = 0; bm < BLOCKS_M; bm++)
        #pragma unroll
        for (int bn = 0; bn < BLOCKS_N; bn++)
            acc[bm][bn] = {0.0f, 0.0f, 0.0f, 0.0f};

    // ── K-loop (sequential, batch-invariant) ──
    const int num_k_tiles = K / TILE_K;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        const int k_offset = kt * TILE_K;
        const int buf = kt & 1;  // ping-pong buffer

        // ── Cooperative load A tile to LDS ──
        // TILE_M × TILE_K = 64 × 64 = 4096 elements, 256 threads → 16 per thread
        #pragma unroll
        for (int i = tx; i < TILE_M * TILE_K; i += BLOCK_SIZE) {
            int row = i / TILE_K;
            int col = i % TILE_K;
            int global_row = tile_m_start + row;
            int global_col = k_offset + col;
            short val = 0;
            if (global_row < M && global_col < K) {
                val = A[global_row * K + global_col].data;
            }
            lds_a[buf][swizzle_lds(row, col)] = val;
        }

        // ── Cooperative load B tile to LDS ──
        #pragma unroll
        for (int i = tx; i < TILE_N * TILE_K; i += BLOCK_SIZE) {
            int row = i / TILE_K;
            int col = i % TILE_K;
            int global_row = tile_n_start + row;
            int global_col = k_offset + col;
            short val = 0;
            if (global_row < N && global_col < K) {
                val = B[global_row * K + global_col].data;
            }
            lds_b[buf][swizzle_lds(row, col)] = val;
        }

        __syncthreads();

        // ── MFMA compute: 4 K-steps per tile ──
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ks++) {
            const int k_base = ks * K_STEP;

            #pragma unroll
            for (int bm = 0; bm < BLOCKS_M; bm++) {
                #pragma unroll
                for (int bn = 0; bn < BLOCKS_N; bn++) {
                    // ── Load A from LDS for this MFMA ──
                    // MFMA lane mapping: lane L → A[L%16, (L/16)*4 + j], j=0..3
                    // In our tile: A row = wave_row_off + bm*16 + (lane_id % 16)
                    //              A col = k_base + (lane_id / 16)*4 + j
                    int a_row = wave_row_off + bm * MFMA_M + (lane_id % 16);
                    int a_k_base = k_base + (lane_id / 16) * 4;

                    v4bf16 a_v;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        short val = lds_a[buf][swizzle_lds(a_row, a_k_base + j)];
                        reinterpret_cast<short*>(&a_v)[j] = val;
                    }

                    // ── Load B (=W^T) from LDS for this MFMA ──
                    // Lane L → B[(L/16)*4 + j, L%16]
                    // B is stored as (N, K), so B_lds[n, k]
                    // MFMA B operand: B_mfma[k, n] = W^T[k, n] = W[n, k]
                    // So B_lds[n][k] maps to B_mfma[k][n]
                    // Lane L: B_mfma[(L/16)*4+j, L%16] = W[L%16, (L/16)*4+j]
                    int b_n = wave_col_off + bn * MFMA_N + (lane_id % 16);
                    int b_k_base = k_base + (lane_id / 16) * 4;

                    v4bf16 b_v;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        short val = lds_b[buf][swizzle_lds(b_n, b_k_base + j)];
                        reinterpret_cast<short*>(&b_v)[j] = val;
                    }

                    // ── Execute MFMA ──
                    acc[bm][bn] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        a_v, b_v, acc[bm][bn], 0, 0, 0);
                }
            }
        }

        __syncthreads();
    }

    // ── Store output ──
    // Lane L → C[L%16, (L/16)*4 + j] within each 16×16 MFMA block
    // Full output per wave: 32×32 = 4 × 16×16 blocks
    #pragma unroll
    for (int bm = 0; bm < BLOCKS_M; bm++) {
        #pragma unroll
        for (int bn = 0; bn < BLOCKS_N; bn++) {
            int out_row = tile_m_start + wave_row_off + bm * MFMA_M + (lane_id % 16);
            int col_group = lane_id / 16;  // 0, 1, 2, 3

            float* dp = reinterpret_cast<float*>(&acc[bm][bn]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int out_col = tile_n_start + wave_col_off + bn * MFMA_N + col_group * 4 + j;
                if (out_row < M && out_col < N) {
                    C[out_row * N + out_col] = hip_bfloat16(dp[j]);
                }
            }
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
        batch_invariant_gemm_mfma_kernel,
        grid, block, 0, stream,
        A, B, C, M, N, K
    );
}
