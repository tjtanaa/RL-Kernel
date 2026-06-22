// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant deterministic all-reduce for gfx950 (CDNA4).
//
// Uses HIP IPC (Inter-Process Communication) for intra-node cross-GPU
// data exchange with a fixed binary-tree reduction topology.
// The reduction order is deterministic: for any given tensor-parallel
// configuration, the same floating-point accumulation sequence is used
// regardless of batch size or GPU scheduling.
//
// Architecture:
//   1. IPC memory: each GPU allocates a shared buffer visible to all peers
//   2. Signal protocol: uncached flag stores for cross-GPU synchronization
//   3. Fixed binary tree: rank i always accumulates from ranks
//      {i ^ 1, i ^ 2, i ^ 4, ...} in that order (XOR-based butterfly)
//   4. BF16 accumulation in FP32 to minimize precision loss

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cstdio>

#define WAVE_SIZE 64
#define SIGNAL_READY 1ULL
#define SIGNAL_DONE  2ULL

// ── Uncached memory access for cross-GPU signals ──────────────────────────
// On CDNA4, we use buffer_store/buffer_load with cache modifiers to bypass
// L1/L2 for signal visibility across GPUs.

__device__ __forceinline__ void store_uncached(uint64_t* addr, uint64_t val) {
    // Use volatile + __threadfence_system for cross-GPU visibility
    volatile uint64_t* vaddr = (volatile uint64_t*)addr;
    *vaddr = val;
    __threadfence_system();
}

__device__ __forceinline__ uint64_t load_uncached(uint64_t* addr) {
    volatile uint64_t* vaddr = (volatile uint64_t*)addr;
    return *vaddr;
}

// ── BF16 reduce-add in FP32 ───────────────────────────────────────────────
__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    union { uint32_t u; float f; } cvt;
    cvt.u = ((uint32_t)v) << 16;
    return cvt.f;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    union { uint32_t u; float f; } cvt;
    cvt.f = v;
    // Round to nearest even
    uint32_t rounding = (cvt.u >> 16) & 1;
    rounding += 0x7FFF;
    return (uint16_t)((cvt.u + rounding) >> 16);
}

// ── All-reduce kernel: butterfly pattern ──────────────────────────────────
// Each step in the butterfly doubles the communication distance:
//   Step 0: exchange with rank ^ 1
//   Step 1: exchange with rank ^ 2
//   Step 2: exchange with rank ^ 4
//   ...
// Total steps = log2(world_size)
//
// At each step, both peers read each other's data and accumulate.
// After all steps, every rank has the global sum.

__global__ void batch_invariant_allreduce_butterfly_kernel(
    const hip_bfloat16* __restrict__ input,    // [nelem] local input
    hip_bfloat16* __restrict__ output,          // [nelem] local output
    hip_bfloat16** __restrict__ peer_buffers,   // [world_size] IPC pointers
    uint64_t** __restrict__ peer_signals,       // [world_size] signal pointers
    int nelem,
    int rank,
    int world_size,
    int step                    // current butterfly step (0, 1, 2, ...)
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    int partner = rank ^ (1 << step);
    if (partner >= world_size) return;

    hip_bfloat16* local_buf = output;        // accumulated so far
    hip_bfloat16* peer_buf = peer_buffers[partner];
    uint64_t* my_signal = peer_signals[rank];
    uint64_t* peer_signal = peer_signals[partner];

    // Phase 1: Signal readiness (tell partner our data is ready to read)
    if (tid == 0) {
        store_uncached(&my_signal[step], SIGNAL_READY);
    }

    // Phase 2: Wait for partner to signal readiness
    if (tid == 0) {
        while (load_uncached(&peer_signal[step]) != SIGNAL_READY) {
            // Spin
        }
    }
    __syncthreads();

    // Phase 3: Read partner's data and accumulate in FP32
    // The butterfly pattern ensures deterministic reduction order:
    // rank i accumulates from partners i^1, i^2, i^4, ... in order.
    for (int i = tid; i < nelem; i += stride) {
        float local_val = bf16_to_f32(local_buf[i].data);
        float peer_val = bf16_to_f32(peer_buf[i].data);
        float sum = local_val + peer_val;
        local_buf[i] = hip_bfloat16(sum);
    }

    __syncthreads();

    // Phase 4: Signal completion of this step
    if (tid == 0) {
        store_uncached(&my_signal[step + 32], SIGNAL_DONE);
    }
    if (tid == 0) {
        while (load_uncached(&peer_signal[step + 32]) != SIGNAL_DONE) {
            // Spin until partner is also done
        }
    }
    __syncthreads();
}

// ── Single-step all-reduce: reduce-scatter + all-gather ───────────────────
// For large tensors, a two-stage approach is more bandwidth-efficient:
//   Stage 1: Reduce-scatter — each rank gets 1/world_size of the result
//   Stage 2: All-gather — broadcast each rank's chunk to all peers
//
// This kernel does the reduce-scatter stage.

__global__ void batch_invariant_reduce_scatter_kernel(
    const hip_bfloat16* __restrict__ input,     // [nelem] local input
    hip_bfloat16* __restrict__ output,           // [nelem / world_size] local chunk
    hip_bfloat16** __restrict__ peer_inputs,     // [world_size] IPC input pointers
    uint64_t** __restrict__ peer_signals,        // [world_size] signal pointers
    int total_nelem,
    int rank,
    int world_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    int chunk_size = total_nelem / world_size;
    int chunk_start = rank * chunk_size;
    int chunk_end = chunk_start + chunk_size;

    // Wait for all peers to signal their data is ready
    if (tid == 0) {
        for (int p = 0; p < world_size; p++) {
            if (p != rank) {
                while (load_uncached(&peer_signals[p][0]) != SIGNAL_READY) {}
            }
        }
    }
    __syncthreads();

    // Accumulate chunk from all peers in deterministic order (rank 0, 1, 2, ...)
    for (int i = tid; i < chunk_size; i += stride) {
        int global_idx = chunk_start + i;
        float acc = bf16_to_f32(input[global_idx].data);

        // Deterministic accumulation: always sum in peer order 0, 1, ..., ws-1
        // (skip own rank since already included)
        for (int p = 0; p < world_size; p++) {
            if (p != rank) {
                float peer_val = bf16_to_f32(peer_inputs[p][global_idx].data);
                acc += peer_val;
            }
        }

        output[i] = hip_bfloat16(acc);
    }

    __syncthreads();

    // Signal completion
    if (tid == 0) {
        store_uncached(&peer_signals[rank][1], SIGNAL_DONE);
    }
}

__global__ void batch_invariant_all_gather_kernel(
    const hip_bfloat16* __restrict__ local_chunk,  // [nelem / world_size]
    hip_bfloat16* __restrict__ output,              // [nelem] full output
    hip_bfloat16** __restrict__ peer_chunks,        // [world_size] IPC chunk pointers
    uint64_t** __restrict__ peer_signals,           // [world_size] signal pointers
    int total_nelem,
    int rank,
    int world_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    int chunk_size = total_nelem / world_size;

    // Wait for all peers to finish reduce-scatter
    if (tid == 0) {
        for (int p = 0; p < world_size; p++) {
            if (p != rank) {
                while (load_uncached(&peer_signals[p][1]) != SIGNAL_DONE) {}
            }
        }
    }
    __syncthreads();

    // Gather all chunks into output
    for (int p = 0; p < world_size; p++) {
        int chunk_start = p * chunk_size;
        const hip_bfloat16* src = (p == rank) ? local_chunk : peer_chunks[p];
        for (int i = tid; i < chunk_size; i += stride) {
            output[chunk_start + i] = src[i];
        }
    }
}

// ── All-reduce: single-pass for small tensors ─────────────────────────────
// For small tensors (< 64KB), a single-pass approach is faster:
// every rank reads from every other rank and accumulates.
// Reduction order: always rank 0, 1, 2, ..., ws-1 (deterministic).

__global__ void batch_invariant_allreduce_small_kernel(
    const hip_bfloat16* __restrict__ input,    // [nelem] local input
    hip_bfloat16* __restrict__ output,          // [nelem] local output
    hip_bfloat16** __restrict__ peer_inputs,    // [world_size] IPC pointers
    uint64_t** __restrict__ peer_signals,       // [world_size] signal pointers
    int nelem,
    int rank,
    int world_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // Signal that our data is ready
    if (tid == 0) {
        store_uncached(&peer_signals[rank][0], SIGNAL_READY);
    }

    // Wait for all peers to be ready
    if (tid == 0) {
        for (int p = 0; p < world_size; p++) {
            if (p != rank) {
                while (load_uncached(&peer_signals[p][0]) != SIGNAL_READY) {}
            }
        }
    }
    __syncthreads();

    // Deterministic accumulation: sum in fixed peer order
    for (int i = tid; i < nelem; i += stride) {
        float acc = 0.0f;
        for (int p = 0; p < world_size; p++) {
            float val;
            if (p == rank) {
                val = bf16_to_f32(input[i].data);
            } else {
                val = bf16_to_f32(peer_inputs[p][i].data);
            }
            acc += val;
        }
        output[i] = hip_bfloat16(acc);
    }
}
