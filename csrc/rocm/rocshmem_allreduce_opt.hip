// Optimized rocSHMEM all-reduce kernels for MI355X (gfx950)
// Uses chunked getmem for efficient bulk reads from remote PEs
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <cstdio>

using namespace rocshmem;

// ── Chunked butterfly all-reduce (optimized, getmem-based) ───────────
// Each step: getmem partner's entire buffer in one call, then accumulate locally.
// Much faster than per-element getmem.
extern "C" __global__ void chunked_butterfly_allreduce_kernel(
    float* __restrict__ sym_data,       // [nelem] symmetric heap (in-place)
    float* __restrict__ sym_tmp,        // [nelem] symmetric temp buffer
    int nelem,
    rocshmem_team_t team
) {
    __shared__ rocshmem_ctx_t ctx;
    rocshmem_wg_ctx_create(ROCSHMEM_CTX_WG_PRIVATE, &ctx);

    int my_pe = rocshmem_ctx_my_pe(ctx);
    int npes = rocshmem_ctx_n_pes(ctx);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int num_steps = 0;
    { int n = npes; while (n > 1) { num_steps++; n >>= 1; } }

    for (int step = 0; step < num_steps; step++) {
        int partner = my_pe ^ (1 << step);
        if (partner >= npes) continue;

        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        // Get partner's entire buffer in ONE call (much faster than per-element)
        rocshmem_ctx_getmem(ctx, sym_tmp, sym_data, nelem * sizeof(float), partner);
        rocshmem_ctx_quiet(ctx);

        __syncthreads();

        // Accumulate locally: sym_data += sym_tmp
        for (int i = tid; i < nelem; i += stride) {
            sym_data[i] += sym_tmp[i];
        }

        __syncthreads();
    }

    rocshmem_wg_ctx_destroy(&ctx);
}

// ── Chunked ring all-reduce (optimized, getmem-based) ────────────────
// Ring all-reduce: 2*(N-1) steps, each step reads chunk from neighbor
extern "C" __global__ void chunked_ring_allreduce_kernel(
    float* __restrict__ sym_data,       // [nelem] symmetric heap (in-place)
    float* __restrict__ sym_tmp,        // [nelem] symmetric temp buffer
    int nelem,
    rocshmem_team_t team
) {
    __shared__ rocshmem_ctx_t ctx;
    rocshmem_wg_ctx_create(ROCSHMEM_CTX_WG_PRIVATE, &ctx);

    int my_pe = rocshmem_ctx_my_pe(ctx);
    int npes = rocshmem_ctx_n_pes(ctx);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    int chunk_size = (nelem + npes - 1) / npes;

    // Phase 1: Reduce-scatter (npes-1 steps)
    for (int step = 0; step < npes - 1; step++) {
        int recv_chunk_idx = (my_pe - step - 1 + npes) % npes;
        int prev_pe = (my_pe - 1 + npes) % npes;

        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        // Get the chunk from previous PE
        int recv_start = recv_chunk_idx * chunk_size;
        int recv_len = min(chunk_size, nelem - recv_start);
        if (recv_len > 0) {
            rocshmem_ctx_getmem(ctx, &sym_tmp[recv_start], &sym_data[recv_start],
                                recv_len * sizeof(float), prev_pe);
            rocshmem_ctx_quiet(ctx);
        }

        __syncthreads();

        // Accumulate
        for (int i = tid; i < recv_len; i += stride) {
            sym_data[recv_start + i] += sym_tmp[recv_start + i];
        }

        __syncthreads();
    }

    // Phase 2: All-gather (npes-1 steps)
    for (int step = 0; step < npes - 1; step++) {
        int recv_chunk_idx = (my_pe - step + npes) % npes;
        int prev_pe = (my_pe - 1 + npes) % npes;

        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        int recv_start = recv_chunk_idx * chunk_size;
        int recv_len = min(chunk_size, nelem - recv_start);
        if (recv_len > 0) {
            rocshmem_ctx_getmem(ctx, &sym_data[recv_start], &sym_data[recv_start],
                                recv_len * sizeof(float), prev_pe);
            rocshmem_ctx_quiet(ctx);
        }

        __syncthreads();
    }

    rocshmem_wg_ctx_destroy(&ctx);
}

// ── Host-side launch wrappers ─────────────────────────────────────────
extern "C" void launch_chunked_butterfly_allreduce(
    float* sym_data, float* sym_tmp, int nelem,
    rocshmem_team_t team, hipStream_t stream
) {
    dim3 grid(1);
    dim3 block(256);
    hipLaunchKernelGGL(chunked_butterfly_allreduce_kernel, grid, block, 0, stream,
                       sym_data, sym_tmp, nelem, team);
}

extern "C" void launch_chunked_ring_allreduce(
    float* sym_data, float* sym_tmp, int nelem,
    rocshmem_team_t team, hipStream_t stream
) {
    dim3 grid(1);
    dim3 block(256);
    hipLaunchKernelGGL(chunked_ring_allreduce_kernel, grid, block, 0, stream,
                       sym_data, sym_tmp, nelem, team);
}
