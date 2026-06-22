// Optimized rocSHMEM all-reduce kernels for MI355X (gfx950)
// Uses chunked putmem for efficient bulk transfers instead of per-element getmem
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocshmem/rocshmem.hpp>
#include <cstdio>

using namespace rocshmem;

// ── Chunked butterfly all-reduce (optimized) ─────────────────────────
// Uses putmem to send chunks of data in each step, much more efficient
// than per-element getmem. O(log2 N) steps, each step transfers nelem/2 data.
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

        // Send our data to partner via putmem (bulk transfer)
        rocshmem_ctx_putmem(ctx, sym_tmp, sym_data, nelem * sizeof(float), partner);
        rocshmem_ctx_quiet(ctx);

        __syncthreads();
        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        // Accumulate partner's data (now in sym_tmp) into sym_data
        for (int i = tid; i < nelem; i += stride) {
            sym_data[i] += sym_tmp[i];
        }

        __syncthreads();
    }

    rocshmem_wg_ctx_destroy(&ctx);
}

// ── Chunked ring all-reduce (optimized) ──────────────────────────────
// Ring all-reduce using putmem for chunk transfers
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

    // Phase 1: Reduce-scatter
    // Each PE sends a chunk to the next PE and accumulates
    int chunk_size = (nelem + npes - 1) / npes;  // ceil division

    for (int step = 0; step < npes - 1; step++) {
        int send_chunk = (my_pe - step + npes) % npes;
        int recv_chunk = (my_pe - step - 1 + npes) % npes;
        int next_pe = (my_pe + 1) % npes;
        int prev_pe = (my_pe - 1 + npes) % npes;

        // Send chunk to next PE
        int send_start = send_chunk * chunk_size;
        int send_end = min(send_start + chunk_size, nelem);
        int send_len = max(0, send_end - send_start);

        if (send_len > 0) {
            rocshmem_ctx_putmem(ctx, &sym_tmp[send_start], &sym_data[send_start],
                                send_len * sizeof(float), next_pe);
            rocshmem_ctx_quiet(ctx);
        }

        __syncthreads();
        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        // Accumulate received chunk
        int recv_start = recv_chunk * chunk_size;
        int recv_end = min(recv_start + chunk_size, nelem);
        int recv_len = max(0, recv_end - recv_start);

        for (int i = tid; i < recv_len; i += stride) {
            sym_data[recv_start + i] += sym_tmp[recv_start + i];
        }

        __syncthreads();
    }

    // Phase 2: All-gather (broadcast results to all PEs)
    for (int step = 0; step < npes - 1; step++) {
        int send_chunk = (my_pe - step + 1 + npes) % npes;
        int next_pe = (my_pe + 1) % npes;

        int send_start = send_chunk * chunk_size;
        int send_end = min(send_start + chunk_size, nelem);
        int send_len = max(0, send_end - send_start);

        if (send_len > 0) {
            rocshmem_ctx_putmem(ctx, &sym_tmp[send_start], &sym_data[send_start],
                                send_len * sizeof(float), next_pe);
            rocshmem_ctx_quiet(ctx);
        }

        __syncthreads();
        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        int recv_chunk = (my_pe - step + npes) % npes;
        int recv_start = recv_chunk * chunk_size;
        int recv_end = min(recv_start + chunk_size, nelem);
        int recv_len = max(0, recv_end - recv_start);

        for (int i = tid; i < recv_len; i += stride) {
            sym_data[recv_start + i] = sym_tmp[recv_start + i];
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
