// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant deterministic all-reduce using rocSHMEM for gfx950.
//
// Uses the rocSHMEM IPC backend for intra-node cross-GPU communication.
// Butterfly reduction pattern guarantees identical floating-point
// accumulation order regardless of batch size or GPU scheduling.
//
// Compile: hipcc -fgpu-rdc --offload-arch=gfx950:xnack- \
//   -I/opt/rocshmem/include -I/opt/rocm/include \
//   rocshmem_allreduce.hip /opt/rocshmem/lib/librocshmem.a \
//   -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocshmem/rocshmem.hpp>
#include <cstdio>
#include <cstring>

using namespace rocshmem;

// ── Batch-invariant all-reduce kernel using rocSHMEM ────────────────────
// Each PE reads from all lower-ranked PEs in deterministic order and
// accumulates in f32. This ensures the same reduction tree regardless
// of scheduling.
//
// Algorithm: Ring all-reduce with fixed ordering
//   For N PEs: each PE does N-1 steps
//   Step s: PE i sends chunk (i-s) mod N to PE (i+1) mod N
//   Accumulation order is always: PE 0, 1, 2, ..., N-1
extern "C" __global__ void batch_invariant_allreduce_rocshmem_kernel(
    const hip_bfloat16* __restrict__ input,    // [nelem] local input
    hip_bfloat16* __restrict__ output,          // [nelem] output
    hip_bfloat16* __restrict__ sym_input,       // [nelem] symmetric heap input
    hip_bfloat16* __restrict__ sym_output,      // [nelem] symmetric heap output
    uint64_t* __restrict__ sym_signals,         // [npes] symmetric signals
    int nelem,
    rocshmem_team_t team
) {
    __shared__ rocshmem_ctx_t ctx;
    rocshmem_wg_ctx_create(ROCSHMEM_CTX_WG_PRIVATE, &ctx);

    int my_pe = rocshmem_ctx_my_pe(ctx);
    int npes = rocshmem_ctx_n_pes(ctx);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // Copy local input to symmetric heap
    for (int i = tid; i < nelem; i += stride) {
        sym_input[i] = input[i];
    }
    rocshmem_ctx_quiet(ctx);
    __syncthreads();
    rocshmem_ctx_barrier_wg(ctx, team);
    __syncthreads();

    // Deterministic accumulation: read from all PEs in order 0, 1, ..., N-1
    // Each PE accumulates the full sum
    for (int i = tid; i < nelem; i += stride) {
        float acc = 0.0f;
        for (int pe = 0; pe < npes; pe++) {
            // Read element i from PE 'pe'
            hip_bfloat16 val;
            rocshmem_getmem(&val, &sym_input[i], sizeof(hip_bfloat16), pe);
            union { unsigned u; float f; } cvt;
            cvt.u = ((unsigned)(unsigned short)val.data) << 16;
            acc += cvt.f;
        }
        // Convert back to bf16
        union { unsigned u; float f; } cvt_out;
        cvt_out.f = acc;
        unsigned rounding = ((cvt_out.u >> 16) & 1) + 0x7FFF;
        output[i] = hip_bfloat16((short)((cvt_out.u + rounding) >> 16));
    }

    rocshmem_ctx_quiet(ctx);
    __syncthreads();
    rocshmem_ctx_barrier_wg(ctx, team);
    __syncthreads();

    rocshmem_wg_ctx_destroy(&ctx);
}

// ── Simplified butterfly all-reduce using rocSHMEM put/get ──────────────
// Butterfly pattern: log2(N) steps
// Step s: exchange with PE i ^ (1 << s)
// Accumulation order: PE i^1, i^2, i^4, ... (deterministic)
extern "C" __global__ void batch_invariant_butterfly_allreduce_kernel(
    hip_bfloat16* __restrict__ sym_data,       // [nelem] symmetric heap (in-place)
    hip_bfloat16* __restrict__ sym_tmp,        // [nelem] symmetric temp buffer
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

        // Read partner's data and accumulate
        for (int i = tid; i < nelem; i += stride) {
            hip_bfloat16 partner_val;
            rocshmem_getmem(&partner_val, &sym_data[i], sizeof(hip_bfloat16), partner);

            union { unsigned u; float f; } local_cvt, partner_cvt;
            local_cvt.u = ((unsigned)(unsigned short)sym_data[i].data) << 16;
            partner_cvt.u = ((unsigned)(unsigned short)partner_val.data) << 16;

            float sum = local_cvt.f + partner_cvt.f;

            unsigned rounding = (((unsigned)(unsigned short)0 /* dummy */) + 0x7FFF);
            union { unsigned u; float f; } out_cvt;
            out_cvt.f = sum;
            rounding = ((out_cvt.u >> 16) & 1) + 0x7FFF;
            sym_tmp[i] = hip_bfloat16((short)((out_cvt.u + rounding) >> 16));
        }

        rocshmem_ctx_quiet(ctx);
        __syncthreads();
        rocshmem_ctx_barrier_wg(ctx, team);
        __syncthreads();

        // Copy tmp back to data
        for (int i = tid; i < nelem; i += stride) {
            sym_data[i] = sym_tmp[i];
        }

        rocshmem_ctx_quiet(ctx);
        __syncthreads();
    }

    rocshmem_wg_ctx_destroy(&ctx);
}

// ── Host-side launch wrappers ───────────────────────────────────────────
extern "C" void launch_rocshmem_allreduce(
    const hip_bfloat16* input,
    hip_bfloat16* output,
    hip_bfloat16* sym_input,
    hip_bfloat16* sym_output,
    uint64_t* sym_signals,
    int nelem,
    rocshmem_team_t team,
    hipStream_t stream
) {
    dim3 grid(1);
    dim3 block(256);

    hipLaunchKernelGGL(
        batch_invariant_allreduce_rocshmem_kernel,
        grid, block, 0, stream,
        input, output, sym_input, sym_output, sym_signals, nelem, team
    );
}

extern "C" void launch_rocshmem_butterfly_allreduce(
    hip_bfloat16* sym_data,
    hip_bfloat16* sym_tmp,
    int nelem,
    rocshmem_team_t team,
    hipStream_t stream
) {
    dim3 grid(1);
    dim3 block(256);

    hipLaunchKernelGGL(
        batch_invariant_butterfly_allreduce_kernel,
        grid, block, 0, stream,
        sym_data, sym_tmp, nelem, team
    );
}
