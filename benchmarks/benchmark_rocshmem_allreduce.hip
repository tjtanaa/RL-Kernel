// Benchmark rocSHMEM all-reduce on 8x MI355X (gfx950) GPUs
// Tests: (1) rocSHMEM native float_sum_reduce, (2) custom ring, (3) custom butterfly
//
// Compile:
//   hipcc -fgpu-rdc --offload-arch=gfx950:xnack- \
//     -I/opt/rocshmem/include -I/opt/rocm/include \
//     -I/usr/lib/x86_64-linux-gnu/openmpi/include \
//     benchmark_rocshmem_allreduce.hip \
//     /opt/rocshmem/lib/librocshmem.a \
//     -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 \
//     -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi \
//     -L/app/batchinv/batchinvariantcomm -lbi_rocshmem \
//     -Wl,-rpath,/app/batchinv/batchinvariantcomm \
//     -Wl,-rpath,/opt/rocm/lib \
//     -o bench_rocshmem

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>

using namespace rocshmem;

// External launch functions from libbi_rocshmem.so
extern "C" {
    void launch_rocshmem_allreduce(
        const hip_bfloat16* input, hip_bfloat16* output,
        hip_bfloat16* sym_input, hip_bfloat16* sym_output,
        uint64_t* sym_signals, int nelem,
        rocshmem_team_t team, hipStream_t stream);

    void launch_rocshmem_butterfly_allreduce(
        hip_bfloat16* sym_data, hip_bfloat16* sym_tmp,
        int nelem, rocshmem_team_t team, hipStream_t stream);
}

#define HIP_CHECK(cmd) do { \
    hipError_t err = cmd; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err), __FILE__, __LINE__); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

struct BenchResult {
    const char* name;
    int nelem;
    int dtype_bytes;
    double time_us;
    double bw_gbps;
    double roofline_pct;
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    rocshmem_init();

    int rank, npes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &npes);

    int gpu_id = rank;
    HIP_CHECK(hipSetDevice(gpu_id));

    // Create host context for host-side collectives
    rocshmem_ctx_t ctx;
    int rc = rocshmem_ctx_create(ROCSHMEM_CTX_SERIALIZED, &ctx);
    if (rc != 0) {
        fprintf(stderr, "PE %d: rocshmem_ctx_create failed: %d\n", rank, rc);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    rocshmem_team_t team = ROCSHMEM_TEAM_WORLD;

    // MI355X (gfx950): Infinity Fabric inter-GPU link bandwidth
    // Per-link bidirectional: ~128 GB/s (conservative MI355X estimate)
    // We'll use this as the roofline for all-reduce bus bandwidth.
    double peak_link_bw_gbps = 128.0;

    if (rank == 0) {
        printf("================================================================================\n");
        printf("rocSHMEM All-Reduce Benchmark - %d GPUs (MI355X / gfx950)\n", npes);
        printf("rocSHMEM version: %s\n", rocshmem::VERSION);
        printf("================================================================================\n\n");
        printf("Roofline: MI355X Infinity Fabric link BW ~ %.0f GB/s (bidirectional per link)\n", peak_link_bw_gbps);
        printf("All-reduce bus BW = 2*(N-1)/N * msg_bytes / time\n");
        printf("For %d GPUs: bus BW factor = %.4f\n\n", npes, 2.0*(npes-1)/npes);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Test sizes (number of elements)
    std::vector<int> sizes = {
        1024,           // 2 KB (bf16)
        4096,           // 8 KB
        16384,          // 32 KB
        65536,          // 128 KB
        262144,         // 512 KB
        1048576,        // 2 MB
        4194304,        // 8 MB
        16777216,       // 32 MB
        67108864,       // 128 MB
    };

    int warmup = 10;
    int iters = 50;

    int max_nelem = sizes.back();

    // ── Allocate symmetric heap ──
    float* sym_fsrc = (float*)rocshmem_malloc(max_nelem * sizeof(float));
    float* sym_fdst = (float*)rocshmem_malloc(max_nelem * sizeof(float));
    hip_bfloat16* sym_src = (hip_bfloat16*)rocshmem_malloc(max_nelem * sizeof(hip_bfloat16));
    hip_bfloat16* sym_dst = (hip_bfloat16*)rocshmem_malloc(max_nelem * sizeof(hip_bfloat16));
    hip_bfloat16* sym_tmp = (hip_bfloat16*)rocshmem_malloc(max_nelem * sizeof(hip_bfloat16));
    uint64_t* sym_signals = (uint64_t*)rocshmem_malloc(npes * sizeof(uint64_t));

    // Initialize with 1/npes so sum across PEs ≈ 1.0
    std::vector<float> host_finit(max_nelem, 1.0f / npes);
    HIP_CHECK(hipMemcpy(sym_fsrc, host_finit.data(), max_nelem * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(sym_fdst, host_finit.data(), max_nelem * sizeof(float), hipMemcpyHostToDevice));

    std::vector<hip_bfloat16> host_bf16_init(max_nelem);
    for (int i = 0; i < max_nelem; i++) {
        float val = 1.0f / npes;
        unsigned u;
        memcpy(&u, &val, 4);
        unsigned rounding = ((u >> 16) & 1) + 0x7FFF;
        host_bf16_init[i] = hip_bfloat16((short)((u + rounding) >> 16));
    }
    HIP_CHECK(hipMemcpy(sym_src, host_bf16_init.data(), max_nelem * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(sym_dst, host_bf16_init.data(), max_nelem * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(sym_signals, 0, npes * sizeof(uint64_t)));
    rocshmem_barrier_all();

    std::vector<BenchResult> results;

    // ═══════════════════════════════════════════════════════════════════════
    // Test 1: rocSHMEM native float_sum_reduce (host-side API, float32)
    // This uses rocSHMEM's optimized internal reduction implementation
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("── Test 1: rocSHMEM Native float_sum_reduce (host API, float32) ──\n");
        printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }

    for (int nelem : sizes) {
        // Reset source
        HIP_CHECK(hipMemcpy(sym_fsrc, host_finit.data(), nelem * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(sym_fdst, host_finit.data(), nelem * sizeof(float), hipMemcpyHostToDevice));
        rocshmem_barrier_all();

        // Warmup
        for (int i = 0; i < warmup; i++) {
            rocshmem_ctx_float_sum_reduce(ctx, team, sym_fdst, sym_fsrc, nelem);
        }
        rocshmem_barrier_all();
        HIP_CHECK(hipDeviceSynchronize());

        // Timed
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            rocshmem_ctx_float_sum_reduce(ctx, team, sym_fdst, sym_fsrc, nelem);
        }
        rocshmem_barrier_all();
        HIP_CHECK(hipDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        double time_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_link_bw_gbps * 100.0;

        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n",
                   nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline);
        }
        results.push_back({"rocSHMEM_native_f32", nelem, 4, time_us, bus_bw, roofline});
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Test 2: Custom ring all-reduce (bf16, batch-invariant, per-element getmem)
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("\n── Test 2: Custom Ring All-Reduce (bf16, batch-invariant, getmem per elem) ──\n");
        printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }

    for (int nelem : sizes) {
        // Skip large sizes for naive kernel (per-element getmem is very slow)
        if (nelem > 262144) {
            if (rank == 0) printf("%12d %12s (skipped: too slow for per-elem getmem)\n", nelem, "---");
            continue;
        }

        HIP_CHECK(hipMemcpy(sym_src, host_bf16_init.data(), nelem * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
        rocshmem_barrier_all();

        for (int i = 0; i < warmup; i++) {
            launch_rocshmem_allreduce(sym_src, sym_dst, sym_src, sym_dst, sym_signals, nelem, team, 0);
        }
        rocshmem_barrier_all();
        HIP_CHECK(hipDeviceSynchronize());

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            launch_rocshmem_allreduce(sym_src, sym_dst, sym_src, sym_dst, sym_signals, nelem, team, 0);
        }
        rocshmem_barrier_all();
        HIP_CHECK(hipDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        double time_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
        double msg_bytes = (double)nelem * sizeof(hip_bfloat16);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_link_bw_gbps * 100.0;

        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n",
                   nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline);
        }
        results.push_back({"custom_ring_bf16", nelem, 2, time_us, bus_bw, roofline});
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Test 3: Custom butterfly all-reduce (bf16, batch-invariant, log2(N) steps)
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("\n── Test 3: Custom Butterfly All-Reduce (bf16, batch-invariant, log2 steps) ──\n");
        printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }

    for (int nelem : sizes) {
        if (nelem > 262144) {
            if (rank == 0) printf("%12d %12s (skipped: too slow for per-elem getmem)\n", nelem, "---");
            continue;
        }

        double total_us = 0;
        int actual_iters = 0;
        for (int i = 0; i < warmup + iters; i++) {
            // Reset sym_src (butterfly modifies in-place)
            HIP_CHECK(hipMemcpy(sym_src, host_bf16_init.data(), nelem * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
            rocshmem_barrier_all();
            HIP_CHECK(hipDeviceSynchronize());

            auto t0 = std::chrono::high_resolution_clock::now();
            launch_rocshmem_butterfly_allreduce(sym_src, sym_tmp, nelem, team, 0);
            rocshmem_barrier_all();
            HIP_CHECK(hipDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();

            if (i >= warmup) {
                total_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                actual_iters++;
            }
        }

        double time_us = total_us / actual_iters;
        double msg_bytes = (double)nelem * sizeof(hip_bfloat16);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_link_bw_gbps * 100.0;

        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n",
                   nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline);
        }
        results.push_back({"custom_butterfly_bf16", nelem, 2, time_us, bus_bw, roofline});
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("\n================================================================================\n");
        printf("SUMMARY — MI355X (gfx950) rocSHMEM All-Reduce\n");
        printf("================================================================================\n");
        printf("Peak IF link BW (roofline): %.0f GB/s bidirectional\n", peak_link_bw_gbps);
        printf("Bus BW formula: 2*(N-1)/N * msg_bytes / time\n\n");

        printf("%-25s %10s %10s %12s %12s %10s\n",
               "Kernel", "Dtype", "Elements", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(85, '-').c_str());
        for (auto& r : results) {
            printf("%-25s %7d B %10d %12.2f %12.3f %9.1f%%\n",
                   r.name, r.dtype_bytes, r.nelem, r.time_us, r.bw_gbps, r.roofline_pct);
        }
    }

    rocshmem_free(sym_fsrc);
    rocshmem_free(sym_fdst);
    rocshmem_free(sym_src);
    rocshmem_free(sym_dst);
    rocshmem_free(sym_tmp);
    rocshmem_free(sym_signals);

    rocshmem_ctx_destroy(ctx);
    rocshmem_finalize();
    MPI_Finalize();

    return 0;
}
