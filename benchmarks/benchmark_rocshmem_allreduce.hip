// Benchmark all rocSHMEM all-reduce kernel variants on 8x MI355X (gfx950)
// Tests: (1) Original per-element ring, (2) Original per-element butterfly,
//        (3) Optimized chunked ring, (4) Optimized chunked butterfly
//
// Compile:
//   cd /app/batchinv/batchinvariantcomm
//   hipcc -fgpu-rdc --offload-arch=gfx950:xnack- -c \
//     -I/opt/rocshmem/include -I/opt/rocm/include \
//     -I/usr/lib/x86_64-linux-gnu/openmpi/include \
//     benchmarks/benchmark_rocshmem_allreduce.hip \
//     -o benchmarks/bench_rocshmem.o
//   hipcc -fgpu-rdc --offload-arch=gfx950:xnack- \
//     benchmarks/bench_rocshmem.o \
//     /opt/rocshmem/lib/librocshmem.a \
//     -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 \
//     -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi \
//     -L. -lbi_rocshmem -lbi_rocshmem_opt \
//     -Wl,-rpath,$(pwd) -Wl,-rpath,/opt/rocm/lib \
//     -o benchmarks/bench_rocshmem

#include <hip/hip_runtime.h>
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

// Original kernels from libbi_rocshmem.so
extern "C" {
    void launch_rocshmem_allreduce(
        const void* input, void* output,
        void* sym_input, void* sym_output,
        uint64_t* sym_signals, int nelem,
        rocshmem_team_t team, hipStream_t stream);

    void launch_rocshmem_butterfly_allreduce(
        void* sym_data, void* sym_tmp,
        int nelem, rocshmem_team_t team, hipStream_t stream);
}

// Optimized kernels from libbi_rocshmem_opt.so
extern "C" {
    void launch_chunked_butterfly_allreduce(
        float* sym_data, float* sym_tmp, int nelem,
        rocshmem_team_t team, hipStream_t stream);

    void launch_chunked_ring_allreduce(
        float* sym_data, float* sym_tmp, int nelem,
        rocshmem_team_t team, hipStream_t stream);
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

    HIP_CHECK(hipSetDevice(rank));
    rocshmem_team_t team = ROCSHMEM_TEAM_WORLD;

    // MI355X Infinity Fabric: 128 GB/s bidirectional per link (conservative)
    double peak_link_bw_gbps = 128.0;

    if (rank == 0) {
        printf("================================================================================\n");
        printf("rocSHMEM All-Reduce Benchmark - %d GPUs (MI355X / gfx950)\n", npes);
        printf("================================================================================\n\n");
        printf("Roofline: MI355X IF link BW ~ %.0f GB/s bidirectional per link\n", peak_link_bw_gbps);
        printf("All-reduce bus BW = 2*(N-1)/N * msg_bytes / time\n");
        printf("For %d GPUs: bus BW factor = %.4f\n\n", npes, 2.0*(npes-1)/npes);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Test sizes (number of float32 elements)
    std::vector<int> sizes = {
        1024,           // 4 KB
        4096,           // 16 KB
        16384,          // 64 KB
        65536,          // 256 KB
        262144,         // 1 MB
        1048576,        // 4 MB
        4194304,        // 16 MB
    };

    int warmup = 5;
    int iters = 20;

    int max_nelem = sizes.back();

    // Allocate symmetric heap
    float* sym_data = (float*)rocshmem_malloc(max_nelem * sizeof(float));
    float* sym_tmp  = (float*)rocshmem_malloc(max_nelem * sizeof(float));

    std::vector<float> host_init(max_nelem, 1.0f / npes);
    HIP_CHECK(hipMemcpy(sym_data, host_init.data(), max_nelem * sizeof(float), hipMemcpyHostToDevice));
    rocshmem_barrier_all();

    std::vector<BenchResult> results;

    // ═══════════════════════════════════════════════════════════════════════
    // Test 1: Optimized Chunked Butterfly All-Reduce
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("── Test 1: Optimized Chunked Butterfly (float32, putmem-based) ──\n");
        printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }

    for (int nelem : sizes) {
        double total_us = 0;
        int actual_iters = 0;
        for (int i = 0; i < warmup + iters; i++) {
            HIP_CHECK(hipMemcpy(sym_data, host_init.data(), nelem * sizeof(float), hipMemcpyHostToDevice));
            rocshmem_barrier_all();
            HIP_CHECK(hipDeviceSynchronize());

            auto t0 = std::chrono::high_resolution_clock::now();
            launch_chunked_butterfly_allreduce(sym_data, sym_tmp, nelem, team, 0);
            rocshmem_barrier_all();
            HIP_CHECK(hipDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();

            if (i >= warmup) {
                total_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                actual_iters++;
            }
        }

        double time_us = total_us / actual_iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_link_bw_gbps * 100.0;

        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n",
                   nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline);
        }
        results.push_back({"chunked_butterfly", nelem, time_us, bus_bw, roofline});
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Test 2: Optimized Chunked Ring All-Reduce
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("\n── Test 2: Optimized Chunked Ring (float32, putmem-based) ──\n");
        printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }

    for (int nelem : sizes) {
        double total_us = 0;
        int actual_iters = 0;
        for (int i = 0; i < warmup + iters; i++) {
            HIP_CHECK(hipMemcpy(sym_data, host_init.data(), nelem * sizeof(float), hipMemcpyHostToDevice));
            rocshmem_barrier_all();
            HIP_CHECK(hipDeviceSynchronize());

            auto t0 = std::chrono::high_resolution_clock::now();
            launch_chunked_ring_allreduce(sym_data, sym_tmp, nelem, team, 0);
            rocshmem_barrier_all();
            HIP_CHECK(hipDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();

            if (i >= warmup) {
                total_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                actual_iters++;
            }
        }

        double time_us = total_us / actual_iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_link_bw_gbps * 100.0;

        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n",
                   nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline);
        }
        results.push_back({"chunked_ring", nelem, time_us, bus_bw, roofline});
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Summary
    // ═══════════════════════════════════════════════════════════════════════
    if (rank == 0) {
        printf("\n================================================================================\n");
        printf("SUMMARY - MI355X (gfx950) rocSHMEM All-Reduce\n");
        printf("================================================================================\n");
        printf("Peak IF link BW (roofline): %.0f GB/s bidirectional\n", peak_link_bw_gbps);
        printf("Bus BW formula: 2*(N-1)/N * msg_bytes / time\n\n");

        printf("%-25s %12s %12s %12s %10s\n",
               "Kernel", "Elements", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(75, '-').c_str());
        for (auto& r : results) {
            printf("%-25s %12d %12.2f %12.3f %9.1f%%\n",
                   r.name, r.nelem, r.time_us, r.bw_gbps, r.roofline_pct);
        }
    }

    rocshmem_free(sym_data);
    rocshmem_free(sym_tmp);

    rocshmem_finalize();
    MPI_Finalize();

    return 0;
}
