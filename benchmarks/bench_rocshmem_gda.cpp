#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>

using namespace rocshmem;

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    hipSetDevice(rank % 8);
    
    rocshmem_init();
    int pe = rocshmem_my_pe();
    int npes = rocshmem_n_pes();
    
    if (pe == 0) {
        printf("rocSHMEM GDA All-Reduce Benchmark\n");
        printf("PEs: %d\n", npes);
        printf("%-12s %-12s %-12s %-12s\n", "Size(KB)", "Time(us)", "BW(GB/s)", "AlgoBW(GB/s)");
    }
    
    // Create a host context for the reduce
    rocshmem_ctx_t ctx;
    rocshmem_ctx_create(0, &ctx);
    
    // Test different message sizes
    std::vector<size_t> sizes = {1024, 4096, 16384, 65536, 262144, 1048576, 4194304};
    int warmup = 5, iters = 20;
    
    for (auto n : sizes) {
        size_t bytes = n * sizeof(float);
        float *src = (float*)rocshmem_malloc(bytes);
        float *dst = (float*)rocshmem_malloc(bytes);
        
        // Initialize
        std::vector<float> h(n, 1.0f);
        hipMemcpy(src, h.data(), bytes, hipMemcpyHostToDevice);
        hipMemcpy(dst, h.data(), bytes, hipMemcpyHostToDevice);
        rocshmem_barrier_all();
        
        // Warmup
        for (int i = 0; i < warmup; i++) {
            rocshmem_ctx_float_sum_reduce(ctx, ROCSHMEM_TEAM_WORLD, dst, src, n);
        }
        rocshmem_barrier_all();
        
        // Timed
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            rocshmem_ctx_float_sum_reduce(ctx, ROCSHMEM_TEAM_WORLD, dst, src, n);
            rocshmem_barrier_all();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        
        double us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
        double bw = bytes / us / 1000.0;  // GB/s per PE
        double algo_bw = bw * (2.0 * (npes - 1) / npes);  // Algorithmic BW
        
        if (pe == 0) {
            printf("%-12zu %-12.1f %-12.3f %-12.3f\n", n * sizeof(float) / 1024, us, bw, algo_bw);
        }
        
        rocshmem_free(src);
        rocshmem_free(dst);
    }
    
    rocshmem_finalize();
    MPI_Finalize();
    return 0;
}
