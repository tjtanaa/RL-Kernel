// Benchmark rocSHMEM all-reduce with GDA backend (uses XGMI/RDMA directly)
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <stdio.h>
#include <chrono>

#define CHECK_ROCSHMEM(call) \
    do { \
        int err = call; \
        if (err != 0) { \
            fprintf(stderr, "rocSHMEM error %d at %s:%d\n", err, __FILE__, __LINE__); \
            MPI_Abort(MPI_COMM_WORLD, 1); \
        } \
    } while(0)

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    // Enable GDA backend (uses XGMI/RDMA directly, not IPC)
    setenv("ROCSHMEM_GDA", "1", 1);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Use GPUs 4-7 only
    int gpu_id = rank + 4;
    hipSetDevice(gpu_id);
    
    rocshmem_init();
    
    if (rank == 0) {
        printf("================================================================================\n");
        printf("rocSHMEM All-Reduce Benchmark with GDA Backend (XGMI/RDMA) — %d GPUs\n", size);
        printf("================================================================================\n\n");
        printf("Backend: GDA (GPU Direct Async, uses XGMI/RDMA directly)\n");
        printf("Roofline: MI355X Infinity Fabric ~ 61 GB/s unidirectional per link\n\n");
        printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }
    
    // Test sizes
    int sizes[] = {1024, 4096, 16384, 65536, 262144, 1048576, 4194304};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);
    
    int warmup = 5;
    int iters = 20;
    
    for (int s = 0; s < num_sizes; s++) {
        int nelem = sizes[s];
        
        // Allocate on GPU
        float* d_src;
        float* d_dst;
        hipMalloc(&d_src, nelem * sizeof(float));
        hipMalloc(&d_dst, nelem * sizeof(float));
        
        // Initialize
        float* h_init = new float[nelem];
        for (int i = 0; i < nelem; i++) h_init[i] = (float)rank;
        hipMemcpy(d_src, h_init, nelem * sizeof(float), hipMemcpyHostToDevice);
        
        rocshmem_barrier_all();
        
        // Warmup
        for (int w = 0; w < warmup; w++) {
            rocshmem_float_allreduce_sum_wg(d_dst, d_src, nelem);
        }
        rocshmem_barrier_all();
        
        // Timed runs
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; i++) {
            rocshmem_float_allreduce_sum_wg(d_dst, d_src, nelem);
        }
        rocshmem_barrier_all();
        auto end = std::chrono::high_resolution_clock::now();
        
        double elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / (double)iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (size - 1) / size * msg_bytes / (elapsed_us * 1e-6) / 1e9;
        double roofline = bus_bw / 61.0 * 100.0;  // MI355X IF unidirectional
        
        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n", 
                   nelem, msg_bytes / 1024.0, elapsed_us, bus_bw, roofline);
        }
        
        hipFree(d_src);
        hipFree(d_dst);
        delete[] h_init;
    }
    
    rocshmem_finalize();
    MPI_Finalize();
    return 0;
}
