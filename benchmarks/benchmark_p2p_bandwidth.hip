// Measure raw P2P (hipMemcpy) bandwidth on MI355X to establish IF roofline
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <vector>
#include <mpi.h>

#define HIP_CHECK(cmd) do { \
    hipError_t err = cmd; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, npes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &npes);

    std::vector<size_t> sizes = {
        64*1024,         // 64 KB
        256*1024,        // 256 KB
        1024*1024,       // 1 MB
        4*1024*1024,     // 4 MB
        16*1024*1024,    // 16 MB
        64*1024*1024,    // 64 MB
        256*1024*1024,   // 256 MB
    };

    int warmup = 5;
    int iters = 10;

    // Allocate max buffer
    size_t max_size = sizes.back();

    // Allocate src on GPU 0, dst on GPU 1
    float* src_gpu0 = nullptr;
    float* dst_gpu1 = nullptr;

    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMalloc(&src_gpu0, max_size));

    HIP_CHECK(hipSetDevice(1));
    HIP_CHECK(hipMalloc(&dst_gpu1, max_size));

    // Initialize src with some data
    std::vector<float> host_data(max_size / sizeof(float), 1.0f);
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMemcpy(src_gpu0, host_data.data(), max_size, hipMemcpyHostToDevice));

    // Enable P2P
    HIP_CHECK(hipSetDevice(0));
    int can01 = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&can01, 0, 1));
    if (can01) HIP_CHECK(hipDeviceEnablePeerAccess(1, 0));

    HIP_CHECK(hipSetDevice(1));
    int can10 = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&can10, 1, 0));
    if (can10) HIP_CHECK(hipDeviceEnablePeerAccess(0, 0));

    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0) {
        printf("================================================================================\n");
        printf("MI355X Infinity Fabric P2P Bandwidth Measurement (GPUs 0 <-> 1)\n");
        printf("================================================================================\n\n");

        printf("── Unidirectional Copy (GPU 0 -> GPU 1) ──\n");
        printf("%12s %12s %12s\n", "Size", "Time(us)", "BW(GB/s)");
        printf("%s\n", std::string(45, '-').c_str());
    }

    for (size_t sz : sizes) {
        MPI_Barrier(MPI_COMM_WORLD);

        // Warmup - only rank 0 measures
        for (int w = 0; w < warmup; w++) {
            if (rank == 0) {
                HIP_CHECK(hipSetDevice(0));
                HIP_CHECK(hipMemcpy(dst_gpu1, src_gpu0, sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipDeviceSynchronize());
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }

        // Timed
        if (rank == 0) {
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();

            for (int it = 0; it < iters; it++) {
                HIP_CHECK(hipMemcpy(dst_gpu1, src_gpu0, sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipDeviceSynchronize());
            }

            auto t1 = std::chrono::high_resolution_clock::now();
            double elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
            double bw = (double)sz / (elapsed_us * 1e-6) / 1e9;

            const char* unit = sz >= 1024*1024 ? "MB" : "KB";
            double display_sz = sz >= 1024*1024 ? sz/(1024.0*1024) : sz/1024.0;
            printf("%10.1f %s %12.2f %12.3f\n", display_sz, unit, elapsed_us, bw);
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    // Bidirectional test: allocate src on GPU 1 too
    float* src_gpu1 = nullptr;
    float* dst_gpu0 = nullptr;

    HIP_CHECK(hipSetDevice(1));
    HIP_CHECK(hipMalloc(&src_gpu1, max_size));
    HIP_CHECK(hipMemcpy(src_gpu1, host_data.data(), max_size, hipMemcpyHostToDevice));

    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMalloc(&dst_gpu0, max_size));

    if (rank == 0) {
        printf("\n── Bidirectional Copy (GPU 0 -> GPU 1 and GPU 1 -> GPU 0 simultaneously) ──\n");
        printf("%12s %12s %12s %12s\n", "Size", "Time(us)", "BW(GB/s)", "Total BW");
        printf("%s\n", std::string(55, '-').c_str());
    }

    for (size_t sz : sizes) {
        MPI_Barrier(MPI_COMM_WORLD);

        // Warmup
        for (int w = 0; w < warmup; w++) {
            if (rank == 0) {
                HIP_CHECK(hipSetDevice(0));
                HIP_CHECK(hipMemcpy(dst_gpu1, src_gpu0, sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipDeviceSynchronize());
            }
            if (rank == 1) {
                HIP_CHECK(hipSetDevice(1));
                HIP_CHECK(hipMemcpy(dst_gpu0, src_gpu1, sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipDeviceSynchronize());
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }

        // Timed
        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipDeviceSynchronize());
        }
        if (rank == 1) {
            HIP_CHECK(hipSetDevice(1));
            HIP_CHECK(hipDeviceSynchronize());
        }

        auto t0 = std::chrono::high_resolution_clock::now();

        for (int it = 0; it < iters; it++) {
            if (rank == 0) {
                HIP_CHECK(hipMemcpy(dst_gpu1, src_gpu0, sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipDeviceSynchronize());
            }
            if (rank == 1) {
                HIP_CHECK(hipMemcpy(dst_gpu0, src_gpu1, sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipDeviceSynchronize());
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
        double bw = (double)sz / (elapsed_us * 1e-6) / 1e9;
        double total_bw = 2.0 * bw;

        if (rank == 0) {
            const char* unit = sz >= 1024*1024 ? "MB" : "KB";
            double display_sz = sz >= 1024*1024 ? sz/(1024.0*1024) : sz/1024.0;
            printf("%10.1f %s %12.2f %12.3f %12.3f\n", display_sz, unit, elapsed_us, bw, total_bw);
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    hipFree(src_gpu0);
    hipFree(dst_gpu1);
    hipFree(src_gpu1);
    hipFree(dst_gpu0);
    MPI_Finalize();
    return 0;
}
