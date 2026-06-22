// Test rocSHMEM GDA backend - skip broken ctx_create, use host-side putmem
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <chrono>

using namespace rocshmem;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, npes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &npes);
    hipSetDevice(rank);

    rocshmem_init();

    if (rank == 0) {
        printf("================================================================================\n");
        printf("rocSHMEM GDA Backend Test (%d PEs)\n", npes);
        printf("================================================================================\n\n");
    }

    // Allocate symmetric heap
    int nelem = 1024 * 1024;  // 4 MB
    float* sym_buf = (float*)rocshmem_malloc(nelem * sizeof(float));
    if (sym_buf == nullptr) {
        fprintf(stderr, "PE %d: rocshmem_malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Initialize with rank value
    float* host_buf = new float[nelem];
    for (int i = 0; i < nelem; i++) host_buf[i] = (float)rank;
    hipMemcpy(sym_buf, host_buf, nelem * sizeof(float), hipMemcpyHostToDevice);

    rocshmem_barrier_all();
    if (rank == 0) printf("Step 1: Symmetric heap allocated, barrier passed\n");

    // Test host-side putmem (should use GDA/XGMI)
    std::vector<int> sizes = {1024, 4096, 16384, 65536, 262144, 1048576};
    int warmup = 5;
    int iters = 20;

    if (rank == 0) {
        printf("\n── Host-side rocshmem_put (GDA/XGMI path) ──\n");
        printf("%12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BW(GB/s)");
        printf("%s\n", std::string(50, '-').c_str());
    }

    for (int nelem_test : sizes) {
        // Reset
        for (int i = 0; i < nelem_test; i++) host_buf[i] = (float)rank;
        hipMemcpy(sym_buf, host_buf, nelem_test * sizeof(float), hipMemcpyHostToDevice);
        rocshmem_barrier_all();

        // Warmup
        for (int w = 0; w < warmup; w++) {
            if (rank == 0) {
                float* tmp = new float[nelem_test];
                for (int i = 0; i < nelem_test; i++) tmp[i] = 42.0f;
                rocshmem_putmem(sym_buf, tmp, nelem_test * sizeof(float), 1);
                rocshmem_quiet();
                delete[] tmp;
            }
            rocshmem_barrier_all();
        }

        // Timed
        rocshmem_barrier_all();
        if (rank == 0) {
            float* tmp = new float[nelem_test];
            for (int i = 0; i < nelem_test; i++) tmp[i] = 42.0f;

            auto t0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < iters; it++) {
                rocshmem_putmem(sym_buf, tmp, nelem_test * sizeof(float), 1);
                rocshmem_quiet();
            }
            auto t1 = std::chrono::high_resolution_clock::now();

            double elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / (double)iters;
            double bw = (double)(nelem_test * sizeof(float)) / (elapsed_us * 1e-6) / 1e9;

            printf("%12d %12.1f %12.2f %12.3f\n",
                   nelem_test, nelem_test * sizeof(float) / 1024.0, elapsed_us, bw);
            delete[] tmp;
        }
        rocshmem_barrier_all();
    }

    // Verify correctness
    if (rank == 1) {
        float* check = new float[16];
        hipMemcpy(check, sym_buf, 16 * sizeof(float), hipMemcpyDeviceToHost);
        if (rank == 1) printf("\nPE 1: sym_buf[0] = %.1f (expected 42.0 from PE 0)\n", check[0]);
        delete[] check;
    }

    rocshmem_barrier_all();
    rocshmem_free(sym_buf);
    delete[] host_buf;
    rocshmem_finalize();
    MPI_Finalize();

    if (rank == 0) {
        printf("\n================================================================================\n");
        printf("GDA Backend Test Complete\n");
        printf("================================================================================\n");
    }
    return 0;
}
