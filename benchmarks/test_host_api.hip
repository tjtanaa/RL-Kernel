// Test rocSHMEM host-side APIs (global putmem/getmem, no ctx)
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <cstdio>
#include <cstring>

using namespace rocshmem;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    rocshmem_init();

    int rank, npes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &npes);
    hipSetDevice(rank);

    if (rank == 0) printf("PE %d: Testing host-side putmem/getmem (%d PEs)\n", rank, npes);

    int nelem = 1024;

    // Allocate symmetric heap
    float* sym_buf = (float*)rocshmem_malloc(nelem * sizeof(float));
    if (rank == 0) printf("sym_buf = %p\n", sym_buf);

    // Initialize with rank value
    float* host_buf = new float[nelem];
    for (int i = 0; i < nelem; i++) host_buf[i] = (float)rank;
    hipMemcpy(sym_buf, host_buf, nelem * sizeof(float), hipMemcpyHostToDevice);

    rocshmem_barrier_all();
    if (rank == 0) printf("Step 1: Init done\n");

    // Test 1: Host-side putmem (global, no ctx)
    float* tmp = new float[nelem];
    for (int i = 0; i < nelem; i++) tmp[i] = 100.0f + rank;

    if (rank == 0) {
        int dest_pe = 1;
        printf("PE 0: putmem to PE %d...\n", dest_pe);
        rocshmem_putmem(sym_buf, tmp, nelem * sizeof(float), dest_pe);  // host putmem: dest on PE dest_pe
        rocshmem_quiet();
        printf("PE 0: putmem done\n");
    }

    rocshmem_barrier_all();

    // Check what PE 1 received
    if (rank == 1) {
        float* check = new float[nelem];
        hipMemcpy(check, sym_buf, nelem * sizeof(float), hipMemcpyDeviceToHost);
        printf("PE 1: sym_buf[0] = %.1f (expected 100.0 from PE 0)\n", check[0]);
        delete[] check;
    }

    // Test 2: Host-side getmem
    rocshmem_barrier_all();
    if (rank == 0) {
        float src_val = 0;
        printf("PE 0: getmem from PE 1...\n");
        rocshmem_getmem(&src_val, sym_buf, sizeof(float), 1);  // get 1 float from PE 1
        rocshmem_quiet();
        printf("PE 0: got value = %.1f from PE 1 (expected 1.0)\n", src_val);
    }

    rocshmem_barrier_all();

    delete[] tmp;
    delete[] host_buf;
    rocshmem_free(sym_buf);

    rocshmem_finalize();
    MPI_Finalize();
    return 0;
}
