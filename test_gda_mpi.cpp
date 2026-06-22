// Test rocSHMEM GDA backend with MPI
// GDA uses XGMI/RDMA directly via libfabric, bypassing IPC
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <stdio.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    // Set GDA backend BEFORE rocshmem_init
    setenv("ROCSHMEM_GDA", "1", 1);
    setenv("ROCSHMEM_DISABLE_MIXED_IPC", "1", 1);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Use GPUs 4-7 only
    int gpu_id = rank + 4;
    hipSetDevice(gpu_id);
    
    if (rank == 0) {
        printf("================================================================================\n");
        printf("Testing rocSHMEM GDA Backend (XGMI/RDMA via libfabric)\n");
        printf("================================================================================\n");
        printf("Environment: ROCSHMEM_GDA=1, ROCSHMEM_DISABLE_MIXED_IPC=1\n");
        printf("GPUs: %d processes on GPUs 4-%d\n\n", size, 4 + size - 1);
    }
    
    // Initialize rocSHMEM with GDA backend
    rocshmem::rocshmem_init();
    
    int pe = rocshmem::rocshmem_my_pe();
    int npes = rocshmem::rocshmem_n_pes();
    
    printf("PE %d: Initialized (npes=%d)\n", pe, npes);
    
    // Simple barrier test
    rocshmem::rocshmem_barrier_all();
    printf("PE %d: Barrier passed\n", pe);
    
    // Allocate symmetric heap
    size_t n = 1024;
    int* src = (int*)rocshmem::rocshmem_malloc(n * sizeof(int));
    int* dst = (int*)rocshmem::rocshmem_malloc(n * sizeof(int));
    
    // Initialize
    for (size_t i = 0; i < n; i++) {
        src[i] = pe;
        dst[i] = 0;
    }
    
    // Test put/get operations
    if (pe == 0) {
        printf("\nPE 0: Testing put/get operations...\n");
        rocshmem::rocshmem_int_put(dst, src, n, 1);  // Put to PE 1
        rocshmem::rocshmem_quiet();
        printf("PE 0: Put completed\n");
    }
    
    rocshmem::rocshmem_barrier_all();
    
    if (pe == 1) {
        printf("PE 1: Received data[0] = %d (expected 0)\n", dst[0]);
    }
    
    // Cleanup
    rocshmem::rocshmem_free(src);
    rocshmem::rocshmem_free(dst);
    
    rocshmem::rocshmem_finalize();
    MPI_Finalize();
    
    if (rank == 0) {
        printf("\n================================================================================\n");
        printf("GDA Backend Test Complete\n");
        printf("================================================================================\n");
    }
    
    return 0;
}
