#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
using namespace rocshmem;

#define CHECK_HIP(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err), __FILE__, __LINE__); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    if (size != 4) {
        if (rank == 0) fprintf(stderr, "This test requires exactly 4 processes\n");
        MPI_Finalize();
        return 1;
    }
    
    // Set GPU
    int gpu_id = rank + 4;
    CHECK_HIP(hipSetDevice(gpu_id));
    
    // Print environment variables being used
    if (rank == 0) {
        printf("================================================================================\n");
        printf("Testing rocSHMEM GDA Backend (XGMI/RDMA via libfabric)\n");
        printf("================================================================================\n");
        printf("Environment variables:\n");
        
        const char *vars[] = {
            "ROCSHMEM_GDA",
            "ROCSHMEM_RO", 
            "ROCSHMEM_DISABLE_MIXED_IPC",
            "FI_PROVIDER",
            "FI_VERBS_PREFER_XRC",
            NULL
        };
        
        for (int i = 0; vars[i] != NULL; i++) {
            const char *val = getenv(vars[i]);
            printf("  %s = %s\n", vars[i], val ? val : "(not set)");
        }
        printf("\n");
    }
    
    // Initialize rocSHMEM
    rocshmem_init();
    
    int pe = rocshmem_my_pe();
    int npes = rocshmem_n_pes();
    
    printf("PE %d initialized (npes=%d)\n", pe, npes);
    fflush(stdout);
    
    // Barrier
    rocshmem_barrier_all();
    
    if (rank == 0) printf("Barrier passed\n\n");
    
    // Simple test: allocate symmetric memory and do put/get
    int *src = (int*)rocshmem_malloc(sizeof(int) * 1024);
    int *dst = (int*)rocshmem_malloc(sizeof(int) * 1024);
    
    // Initialize
    for (int i = 0; i < 1024; i++) {
        src[i] = rank;
        dst[i] = -1;
    }
    
    rocshmem_barrier_all();
    
    // Put test
    if (rank == 0) {
        printf("PE 0: Putting data to PE 1...\n");
        rocshmem_int_put(dst, src, 1024, 1);
        rocshmem_quiet();
        printf("PE 0: Put complete\n\n");
    }
    
    rocshmem_barrier_all();
    
    // Check result
    if (rank == 1) {
        printf("PE 1: Received data[0] = %d (expected 0)\n", dst[0]);
        if (dst[0] == 0) {
            printf("PE 1: SUCCESS - GDA backend is working!\n");
        } else {
            printf("PE 1: FAILED - data not received correctly\n");
        }
    }
    
    rocshmem_barrier_all();
    
    // Cleanup
    rocshmem_free(src);
    rocshmem_free(dst);
    
    rocshmem_finalize();
    
    if (rank == 0) {
        printf("\n================================================================================\n");
        printf("Test complete\n");
        printf("================================================================================\n");
    }
    
    MPI_Finalize();
    return 0;
}
