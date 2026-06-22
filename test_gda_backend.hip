#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.h>
#include <mpi.h>
#include <iostream>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    // Force GDA backend
    setenv("ROCSHMEM_GDA", "1", 1);
    setenv("ROCSHMEM_DISABLE_MIXED_IPC", "1", 1);
    
    rocshmem_init();
    
    int pe = rocshmem_my_pe();
    int npes = rocshmem_n_pes();
    
    if (pe == 0) {
        std::cout << "GDA Backend test: " << npes << " PEs" << std::endl;
    }
    
    // Simple allreduce test
    int* src = (int*)rocshmem_malloc(sizeof(int));
    int* dst = (int*)rocshmem_malloc(sizeof(int));
    
    *src = pe;
    rocshmem_barrier_all();
    rocshmem_int_sum_reduce_wg(dst, src, 1);
    
    if (pe == 0) {
        int expected = npes * (npes - 1) / 2;
        std::cout << "Result: " << *dst << ", Expected: " << expected << std::endl;
    }
    
    rocshmem_free(src);
    rocshmem_free(dst);
    rocshmem_finalize();
    MPI_Finalize();
    return 0;
}
