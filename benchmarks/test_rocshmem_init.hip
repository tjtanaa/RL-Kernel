// Minimal rocSHMEM test
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <cstdio>

using namespace rocshmem;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, npes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &npes);

    hipSetDevice(rank);

    if (rank == 0) printf("Before rocshmem_init\n");
    rocshmem_init();
    if (rank == 0) printf("After rocshmem_init, my_pe=%d npes=%d\n", rocshmem_my_pe(), rocshmem_n_pes());

    if (rank == 0) printf("Before barrier\n");
    rocshmem_barrier_all();
    if (rank == 0) printf("After barrier\n");

    // Try rocshmem_ctx_create
    rocshmem_ctx_t ctx;
    if (rank == 0) printf("Before ctx_create\n");
    int rc = rocshmem_ctx_create(ROCSHMEM_CTX_SERIALIZED, &ctx);
    if (rank == 0) printf("After ctx_create, rc=%d\n", rc);

    // Allocate symmetric heap
    if (rank == 0) printf("Before malloc\n");
    float* sym = (float*)rocshmem_malloc(1024 * sizeof(float));
    if (rank == 0) printf("After malloc, sym=%p\n", sym);

    rocshmem_free(sym);
    rocshmem_ctx_destroy(ctx);
    rocshmem_finalize();
    MPI_Finalize();
    return 0;
}
