// Test original kernels (ring and butterfly) from libbi_rocshmem.so
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocshmem/rocshmem.hpp>
#include <mpi.h>
#include <cstdio>
#include <chrono>

using namespace rocshmem;

extern "C" {
    void launch_rocshmem_butterfly_allreduce(
        void* sym_data, void* sym_tmp,
        int nelem, rocshmem_team_t team, hipStream_t stream);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    rocshmem_init();

    int rank, npes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &npes);
    hipSetDevice(rank);

    rocshmem_team_t team = ROCSHMEM_TEAM_WORLD;

    if (rank == 0) printf("Testing original butterfly kernel with %d GPUs\n", npes);

    int nelem = 1024;
    hip_bfloat16* sym_data = (hip_bfloat16*)rocshmem_malloc(nelem * sizeof(hip_bfloat16));
    hip_bfloat16* sym_tmp  = (hip_bfloat16*)rocshmem_malloc(nelem * sizeof(hip_bfloat16));

    // Initialize: each PE contributes rank+1
    hip_bfloat16* host = new hip_bfloat16[nelem];
    for (int i = 0; i < nelem; i++) {
        float val = (float)(rank + 1);
        unsigned u; memcpy(&u, &val, 4);
        unsigned rounding = ((u >> 16) & 1) + 0x7FFF;
        host[i] = hip_bfloat16((short)((u + rounding) >> 16));
    }
    hipMemcpy(sym_data, host, nelem * sizeof(hip_bfloat16), hipMemcpyHostToDevice);
    rocshmem_barrier_all();

    if (rank == 0) printf("Launching butterfly kernel (nelem=%d)...\n", nelem);

    hipError_t err;
    launch_rocshmem_butterfly_allreduce(sym_data, sym_tmp, nelem, team, 0);
    err = hipDeviceSynchronize();

    if (err != hipSuccess) {
        printf("PE %d: kernel failed: %s\n", rank, hipGetErrorString(err));
    } else {
        // Verify: expected sum = sum(1..npes) = npes*(npes+1)/2
        hip_bfloat16* result = new hip_bfloat16[nelem];
        hipMemcpy(result, sym_data, nelem * sizeof(hip_bfloat16), hipMemcpyDeviceToHost);
        float expected = 0;
        for (int p = 0; p < npes; p++) expected += (float)(p + 1);
        float got;
        unsigned u = (unsigned)(unsigned short)result[0].data << 16;
        memcpy(&got, &u, 4);

        if (rank == 0) {
            printf("Expected: %.1f, Got: %.1f, Match: %s\n", expected, got,
                   fabsf(expected - got) < 1.0f ? "YES" : "NO");
        }
        delete[] result;
    }

    delete[] host;
    rocshmem_free(sym_data);
    rocshmem_free(sym_tmp);

    rocshmem_finalize();
    MPI_Finalize();
    return 0;
}
