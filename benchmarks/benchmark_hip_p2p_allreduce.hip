// HIP P2P-based all-reduce benchmark for MI355X (gfx950)
// Uses direct GPU-to-GPU memory copies via hipMemcpyPeerAsync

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
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define MPI_CHECK(cmd) do { \
    int err = cmd; \
    if (err != MPI_SUCCESS) { \
        fprintf(stderr, "MPI error at %s:%d\n", __FILE__, __LINE__); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

// Ring all-reduce using HIP P2P memory copies
// Algorithm: 2*(N-1) steps, each step transfers msg_bytes/N
__global__ void hip_p2p_ring_allreduce(
    float* __restrict__ data,
    float* __restrict__ peer_data,
    int nelem,
    int rank,
    int world_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // Phase 1: Reduce-scatter (N-1 steps)
    for (int step = 0; step < world_size - 1; step++) {
        int send_chunk = (rank - step + world_size) % world_size;
        int recv_chunk = (rank - step - 1 + world_size) % world_size;

        int send_offset = send_chunk * (nelem / world_size);
        int recv_offset = recv_chunk * (nelem / world_size);
        int chunk_size = nelem / world_size;

        // Accumulate: data[recv_offset] += peer_data[recv_offset]
        for (int i = tid; i < chunk_size; i += stride) {
            data[recv_offset + i] += peer_data[recv_offset + i];
        }
        __syncthreads();
    }

    // Phase 2: All-gather (N-1 steps)
    for (int step = 0; step < world_size - 1; step++) {
        int recv_chunk = (rank - step + world_size) % world_size;
        int recv_offset = recv_chunk * (nelem / world_size);
        int chunk_size = nelem / world_size;

        // Copy from peer: data[recv_offset] = peer_data[recv_offset]
        for (int i = tid; i < chunk_size; i += stride) {
            data[recv_offset + i] = peer_data[recv_offset + i];
        }
        __syncthreads();
    }
}

int main(int argc, char** argv) {
    MPI_CHECK(MPI_Init(&argc, &argv));

    int rank, world_size;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size));

    // Use local rank to select GPU (remapped by HIP_VISIBLE_DEVICES)
    int gpu_id = rank;
    HIP_CHECK(hipSetDevice(gpu_id));

    // Print header
    if (rank == 0) {
        printf("================================================================================\n");
        printf("HIP P2P All-Reduce Benchmark — %d GPUs (MI355X / gfx950)\n", world_size);
        printf("================================================================================\n\n");
        printf("Roofline: MI355X Infinity Fabric ~ 128 GB/s bidirectional per link\n");
        printf("Bus BW formula: 2*(N-1)/N * msg_bytes / time\n\n");
        printf("%12s %12s %12s %12s %12s\n",
               "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
        printf("%s\n", std::string(65, '-').c_str());
    }

    // Test sizes
    std::vector<int> sizes = {
        1024,           // 4 KB
        4096,           // 16 KB
        16384,          // 64 KB
        65536,          // 256 KB
        262144,         // 1 MB
        1048576,        // 4 MB
        4194304,        // 16 MB
    };

    int warmup = 5;
    int iters = 20;
    double peak_bw_gbps = 128.0;  // MI355X IF bidirectional

    // Allocate buffers on each GPU
    std::vector<float*> data(world_size);
    std::vector<float*> peer_data(world_size);

    for (int i = 0; i < world_size; i++) {
        HIP_CHECK(hipSetDevice(i));
        HIP_CHECK(hipMalloc(&data[i], sizes.back() * sizeof(float)));
        HIP_CHECK(hipMalloc(&peer_data[i], sizes.back() * sizeof(float)));

        // Initialize with rank value
        std::vector<float> host_init(sizes.back(), (float)i);
        HIP_CHECK(hipMemcpy(data[i], host_init.data(), sizes.back() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(peer_data[i], host_init.data(), sizes.back() * sizeof(float), hipMemcpyHostToDevice));
    }

    // Enable P2P access
    for (int i = 0; i < world_size; i++) {
        HIP_CHECK(hipSetDevice(i));
        for (int j = 0; j < world_size; j++) {
            if (i != j) {
                int can_access = 0;
                HIP_CHECK(hipDeviceCanAccessPeer(&can_access, i, j));
                if (can_access) {
                    HIP_CHECK(hipDeviceEnablePeerAccess(j, 0));
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Benchmark each size
    for (int nelem : sizes) {
        // Reset data
        for (int i = 0; i < world_size; i++) {
            HIP_CHECK(hipSetDevice(i));
            std::vector<float> host_init(nelem, (float)i);
            HIP_CHECK(hipMemcpy(data[i], host_init.data(), nelem * sizeof(float), hipMemcpyHostToDevice));
        }

        // Warmup
        for (int w = 0; w < warmup; w++) {
            for (int step = 0; step < 2 * (world_size - 1); step++) {
                int send_rank = (rank - step / 2 + world_size) % world_size;
                int recv_rank = (rank - step / 2 - 1 + world_size) % world_size;

                int chunk_offset = send_rank * (nelem / world_size);
                int chunk_size = nelem / world_size;

                // Copy data[send_rank][chunk_offset] -> peer_data[recv_rank][chunk_offset]
                HIP_CHECK(hipMemcpyPeerAsync(
                    peer_data[recv_rank] + chunk_offset,
                    recv_rank,
                    data[send_rank] + chunk_offset,
                    send_rank,
                    chunk_size * sizeof(float),
                    0
                ));
            }
            HIP_CHECK(hipDeviceSynchronize());

            // Launch kernel to accumulate
            HIP_CHECK(hipSetDevice(rank));
            hip_p2p_ring_allreduce<<<256, 256>>>(data[rank], peer_data[rank], nelem, rank, world_size);
            HIP_CHECK(hipDeviceSynchronize());
        }

        MPI_Barrier(MPI_COMM_WORLD);

        // Timed runs
        auto start = std::chrono::high_resolution_clock::now();

        for (int it = 0; it < iters; it++) {
            // Reset data
            for (int i = 0; i < world_size; i++) {
                HIP_CHECK(hipSetDevice(i));
                std::vector<float> host_init(nelem, (float)i);
                HIP_CHECK(hipMemcpy(data[i], host_init.data(), nelem * sizeof(float), hipMemcpyHostToDevice));
            }

            // Ring all-reduce
            for (int step = 0; step < 2 * (world_size - 1); step++) {
                int send_rank = (rank - step / 2 + world_size) % world_size;
                int recv_rank = (rank - step / 2 - 1 + world_size) % world_size;

                int chunk_offset = send_rank * (nelem / world_size);
                int chunk_size = nelem / world_size;

                HIP_CHECK(hipMemcpyPeerAsync(
                    peer_data[recv_rank] + chunk_offset,
                    recv_rank,
                    data[send_rank] + chunk_offset,
                    send_rank,
                    chunk_size * sizeof(float),
                    0
                ));
            }
            HIP_CHECK(hipDeviceSynchronize());

            HIP_CHECK(hipSetDevice(rank));
            hip_p2p_ring_allreduce<<<256, 256>>>(data[rank], peer_data[rank], nelem, rank, world_size);
            HIP_CHECK(hipDeviceSynchronize());
        }

        MPI_Barrier(MPI_COMM_WORLD);
        auto end = std::chrono::high_resolution_clock::now();

        double elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / (double)iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (world_size - 1) / world_size * msg_bytes / (elapsed_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_bw_gbps * 100.0;

        if (rank == 0) {
            printf("%12d %12.1f %12.2f %12.3f %11.1f%%\n",
                   nelem, msg_bytes / 1024.0, elapsed_us, bus_bw, roofline);
        }
    }

    // Cleanup
    for (int i = 0; i < world_size; i++) {
        HIP_CHECK(hipFree(data[i]));
        HIP_CHECK(hipFree(peer_data[i]));
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
