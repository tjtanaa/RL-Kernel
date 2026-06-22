// XGMI All-Reduce Benchmark for MI355X (gfx950)
// Single-process orchestrator: allocates on all GPUs, does copies from one process
// This avoids cross-process P2P pointer issues with HIP_VISIBLE_DEVICES

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>
#include <cmath>

#define HIP_CHECK(cmd) do { \
    hipError_t err = cmd; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err), __FILE__, __LINE__); \
        return 1; \
    } \
} while(0)

__global__ void reduce_n_copies(float* __restrict__ output,
                                const float* __restrict__ scratch,
                                int nelem, int npes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nelem) return;
    float sum = 0;
    for (int p = 0; p < npes; p++) {
        sum += scratch[p * nelem + idx];
    }
    output[idx] = sum;
}

__global__ void add_kernel(float* __restrict__ dst,
                           const float* __restrict__ src,
                           int nelem) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nelem) return;
    dst[idx] += src[idx];
}

int main(int argc, char** argv) {
    int npes = 4;
    // Physical GPU IDs: 4,5,6,7
    std::vector<int> gpu_ids = {4, 5, 6, 7};

    // Set device to first GPU for orchestration
    HIP_CHECK(hipSetDevice(gpu_ids[0]));

    // Enable P2P access from GPU 0 to all others
    for (int i = 0; i < npes; i++) {
        for (int j = 0; j < npes; j++) {
            if (i != j) {
                int can = 0;
                HIP_CHECK(hipSetDevice(gpu_ids[i]));
                HIP_CHECK(hipDeviceCanAccessPeer(&can, gpu_ids[i], gpu_ids[j]));
                if (can) {
                    hipError_t err = hipDeviceEnablePeerAccess(gpu_ids[j], 0);
                    // Ignore "already enabled" errors
                    if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
                        fprintf(stderr, "P2P enable %d->%d failed: %s\n", gpu_ids[i], gpu_ids[j], hipGetErrorString(err));
                    }
                }
            }
        }
    }
    HIP_CHECK(hipSetDevice(gpu_ids[0]));

    printf("================================================================================\n");
    printf("XGMI All-Reduce Benchmark - %d GPUs (MI355X / gfx950)\n", npes);
    printf("================================================================================\n");
    printf("GPUs: %d,%d,%d,%d (physical IDs)\n", gpu_ids[0], gpu_ids[1], gpu_ids[2], gpu_ids[3]);
    printf("Transport: hipMemcpyPeerAsync (XGMI direct GPU-to-GPU)\n");
    printf("Roofline: ~61 GB/s unidirectional per XGMI link\n");
    printf("Bus BW formula: 2*(N-1)/N * msg_bytes / time\n\n");

    std::vector<int> sizes = {1024, 4096, 16384, 65536, 262144, 1048576, 4194304};
    int max_nelem = sizes.back();
    int warmup = 10, iters = 30;
    double peak_bw = 61.0;

    hipStream_t streams[4];
    for (int i = 0; i < npes; i++) {
        HIP_CHECK(hipSetDevice(gpu_ids[i]));
        HIP_CHECK(hipStreamCreate(&streams[i]));
    }
    HIP_CHECK(hipSetDevice(gpu_ids[0]));

    // ═══════════════════════════════════════════════════════════════════
    // Raw XGMI Copy Bandwidth (point-to-point, all pairs)
    // ═══════════════════════════════════════════════════════════════════
    printf("── Raw XGMI Copy Bandwidth (all pairs) ──\n");
    printf("%8s %8s %12s %12s\n", "Src GPU", "Dst GPU", "Time(us)", "BW(GB/s)");
    printf("%s\n", std::string(45, '-').c_str());

    float* bufs[4];
    for (int i = 0; i < npes; i++) {
        HIP_CHECK(hipSetDevice(gpu_ids[i]));
        HIP_CHECK(hipMalloc(&bufs[i], max_nelem * sizeof(float)));
        std::vector<float> h(max_nelem, 1.0f);
        HIP_CHECK(hipMemcpy(bufs[i], h.data(), max_nelem * sizeof(float), hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipSetDevice(gpu_ids[0]));

    // Test 16 MB copy for all pairs
    {
        int nelem = 4194304;
        size_t bytes = nelem * sizeof(float);
        for (int src = 0; src < npes; src++) {
            for (int dst = 0; dst < npes; dst++) {
                if (src == dst) continue;
                // Warmup
                for (int w = 0; w < 5; w++) {
                    HIP_CHECK(hipSetDevice(gpu_ids[src]));
                    HIP_CHECK(hipMemcpyPeerAsync(bufs[dst], gpu_ids[dst], bufs[src], gpu_ids[src], bytes, streams[src]));
                    HIP_CHECK(hipStreamSynchronize(streams[src]));
                }
                // Timed
                HIP_CHECK(hipSetDevice(gpu_ids[src]));
                hipEvent_t start, stop;
                HIP_CHECK(hipEventCreate(&start));
                HIP_CHECK(hipEventCreate(&stop));
                HIP_CHECK(hipEventRecord(start, streams[src]));
                for (int i = 0; i < iters; i++) {
                    HIP_CHECK(hipMemcpyPeerAsync(bufs[dst], gpu_ids[dst], bufs[src], gpu_ids[src], bytes, streams[src]));
                }
                HIP_CHECK(hipEventRecord(stop, streams[src]));
                HIP_CHECK(hipEventSynchronize(stop));
                float ms;
                HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
                double time_us = ms * 1000.0 / iters;
                double bw = bytes / (time_us * 1e-6) / 1e9;
                printf("%8d %8d %12.2f %12.3f\n", gpu_ids[src], gpu_ids[dst], time_us, bw);
                HIP_CHECK(hipEventDestroy(start));
                HIP_CHECK(hipEventDestroy(stop));
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // All-Gather + GPU Reduce All-Reduce
    // Each PE writes its data to scratch on all other PEs, then reduces locally
    // ═══════════════════════════════════════════════════════════════════
    printf("\n── All-Gather + GPU Reduce All-Reduce ──\n");
    printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
    printf("%s\n", std::string(65, '-').c_str());

    // Allocate per-GPU buffers
    float* sendbufs[4];
    float* recvbufs[4];
    float* scratches[4];  // Each GPU has scratch for npes copies
    for (int i = 0; i < npes; i++) {
        HIP_CHECK(hipSetDevice(gpu_ids[i]));
        HIP_CHECK(hipMalloc(&sendbufs[i], max_nelem * sizeof(float)));
        HIP_CHECK(hipMalloc(&recvbufs[i], max_nelem * sizeof(float)));
        HIP_CHECK(hipMalloc(&scratches[i], (size_t)npes * max_nelem * sizeof(float)));
    }
    HIP_CHECK(hipSetDevice(gpu_ids[0]));

    for (int nelem : sizes) {
        size_t bytes = nelem * sizeof(float);
        std::vector<float> h_send(nelem, 1.0f / npes);

        // Init all sendbufs
        for (int i = 0; i < npes; i++) {
            HIP_CHECK(hipSetDevice(gpu_ids[i]));
            HIP_CHECK(hipMemcpy(sendbufs[i], h_send.data(), bytes, hipMemcpyHostToDevice));
        }
        HIP_CHECK(hipSetDevice(gpu_ids[0]));
        HIP_CHECK(hipDeviceSynchronize());

        double total_us = 0;
        int actual_iters = 0;

        for (int it = 0; it < warmup + iters; it++) {
            // Re-init
            for (int i = 0; i < npes; i++) {
                HIP_CHECK(hipSetDevice(gpu_ids[i]));
                HIP_CHECK(hipMemcpy(sendbufs[i], h_send.data(), bytes, hipMemcpyHostToDevice));
            }
            HIP_CHECK(hipSetDevice(gpu_ids[0]));
            HIP_CHECK(hipDeviceSynchronize());

            auto t0 = std::chrono::high_resolution_clock::now();

            // Step 1: All-gather - each PE i writes sendbufs[i] to scratches[j][i*nelem] for all j!=i
            for (int src = 0; src < npes; src++) {
                for (int dst = 0; dst < npes; dst++) {
                    if (src == dst) {
                        // Local copy to own scratch slot
                        HIP_CHECK(hipSetDevice(gpu_ids[src]));
                        HIP_CHECK(hipMemcpy(scratches[src] + src * nelem, sendbufs[src], bytes, hipMemcpyDeviceToDevice));
                    } else {
                        // XGMI copy to peer's scratch slot
                        HIP_CHECK(hipSetDevice(gpu_ids[src]));
                        HIP_CHECK(hipMemcpyPeerAsync(scratches[dst] + src * nelem, gpu_ids[dst],
                                                     sendbufs[src], gpu_ids[src],
                                                     bytes, streams[src]));
                    }
                }
            }
            // Sync all streams
            for (int i = 0; i < npes; i++) {
                HIP_CHECK(hipSetDevice(gpu_ids[i]));
                HIP_CHECK(hipStreamSynchronize(streams[i]));
            }

            // Step 2: Each PE reduces its scratch locally
            for (int i = 0; i < npes; i++) {
                HIP_CHECK(hipSetDevice(gpu_ids[i]));
                int threads = 256;
                int blocks = (nelem + threads - 1) / threads;
                hipLaunchKernelGGL(reduce_n_copies, dim3(blocks), dim3(threads), 0, streams[i],
                                   recvbufs[i], scratches[i], nelem, npes);
            }
            for (int i = 0; i < npes; i++) {
                HIP_CHECK(hipSetDevice(gpu_ids[i]));
                HIP_CHECK(hipStreamSynchronize(streams[i]));
            }

            HIP_CHECK(hipSetDevice(gpu_ids[0]));
            auto t1 = std::chrono::high_resolution_clock::now();

            if (it >= warmup) {
                total_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                actual_iters++;
            }
        }

        double time_us = total_us / actual_iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_bw * 100.0;

        // Verify
        float* h_result = new float[nelem];
        HIP_CHECK(hipSetDevice(gpu_ids[0]));
        HIP_CHECK(hipMemcpy(h_result, recvbufs[0], bytes, hipMemcpyDeviceToHost));
        float max_err = 0;
        for (int j = 0; j < std::min(nelem, 1024); j++) {
            float err = fabsf(h_result[j] - 1.0f);
            if (err > max_err) max_err = err;
        }
        printf("%12d %12.1f %12.2f %12.3f %11.1f%%  err=%.2e\n",
               nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline, max_err);
        delete[] h_result;
    }

    // ═══════════════════════════════════════════════════════════════════
    // Ring All-Reduce (reduce-scatter + all-gather)
    // ═══════════════════════════════════════════════════════════════════
    printf("\n── Ring All-Reduce (reduce-scatter + all-gather) ──\n");
    printf("%12s %12s %12s %12s %12s\n", "Elements", "Size(KB)", "Time(us)", "BusBW(GB/s)", "%Roofline");
    printf("%s\n", std::string(65, '-').c_str());

    float* ring_data[4];   // Each PE's working data
    float* ring_recv[4];   // Each PE's receive buffer (written by prev PE)
    for (int i = 0; i < npes; i++) {
        HIP_CHECK(hipSetDevice(gpu_ids[i]));
        HIP_CHECK(hipMalloc(&ring_data[i], max_nelem * sizeof(float)));
        HIP_CHECK(hipMalloc(&ring_recv[i], max_nelem * sizeof(float)));
    }
    HIP_CHECK(hipSetDevice(gpu_ids[0]));

    for (int nelem : sizes) {
        size_t bytes = nelem * sizeof(float);
        int chunk = nelem / npes;
        size_t chunk_bytes = chunk * sizeof(float);
        std::vector<float> h_send(nelem, 1.0f / npes);

        double total_us = 0;
        int actual_iters = 0;

        for (int it = 0; it < warmup + iters; it++) {
            // Init
            for (int i = 0; i < npes; i++) {
                HIP_CHECK(hipSetDevice(gpu_ids[i]));
                HIP_CHECK(hipMemcpy(ring_data[i], h_send.data(), bytes, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(ring_recv[i], h_send.data(), bytes, hipMemcpyHostToDevice));
            }
            HIP_CHECK(hipSetDevice(gpu_ids[0]));
            HIP_CHECK(hipDeviceSynchronize());

            auto t0 = std::chrono::high_resolution_clock::now();

            // Phase 1: Reduce-scatter (npes-1 steps)
            for (int step = 0; step < npes - 1; step++) {
                int send_chunk_idx = (0 - step + npes) % npes;  // For PE 0
                int recv_chunk_idx = (0 - step - 1 + npes) % npes;

                // All PEs send simultaneously
                for (int pe = 0; pe < npes; pe++) {
                    int sc = (pe - step + npes) % npes;
                    int rc = (pe - step - 1 + npes) % npes;
                    int next_pe = (pe + 1) % npes;

                    HIP_CHECK(hipSetDevice(gpu_ids[pe]));
                    // Send chunk sc to next_pe's ring_recv at offset rc
                    HIP_CHECK(hipMemcpyPeerAsync(ring_recv[next_pe] + rc * chunk, gpu_ids[next_pe],
                                                 ring_data[pe] + sc * chunk, gpu_ids[pe],
                                                 chunk_bytes, streams[pe]));
                }
                for (int i = 0; i < npes; i++) {
                    HIP_CHECK(hipSetDevice(gpu_ids[i]));
                    HIP_CHECK(hipStreamSynchronize(streams[i]));
                }
                // Accumulate
                for (int pe = 0; pe < npes; pe++) {
                    int rc = (pe - step - 1 + npes) % npes;
                    HIP_CHECK(hipSetDevice(gpu_ids[pe]));
                    int threads = 256;
                    int blocks = (chunk + threads - 1) / threads;
                    hipLaunchKernelGGL(add_kernel, dim3(blocks), dim3(threads), 0, streams[pe],
                                       ring_data[pe] + rc * chunk,
                                       ring_recv[pe] + rc * chunk,
                                       chunk);
                }
                for (int i = 0; i < npes; i++) {
                    HIP_CHECK(hipSetDevice(gpu_ids[i]));
                    HIP_CHECK(hipStreamSynchronize(streams[i]));
                }
            }

            // Phase 2: All-gather (npes-1 steps)
            for (int step = 0; step < npes - 1; step++) {
                for (int pe = 0; pe < npes; pe++) {
                    int sc = (pe - step + 1 + npes) % npes;
                    int rc = (pe - step + npes) % npes;
                    int next_pe = (pe + 1) % npes;

                    HIP_CHECK(hipSetDevice(gpu_ids[pe]));
                    HIP_CHECK(hipMemcpyPeerAsync(ring_recv[next_pe] + sc * chunk, gpu_ids[next_pe],
                                                 ring_data[pe] + sc * chunk, gpu_ids[pe],
                                                 chunk_bytes, streams[pe]));
                }
                for (int i = 0; i < npes; i++) {
                    HIP_CHECK(hipSetDevice(gpu_ids[i]));
                    HIP_CHECK(hipStreamSynchronize(streams[i]));
                }
                // Copy received to working buffer
                for (int pe = 0; pe < npes; pe++) {
                    int rc = (pe - step + npes) % npes;
                    HIP_CHECK(hipSetDevice(gpu_ids[pe]));
                    HIP_CHECK(hipMemcpy(ring_data[pe] + rc * chunk,
                                       ring_recv[pe] + rc * chunk,
                                       chunk_bytes, hipMemcpyDeviceToDevice));
                }
            }

            HIP_CHECK(hipSetDevice(gpu_ids[0]));
            HIP_CHECK(hipDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();

            if (it >= warmup) {
                total_us += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                actual_iters++;
            }
        }

        double time_us = total_us / actual_iters;
        double msg_bytes = (double)nelem * sizeof(float);
        double bus_bw = 2.0 * (npes - 1) / npes * msg_bytes / (time_us * 1e-6) / 1e9;
        double roofline = bus_bw / peak_bw * 100.0;

        // Verify
        float* h_result = new float[nelem];
        HIP_CHECK(hipSetDevice(gpu_ids[0]));
        HIP_CHECK(hipMemcpy(h_result, ring_data[0], bytes, hipMemcpyDeviceToHost));
        float max_err = 0;
        for (int j = 0; j < std::min(nelem, 1024); j++) {
            float err = fabsf(h_result[j] - 1.0f);
            if (err > max_err) max_err = err;
        }
        printf("%12d %12.1f %12.2f %12.3f %11.1f%%  err=%.2e\n",
               nelem, msg_bytes / 1024.0, time_us, bus_bw, roofline, max_err);
        delete[] h_result;
    }

    // Cleanup
    for (int i = 0; i < npes; i++) {
        HIP_CHECK(hipSetDevice(gpu_ids[i]));
        hipFree(bufs[i]);
        hipFree(sendbufs[i]);
        hipFree(recvbufs[i]);
        hipFree(scratches[i]);
        hipFree(ring_data[i]);
        hipFree(ring_recv[i]);
        hipStreamDestroy(streams[i]);
    }

    printf("\n================================================================================\n");
    return 0;
}
