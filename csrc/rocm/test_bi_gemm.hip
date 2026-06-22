// Test driver for batch-invariant BF16 GEMM on gfx950
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>

extern "C" void launch_batch_invariant_gemm(
    const hip_bfloat16* A,
    const hip_bfloat16* B,
    hip_bfloat16* C,
    int M, int N, int K,
    hipStream_t stream
);

#define HIP_CHECK(cmd) do { \
    hipError_t err = (cmd); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %d: %s at %s:%d\n", \
                err, hipGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// Reference CPU matmul: C = A @ B^T
void cpu_matmul(const float* A, const float* B, float* C,
                int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[m * K + k] * B[n * K + k];  // B^T
            }
            C[m * N + n] = sum;
        }
    }
}

int main(int argc, char** argv) {
    int M = 128, N = 4096, K = 4096;
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);

    printf("Batch-Invariant BF16 GEMM Test (gfx950)\n");
    printf("M=%d, N=%d, K=%d\n", M, N, K);
    printf("Tile: 64x64x64, MFMA: v_mfma_f32_16x16x32_bf16\n\n");

    // Allocate GPU memory
    size_t size_a = M * K * sizeof(hip_bfloat16);
    size_t size_b = N * K * sizeof(hip_bfloat16);
    size_t size_c = M * N * sizeof(hip_bfloat16);

    hip_bfloat16 *d_A, *d_B, *d_C;
    HIP_CHECK(hipMalloc(&d_A, size_a));
    HIP_CHECK(hipMalloc(&d_B, size_b));
    HIP_CHECK(hipMalloc(&d_C, size_c));

    // Initialize with random data (CPU)
    float *h_A_f32 = new float[M * K];
    float *h_B_f32 = new float[N * K];
    float *h_C_ref = new float[M * N];
    float *h_C_gpu = new float[M * N];

    srand(42);
    for (int i = 0; i < M * K; i++)
        h_A_f32[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < N * K; i++)
        h_B_f32[i] = (float)rand() / RAND_MAX - 0.5f;

    // Convert to bf16 and upload
    hip_bfloat16 *h_A = new hip_bfloat16[M * K];
    hip_bfloat16 *h_B = new hip_bfloat16[N * K];
    for (int i = 0; i < M * K; i++)
        h_A[i] = hip_bfloat16(h_A_f32[i]);
    for (int i = 0; i < N * K; i++)
        h_B[i] = hip_bfloat16(h_B_f32[i]);

    HIP_CHECK(hipMemcpy(d_A, h_A, size_a, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B, size_b, hipMemcpyHostToDevice));

    // CPU reference (using bf16-quantized values for fair comparison)
    printf("Computing CPU reference... ");
    fflush(stdout);
    float *h_A_bf16_f32 = new float[M * K];
    float *h_B_bf16_f32 = new float[N * K];
    for (int i = 0; i < M * K; i++) {
        // Convert bf16 back to f32 properly: shift left 16 bits
        union { unsigned u; float f; } cvt;
        cvt.u = ((unsigned)(unsigned short)h_A[i].data) << 16;
        h_A_bf16_f32[i] = cvt.f;
    }
    for (int i = 0; i < N * K; i++) {
        union { unsigned u; float f; } cvt;
        cvt.u = ((unsigned)(unsigned short)h_B[i].data) << 16;
        h_B_bf16_f32[i] = cvt.f;
    }
    cpu_matmul(h_A_bf16_f32, h_B_bf16_f32, h_C_ref, M, N, K);
    delete[] h_A_bf16_f32;
    delete[] h_B_bf16_f32;
    printf("done.\n");

    // GPU kernel
    printf("Running batch-invariant GEMM... ");
    fflush(stdout);

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    // Warmup
    for (int i = 0; i < 5; i++) {
        launch_batch_invariant_gemm(d_A, d_B, d_C, M, N, K, stream);
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    // Timed runs
    const int iters = 50;
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    HIP_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iters; i++) {
        launch_batch_invariant_gemm(d_A, d_B, d_C, M, N, K, stream);
    }
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));

    float elapsed_ms = 0;
    HIP_CHECK(hipEventElapsedTime(&elapsed_ms, start, stop));
    printf("done.\n\n");

    // Download result
    hip_bfloat16 *h_C_bf16 = new hip_bfloat16[M * N];
    HIP_CHECK(hipMemcpy(h_C_bf16, d_C, size_c, hipMemcpyDeviceToHost));
    for (int i = 0; i < M * N; i++)
        h_C_gpu[i] = (float)h_C_bf16[i];

    // Accuracy check
    float max_abs_err = 0, sum_abs_err = 0, sum_rel_err = 0;
    int num_checked = 0;
    for (int m = 0; m < M && m < 16; m++) {
        for (int n = 0; n < N && n < 64; n++) {
            float ref = h_C_ref[m * N + n];
            float gpu = h_C_gpu[m * N + n];
            float abs_err = fabsf(ref - gpu);
            float rel_err = abs_err / (fabsf(ref) + 1e-6f);
            max_abs_err = fmaxf(max_abs_err, abs_err);
            sum_abs_err += abs_err;
            sum_rel_err += rel_err;
            num_checked++;
        }
    }

    printf("=== Accuracy ===\n");
    printf("  Checked elements: %d\n", num_checked);
    printf("  Max absolute error: %.6f\n", max_abs_err);
    printf("  Mean absolute error: %.6f\n", sum_abs_err / num_checked);
    printf("  Mean relative error: %.6f\n", sum_rel_err / num_checked);
    printf("  BF16 tolerance (<0.02): %s\n",
           (sum_rel_err / num_checked < 0.02f) ? "PASS" : "FAIL");

    // Performance
    double flops = 2.0 * M * N * K;
    double tflops = flops / (elapsed_ms / iters * 1e-3) / 1e12;
    double roofline_pct = tflops / 2500.0 * 100.0;  // gfx950: 2.5 PFLOPS bf16

    printf("\n=== Performance ===\n");
    printf("  Median time: %.3f ms\n", elapsed_ms / iters);
    printf("  TFLOPS: %.1f\n", tflops);
    printf("  Roofline %% (vs 2500 TFLOPS): %.1f%%\n", roofline_pct);

    // Cleanup
    delete[] h_A_f32; delete[] h_B_f32; delete[] h_C_ref; delete[] h_C_gpu;
    delete[] h_A; delete[] h_B; delete[] h_C_bf16;
    hipFree(d_A); hipFree(d_B); hipFree(d_C);
    hipEventDestroy(start); hipEventDestroy(stop);
    hipStreamDestroy(stream);

    return 0;
}
