"""
Optimized batch-invariant BF16 GEMM using gfx950-native K=32 MFMA instructions.

Key optimization: Use BLOCK_K=128 to leverage mfma_f32_16x16x32_bf16 (K=32)
instead of mfma_f32_16x16x16_bf16 (K=16). This:
1. Reduces MFMA instruction count by 2x
2. Increases MFMA instruction ratio
3. Reduces VALU overhead for accumulation
4. Improves overall performance toward roofline
"""

import torch
import triton
import triton.language as tl

@triton.jit
def _persistent_gemm_k32_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_CUS: tl.constexpr,
):
    """Persistent kernel using gfx950-native K=32 MFMA instructions."""
    
    # Calculate tile indices
    pid = tl.program_id(0)
    num_tiles = tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N)
    
    # Persistent kernel: each workgroup processes multiple tiles
    for tile_idx in range(pid, num_tiles, NUM_CUS):
        # Decode tile coordinates
        num_tiles_n = tl.cdiv(N, BLOCK_N)
        tile_m = tile_idx // num_tiles_n
        tile_n = tile_idx % num_tiles_n
        
        # Calculate output tile bounds
        m_start = tile_m * BLOCK_M
        n_start = tile_n * BLOCK_N
        
        # Initialize accumulators
        offs_m = m_start + tl.arange(0, BLOCK_M)[:, None]
        offs_n = n_start + tl.arange(0, BLOCK_N)[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        
        # K-dimension loop with BLOCK_K=128 to trigger K=32 MFMA
        for k_block in range(0, K, BLOCK_K):
            offs_k = k_block + tl.arange(0, BLOCK_K)
            
            # Load A tile [BLOCK_M, BLOCK_K]
            a_ptrs = A_ptr + offs_m * stride_am + offs_k[None, :] * stride_ak
            a_mask = (offs_m < M) & (offs_k[None, :] < K)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            
            # Load B tile [BLOCK_N, BLOCK_K]
            b_ptrs = B_ptr + offs_n * stride_bn + offs_k[None, :] * stride_bk
            b_mask = (offs_n < N) & (offs_k[None, :] < K)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            
            # Matrix multiply: C += A @ B^T
            # With BLOCK_K=128 and bf16, Triton should generate mfma_f32_16x16x32_bf16
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")
        
        # Store result
        c_ptrs = C_ptr + offs_m * stride_cm + offs_n * stride_cn
        c_mask = (offs_m < M) & (offs_n < N)
        tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)


class BatchInvariantGEMM_K32:
    """Optimized batch-invariant GEMM using K=32 MFMA instructions."""
    
    def __init__(self):
        self.num_cus = 256  # MI300X has 256 CUs
    
    def __call__(self, A, B, strategy='k32_large'):
        """
        Compute C = A @ B^T with batch-invariant semantics.
        
        Args:
            A: [M, K] bf16 tensor
            B: [N, K] bf16 tensor
            strategy: Tile configuration
            
        Returns:
            C: [M, N] bf16 tensor
        """
        M, K = A.shape
        N, K_b = B.shape
        assert K == K_b, f"K dimension mismatch: {K} vs {K_b}"
        
        C = torch.empty((M, N), dtype=torch.bfloat16, device=A.device)
        
        if strategy == 'k32_large':
            # Use BLOCK_K=128 to trigger K=32 MFMA on gfx950
            BLOCK_M, BLOCK_N, BLOCK_K = 256, 128, 128
        elif strategy == 'k32_xlarge':
            # Even larger tiles for better memory reuse
            BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 128
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        grid = (self.num_cus,)
        
        _persistent_gemm_k32_kernel[grid](
            A, B, C,
            M, N, K,
            A.stride(0), A.stride(1),
            B.stride(0), B.stride(1),
            C.stride(0), C.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_CUS=self.num_cus,
            num_warps=8,
            num_stages=2,
        )
        
        return C


def benchmark_gemm_k32():
    """Benchmark K=32 optimized GEMM."""
    import time
    
    gemm = BatchInvariantGEMM_K32()
    
    test_configs = [
        (128, 4096, 4096),
        (512, 4096, 4096),
        (1024, 4096, 4096),
        (2048, 4096, 4096),
        (1024, 8192, 8192),
    ]
    
    print("K=32 Optimized Batch-Invariant GEMM Benchmark (gfx950)")
    print("=" * 80)
    print(f"{'M':>6} {'N':>6} {'K':>6} | {'K32 TF':>8} {'Roof%':>7} | {'K16 TF':>8} {'Speedup':>8}")
    print("-" * 80)
    
    for M, N, K in test_configs:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Warmup
        for _ in range(10):
            C = gemm(A, B, strategy='k32_large')
        torch.cuda.synchronize()
        
        # Benchmark
        start = time.time()
        for _ in range(50):
            C = gemm(A, B, strategy='k32_large')
        torch.cuda.synchronize()
        elapsed = (time.time() - start) / 50
        
        # Calculate TFLOPS
        flops = 2.0 * M * N * K
        tflops = flops / elapsed / 1e12
        roofline = tflops / 2500.0 * 100  # 2500 TFLOPS peak for MI300X
        
        # Compare with K=16 baseline (from previous runs)
        k16_baseline = {
            (128, 4096, 4096): 84,
            (512, 4096, 4096): 336,
            (1024, 4096, 4096): 615,
            (2048, 4096, 4096): 929,
            (1024, 8192, 8192): 970,
        }
        baseline_tflops = k16_baseline.get((M, N, K), 500)
        speedup = tflops / baseline_tflops
        
        print(f"{M:6d} {N:6d} {K:6d} | {tflops:8.1f} {roofline:6.1f}% | {baseline_tflops:8.1f} {speedup:7.2f}x")


if __name__ == "__main__":
    benchmark_gemm_k32()
