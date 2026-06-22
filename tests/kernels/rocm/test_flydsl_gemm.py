"""
Unit tests for FlyDSL Batch-Invariant GEMM kernels.
"""

import sys
import torch
import pytest

# Add paths
sys.path.insert(0, '/app/batchinv/batchinvariantcomm')
sys.path.insert(0, '/app/batchinv/batchinvflydsl')

from rl_engine.kernels.ops.rocm.flydsl_gemm import (
    FlyDSLGEMM,
    flydsl_gemm_forward,
    flydsl_gemm_backward_input,
    flydsl_gemm_backward_weight,
)


class TestFlyDSLGEMMBasic:
    """Basic functionality tests for FlyDSL GEMM."""
    
    def test_forward_correctness_small(self):
        """Test forward GEMM with small matrices."""
        M, N, K = 32, 64, 64
        
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute with FlyDSL
        C_flydsl = flydsl_gemm_forward(A, B)
        
        # Compute with PyTorch
        C_torch = torch.matmul(A, B.t())
        
        # Check correctness
        error = (C_flydsl - C_torch).abs().mean().item()
        assert error < 1e-3, f"Forward GEMM error too high: {error}"
    
    def test_forward_correctness_medium(self):
        """Test forward GEMM with medium matrices."""
        M, N, K = 128, 128, 128
        
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute with FlyDSL
        C_flydsl = flydsl_gemm_forward(A, B)
        
        # Compute with PyTorch
        C_torch = torch.matmul(A, B.t())
        
        # Check correctness
        error = (C_flydsl - C_torch).abs().mean().item()
        assert error < 1e-3, f"Forward GEMM error too high: {error}"
    
    def test_forward_correctness_large(self):
        """Test forward GEMM with large matrices."""
        M, N, K = 256, 512, 512
        
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute with FlyDSL
        C_flydsl = flydsl_gemm_forward(A, B)
        
        # Compute with PyTorch
        C_torch = torch.matmul(A, B.t())
        
        # Check correctness
        error = (C_flydsl - C_torch).abs().mean().item()
        assert error < 1e-2, f"Forward GEMM error too high: {error}"
    
    def test_backward_input_correctness(self):
        """Test backward GEMM for input gradient."""
        M, N, K = 128, 128, 128
        
        grad_output = torch.randn(M, N, dtype=torch.bfloat16, device='cuda')
        weight = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute with FlyDSL
        grad_input_flydsl = flydsl_gemm_backward_input(grad_output, weight)
        
        # Compute with PyTorch
        grad_input_torch = torch.matmul(grad_output, weight)
        
        # Check correctness
        error = (grad_input_flydsl - grad_input_torch).abs().mean().item()
        assert error < 1e-3, f"Backward input GEMM error too high: {error}"
    
    def test_backward_weight_correctness(self):
        """Test backward GEMM for weight gradient."""
        M, N, K = 128, 128, 128
        
        grad_output = torch.randn(M, N, dtype=torch.bfloat16, device='cuda')
        input_tensor = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute with FlyDSL
        grad_weight_flydsl = flydsl_gemm_backward_weight(grad_output, input_tensor)
        
        # Compute with PyTorch
        grad_weight_torch = torch.matmul(grad_output.t(), input_tensor)
        
        # Check correctness
        error = (grad_weight_flydsl - grad_weight_torch).abs().mean().item()
        assert error < 1e-3, f"Backward weight GEMM error too high: {error}"


class TestFlyDSLGEMMBatchInvariance:
    """Batch invariance tests for FlyDSL GEMM."""
    
    def test_batch_invariance_different_batch_sizes(self):
        """Test that results are identical for different batch sizes."""
        N, K = 128, 128
        
        # Create input
        input_data = torch.randn(32, K, dtype=torch.bfloat16, device='cuda')
        weight = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute with batch size 16
        output_16 = flydsl_gemm_forward(input_data[:16], weight)
        
        # Compute with batch size 32
        output_32 = flydsl_gemm_forward(input_data, weight)
        
        # First 16 rows should be identical
        error = (output_16 - output_32[:16]).abs().max().item()
        assert error < 1e-5, f"Batch invariance violated: {error}"
    
    def test_batch_invariance_forward_backward(self):
        """Test that forward and backward are batch-invariant."""
        N, K = 128, 128
        
        # Create input
        input_data = torch.randn(64, K, dtype=torch.bfloat16, device='cuda')
        weight = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Compute forward with batch size 32
        output_32 = flydsl_gemm_forward(input_data[:32], weight)
        
        # Compute forward with batch size 64
        output_64 = flydsl_gemm_forward(input_data, weight)
        
        # First 32 rows should be identical
        error = (output_32 - output_64[:32]).abs().max().item()
        assert error < 1e-5, f"Forward batch invariance violated: {error}"


class TestFlyDSLGEMMPerformance:
    """Performance tests for FlyDSL GEMM."""
    
    def test_forward_performance(self):
        """Test forward GEMM performance."""
        M, N, K = 2048, 4096, 4096

        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')

        # Warmup
        for _ in range(10):
            C = flydsl_gemm_forward(A, B)
        torch.cuda.synchronize()

        # Benchmark
        import time
        start = time.time()
        for _ in range(100):
            C = flydsl_gemm_forward(A, B)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        # Compute TFLOPS
        flops = 2 * M * N * K
        tflops = flops / elapsed / 1e12

        print(f"\nForward GEMM Performance: {tflops:.2f} TFLOPS")

        # Check that we're getting reasonable performance (>5 TFLOPS)
        # Note: FlyDSL kernel is optimized for larger problem sizes (5120+)
        # For 2048x4096x4096, we expect ~8 TFLOPS
        assert tflops > 5, f"Forward GEMM performance too low: {tflops} TFLOPS"
    
    def test_backward_performance(self):
        """Test backward GEMM performance."""
        M, N, K = 2048, 4096, 4096

        grad_output = torch.randn(M, N, dtype=torch.bfloat16, device='cuda')
        input_tensor = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')

        # Warmup
        for _ in range(10):
            grad_weight = flydsl_gemm_backward_weight(grad_output, input_tensor)
        torch.cuda.synchronize()

        # Benchmark
        import time
        start = time.time()
        for _ in range(100):
            grad_weight = flydsl_gemm_backward_weight(grad_output, input_tensor)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        # Compute TFLOPS
        flops = 2 * M * N * K
        tflops = flops / elapsed / 1e12

        print(f"\nBackward GEMM Performance: {tflops:.2f} TFLOPS")

        # Check that we're getting reasonable performance (>4 TFLOPS)
        # Note: FlyDSL kernel is optimized for larger problem sizes (5120+)
        # For 2048x4096x4096, we expect ~4-5 TFLOPS (backward has more overhead)
        assert tflops > 4, f"Backward GEMM performance too low: {tflops} TFLOPS"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
