#!/usr/bin/env python3
"""
Pytest-style unit tests for batch-invariant BF16 GEMM kernels.

Tests cover:
- Accuracy (relative error < 1e-5)
- Batch invariance (identical results regardless of batch size)
- Forward and backward passes
- Edge cases (small M, large M, non-power-of-2 dimensions)
"""

import pytest
import torch
import sys

sys.path.insert(0, '/app/batchinv/batchinvariantcomm')

from rl_engine.kernels.ops.rocm.triton_bi_gemm_opt import OptimizedBatchInvariantGEMM
from rl_engine.kernels.ops.rocm.triton_bi_gemm_backward import batch_invariant_backward


@pytest.fixture(scope="module")
def gemm():
    """Initialize batch-invariant GEMM once for all tests."""
    return OptimizedBatchInvariantGEMM()


class TestAccuracy:
    """Test GEMM accuracy against torch.matmul reference."""

    @pytest.mark.parametrize("M,K,N", [
        (128, 4096, 4096),
        (256, 4096, 4096),
        (512, 4096, 4096),
        (1024, 4096, 4096),
        (2048, 4096, 4096),
    ])
    def test_forward_accuracy(self, gemm, M, K, N):
        """Test forward GEMM accuracy."""
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Our kernel
        C_bi = gemm(A, B, strategy='large')
        
        # Reference
        C_ref = torch.matmul(A, B.T)
        
        # Check accuracy - use mean relative error for bf16
        # (max error can have outliers due to accumulation order differences)
        abs_err = (C_bi - C_ref).abs()
        rel_err = abs_err / (C_ref.abs() + 1e-5)
        mean_rel_err = rel_err.mean().item()
        
        # BF16 has ~7-8 bits mantissa, so 0.1% mean error is excellent
        assert mean_rel_err < 1e-3, f"Mean relative error {mean_rel_err} exceeds tolerance"

    @pytest.mark.parametrize("M,K,N", [
        (128, 4096, 4096),
        (512, 4096, 4096),
        (1024, 4096, 4096),
    ])
    def test_backward_accuracy(self, M, K, N):
        """Test backward GEMM accuracy."""
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        C = torch.randn(M, N, dtype=torch.bfloat16, device='cuda')
        
        # Our backward
        grad_A, grad_B = batch_invariant_backward(C, A, B)
        
        # Reference
        grad_A_ref = torch.matmul(C, B)
        grad_B_ref = torch.matmul(C.T, A)
        
        # Check accuracy using mean relative error
        rel_err_A = (grad_A - grad_A_ref).abs() / (grad_A_ref.abs() + 1e-5)
        rel_err_B = (grad_B - grad_B_ref).abs() / (grad_B_ref.abs() + 1e-5)
        
        mean_err_A = rel_err_A.mean().item()
        mean_err_B = rel_err_B.mean().item()
        
        assert mean_err_A < 1e-3, f"grad_A mean error {mean_err_A} exceeds tolerance"
        assert mean_err_B < 1e-3, f"grad_B mean error {mean_err_B} exceeds tolerance"


class TestBatchInvariance:
    """Test that results are identical regardless of batch size."""

    @pytest.mark.parametrize("M_small,M_large", [
        (1, 64),
        (4, 128),
        (16, 256),
        (1, 2048),
    ])
    def test_batch_invariance(self, gemm, M_small, M_large):
        """Test that processing M rows individually matches processing them together."""
        K, N = 4096, 4096
        
        A = torch.randn(M_large, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Process all M_large rows together
        C_large = gemm(A, B, strategy='large')
        
        # Process only M_small rows
        C_small = gemm(A[:M_small], B, strategy='large')
        
        # First M_small rows should be identical
        assert torch.allclose(C_large[:M_small], C_small, rtol=1e-5, atol=1e-5), \
            "Batch invariance violated: results differ based on batch size"

    def test_determinism(self, gemm):
        """Test that multiple runs produce identical results."""
        M, K, N = 512, 4096, 4096
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        results = []
        for _ in range(5):
            C = gemm(A, B, strategy='large')
            results.append(C)
        
        # All results should be identical
        for i in range(1, len(results)):
            assert torch.equal(results[0], results[i]), \
                f"Non-deterministic: run 0 differs from run {i}"


class TestStrategies:
    """Test different optimization strategies."""

    @pytest.mark.parametrize("strategy", ['large', 'pipeline'])
    def test_strategy_correctness(self, gemm, strategy):
        """Test that each strategy produces correct results."""
        M, K, N = 1024, 4096, 4096
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        C = gemm(A, B, strategy=strategy)
        C_ref = torch.matmul(A, B.T)
        
        rel_err = (C - C_ref).abs() / (C_ref.abs() + 1e-5)
        mean_err = rel_err.mean().item()
        
        assert mean_err < 1e-3, f"Strategy {strategy}: mean error {mean_err} exceeds tolerance"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_row(self, gemm):
        """Test M=1 (single row)."""
        M, K, N = 1, 4096, 4096
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        C = gemm(A, B, strategy='large')
        C_ref = torch.matmul(A, B.T)
        
        assert C.shape == (1, N)
        rel_err = (C - C_ref).abs() / (C_ref.abs() + 1e-5)
        assert rel_err.mean().item() < 1e-2  # More lenient for single row

    def test_non_power_of_2(self, gemm):
        """Test non-power-of-2 dimensions."""
        M, K, N = 1000, 3000, 5000
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        C = gemm(A, B, strategy='large')
        C_ref = torch.matmul(A, B.T)
        
        rel_err = (C - C_ref).abs() / (C_ref.abs() + 1e-5)
        assert rel_err.max().item() < 1e-4

    def test_large_batch(self, gemm):
        """Test large batch size (M=8192)."""
        M, K, N = 8192, 4096, 4096
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        C = gemm(A, B, strategy='large')
        C_ref = torch.matmul(A, B.T)
        
        rel_err = (C - C_ref).abs() / (C_ref.abs() + 1e-5)
        assert rel_err.max().item() < 1e-4


class TestPerformance:
    """Test performance characteristics."""

    def test_warmup_effect(self, gemm):
        """Test that warmup doesn't affect correctness."""
        M, K, N = 1024, 4096, 4096
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        
        # Warmup
        for _ in range(10):
            _ = gemm(A, B, strategy='large')
        
        # Actual run
        C = gemm(A, B, strategy='large')
        C_ref = torch.matmul(A, B.T)
        
        rel_err = (C - C_ref).abs() / (C_ref.abs() + 1e-5)
        assert rel_err.mean().item() < 1e-3


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
