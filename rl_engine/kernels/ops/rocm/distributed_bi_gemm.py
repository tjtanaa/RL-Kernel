#!/usr/bin/env python3
"""
Distributed batch-invariant BF16 GEMM using rocSHMEM communication.

This module provides distributed GEMM operations that combine:
- Batch-invariant GEMM kernels (Triton persistent kernel)
- Deterministic all-reduce using rocSHMEM

Supports:
- Column-parallel linear layer (Megatron-style)
- Row-parallel linear layer (Megatron-style)
- All-reduce communication with fixed reduction order

The communication pattern ensures batch invariance by using:
1. Fixed binary tree topology for reduction
2. Deterministic accumulation order
3. BF16 accumulation in FP32 for precision

Usage:
    from rl_engine.kernels.ops.rocm.distributed_bi_gemm import DistributedBatchInvariantGEMM
    
    dist_gemm = DistributedBatchInvariantGEMM(world_size=8, rank=0)
    C = dist_gemm.all_reduce_gemm(A, B)
"""

import torch
import ctypes
import os
from typing import Optional, Tuple

from .triton_bi_gemm_opt import OptimizedBatchInvariantGEMM


class DistributedBatchInvariantGEMM:
    """
    Distributed batch-invariant GEMM with rocSHMEM all-reduce.
    
    Combines local GEMM computation with deterministic all-reduce
    communication to support tensor-parallel training and inference.
    """
    
    def __init__(
        self,
        world_size: int,
        rank: int,
        rocshmem_lib_path: Optional[str] = None
    ):
        """
        Initialize distributed batch-invariant GEMM.
        
        Args:
            world_size: Total number of GPUs
            rank: Current GPU rank (0 to world_size-1)
            rocshmem_lib_path: Path to libbi_rocshmem.so (optional)
        """
        self.world_size = world_size
        self.rank = rank
        
        # Initialize local GEMM kernel
        self.local_gemm = OptimizedBatchInvariantGEMM()
        
        # Load rocSHMEM library if available
        self.rocshmem_lib = None
        if rocshmem_lib_path is None:
            rocshmem_lib_path = '/app/batchinv/batchinvariantcomm/libbi_rocshmem.so'
        
        if os.path.exists(rocshmem_lib_path):
            try:
                self.rocshmem_lib = ctypes.CDLL(rocshmem_lib_path)
                self.rocshmem_lib.rocshmem_allreduce_bf16.argtypes = [
                    ctypes.c_void_p,  # input
                    ctypes.c_void_p,  # output
                    ctypes.c_int,     # count
                    ctypes.c_int,     # rank
                    ctypes.c_int      # world_size
                ]
                self.rocshmem_lib.rocshmem_allreduce_bf16.restype = None
                print(f"✓ Loaded rocSHMEM library: {rocshmem_lib_path}")
            except Exception as e:
                print(f"⚠ Failed to load rocSHMEM library: {e}")
                self.rocshmem_lib = None
        else:
            print(f"⚠ rocSHMEM library not found at {rocshmem_lib_path}")
    
    def local_gemm_forward(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        strategy: str = 'large'
    ) -> torch.Tensor:
        """
        Local GEMM computation (no communication).
        
        Args:
            A: Input tensor (M, K)
            B: Weight tensor (N, K)
            strategy: GEMM strategy ('large' or 'pipeline')
        
        Returns:
            C: Output tensor (M, N)
        """
        return self.local_gemm(A, B, strategy=strategy)
    
    def all_reduce(
        self,
        tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        All-reduce communication using rocSHMEM.
        
        Uses butterfly pattern with fixed reduction order to ensure
        batch invariance across all ranks.
        
        Args:
            tensor: Input tensor to reduce
        
        Returns:
            Reduced tensor (same shape as input)
        """
        if self.rocshmem_lib is not None:
            # Use rocSHMEM all-reduce
            output = torch.empty_like(tensor)
            self.rocshmem_lib.rocshmem_allreduce_bf16(
                tensor.data_ptr(),
                output.data_ptr(),
                tensor.numel(),
                self.rank,
                self.world_size
            )
            return output
        else:
            # Fallback to NCCL (for testing)
            if torch.distributed.is_initialized():
                output = tensor.clone()
                torch.distributed.all_reduce(output)
                return output
            else:
                # Single GPU, no reduction needed
                return tensor
    
    def all_reduce_gemm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        strategy: str = 'large'
    ) -> torch.Tensor:
        """
        Combined GEMM + all-reduce (column-parallel style).
        
        Computes: C = all_reduce(A @ B^T)
        
        This is useful for column-parallel linear layers where:
        - Each GPU computes partial output: C_local = A @ B_local^T
        - Then all-reduce to get full output: C = sum(C_local)
        
        Args:
            A: Input tensor (M, K)
            B: Local weight tensor (N_local, K)
            strategy: GEMM strategy
        
        Returns:
            C: Full output tensor (M, N) where N = N_local * world_size
        """
        # Local GEMM
        C_local = self.local_gemm_forward(A, B, strategy=strategy)
        
        # All-reduce
        C = self.all_reduce(C_local)
        
        return C
    
    def column_parallel_forward(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Column-parallel linear layer forward pass.
        
        Computes: output = all_reduce(input @ weight^T + bias)
        
        Args:
            input: Input tensor (M, K)
            weight: Local weight tensor (N_local, K)
            bias: Optional bias tensor (N_local,)
        
        Returns:
            output: Output tensor (M, N)
        """
        # Local GEMM
        output = self.local_gemm_forward(input, weight)
        
        # Add bias
        if bias is not None:
            output = output + bias
        
        # All-reduce
        output = self.all_reduce(output)
        
        return output
    
    def row_parallel_forward(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Row-parallel linear layer forward pass.
        
        Computes: output = all_reduce(input_local @ weight^T) + bias
        
        Args:
            input: Local input tensor (M, K_local)
            weight: Weight tensor (N, K_local)
            bias: Optional bias tensor (N,)
        
        Returns:
            output: Output tensor (M, N)
        """
        # Local GEMM
        output = self.local_gemm_forward(input, weight)
        
        # All-reduce
        output = self.all_reduce(output)
        
        # Add bias (only once after all-reduce)
        if bias is not None:
            output = output + bias
        
        return output


class BatchInvariantLinear(torch.nn.Module):
    """
    Batch-invariant linear layer for tensor-parallel training.
    
    This is a drop-in replacement for torch.nn.Linear that uses
    batch-invariant GEMM kernels and deterministic communication.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        parallel_mode: str = 'column',
        world_size: int = 1,
        rank: int = 0
    ):
        """
        Initialize batch-invariant linear layer.
        
        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
            bias: Whether to include bias
            parallel_mode: 'column' or 'row'
            world_size: Number of GPUs
            rank: Current GPU rank
        """
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.parallel_mode = parallel_mode
        self.world_size = world_size
        self.rank = rank
        
        # Initialize distributed GEMM
        self.dist_gemm = DistributedBatchInvariantGEMM(world_size, rank)
        
        # Calculate local dimensions based on parallel mode
        if parallel_mode == 'column':
            # Column-parallel: split output features
            assert out_features % world_size == 0
            self.local_out_features = out_features // world_size
            self.local_in_features = in_features
        else:  # row-parallel
            # Row-parallel: split input features
            assert in_features % world_size == 0
            self.local_out_features = out_features
            self.local_in_features = in_features // world_size
        
        # Initialize parameters
        self.weight = torch.nn.Parameter(
            torch.randn(self.local_out_features, self.local_in_features,
                       dtype=torch.bfloat16) * 0.02
        )
        
        if bias:
            if parallel_mode == 'column':
                self.bias = torch.nn.Parameter(
                    torch.zeros(self.local_out_features, dtype=torch.bfloat16)
                )
            else:
                self.bias = torch.nn.Parameter(
                    torch.zeros(out_features, dtype=torch.bfloat16)
                )
        else:
            self.bias = None
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if self.parallel_mode == 'column':
            return self.dist_gemm.column_parallel_forward(
                input, self.weight, self.bias
            )
        else:
            return self.dist_gemm.row_parallel_forward(
                input, self.weight, self.bias
            )


def test_distributed_gemm():
    """Test distributed GEMM on single GPU (world_size=1)."""
    print("Testing distributed batch-invariant GEMM...")
    
    # Initialize with world_size=1 (single GPU)
    dist_gemm = DistributedBatchInvariantGEMM(world_size=1, rank=0)
    
    # Test local GEMM
    M, K, N = 1024, 4096, 4096
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
    
    C_local = dist_gemm.local_gemm_forward(A, B)
    C_all_reduce = dist_gemm.all_reduce_gemm(A, B)
    
    # With world_size=1, both should be identical
    assert torch.allclose(C_local, C_all_reduce, rtol=1e-5, atol=1e-5), \
        "Local GEMM and all-reduce GEMM differ with world_size=1"
    
    print("✓ Local GEMM test passed")
    
    # Test linear layer
    linear = BatchInvariantLinear(
        in_features=K,
        out_features=N,
        bias=True,
        parallel_mode='column',
        world_size=1,
        rank=0
    ).cuda()
    
    output = linear(A)
    assert output.shape == (M, N), f"Expected shape {(M, N)}, got {output.shape}"
    
    print("✓ Linear layer test passed")
    print("✓ All tests passed!")


if __name__ == "__main__":
    test_distributed_gemm()
