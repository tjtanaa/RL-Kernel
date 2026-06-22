#!/usr/bin/env python3
"""Profile Triton batch-invariant GEMM with rocprofv3."""
import sys
sys.path.insert(0, '/app/batchinv/batchinvariantcomm')
from rl_engine.kernels.ops.rocm.triton_bi_gemm_opt import OptimizedBatchInvariantGEMM
import torch

gemm = OptimizedBatchInvariantGEMM()
M, K, N = 2048, 4096, 4096
A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')

# Warmup
for _ in range(10):
    C = gemm(A, B, strategy='large')
torch.cuda.synchronize()

# Profiled run
for _ in range(5):
    C = gemm(A, B, strategy='large')
torch.cuda.synchronize()

print(f"Kernel executed: M={M}, N={N}, K={K}")
print(f"Output shape: {C.shape}")
