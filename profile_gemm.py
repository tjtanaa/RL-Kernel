#!/usr/bin/env python3
"""Profile batch-invariant GEMM with rocprofv3."""
import sys
sys.path.insert(0, '/app/batchinv/batchinvariantcomm')
from rl_engine.kernels.ops.rocm.triton_bi_gemm_opt import OptimizedBatchInvariantGEMM
import torch

gemm = OptimizedBatchInvariantGEMM()
M, K, N = 1024, 4096, 4096
A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')

# Warmup
for _ in range(10):
    gemm(A, B, strategy='large')
torch.cuda.synchronize()

# Profiled runs
for _ in range(20):
    C = gemm(A, B, strategy='large')
torch.cuda.synchronize()
print('Profiling complete')
