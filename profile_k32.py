import torch
from rl_engine.kernels.ops.rocm.triton_bi_gemm_k32 import BatchInvariantGEMM_K32

gemm = BatchInvariantGEMM_K32()
M, N, K = 2048, 4096, 4096
A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')

# Warmup
for _ in range(10):
    C = gemm(A, B, strategy='k32_large')
torch.cuda.synchronize()

# Profile
for _ in range(5):
    C = gemm(A, B, strategy='k32_large')
torch.cuda.synchronize()

print(f"K=32 kernel executed: M={M}, N={N}, K={K}")
