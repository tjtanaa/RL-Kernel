#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Backward pass for batch-invariant BF16 GEMM.

Computes gradients for C = A @ B^T:
  - grad_A = grad_C @ B
  - grad_B = grad_C^T @ A

Uses persistent kernels for batch invariance.
"""

import torch
import triton
import triton.language as tl

_NUM_CU_GFX950 = 256


@triton.jit
def _backward_gemm_kernel(
    # Pointers
    grad_C_ptr, B_ptr, grad_A_ptr,
    # Matrix dimensions
    M, N, K,
    # Strides
    stride_gc_m, stride_gc_n,
    stride_bn, stride_bk,
    stride_ga_m, stride_ga_k,
    # Tile sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    # Grid config
    num_tiles_m, num_tiles_k,
    num_cus: tl.constexpr,
):
    """Backward pass: grad_A = grad_C @ B.
    
    grad_C: (M, N), B: (N, K), grad_A: (M, K)
    """
    total_tiles = num_tiles_m * num_tiles_k
    cu_id = tl.program_id(0)

    for tile_idx in range(cu_id, total_tiles, num_cus):
        tile_m_id = tile_idx // num_tiles_k
        tile_k_id = tile_idx % num_tiles_k

        offs_m = tile_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tile_k_id * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_n = tl.arange(0, BLOCK_N)

        gc_ptrs = grad_C_ptr + offs_m[:, None] * stride_gc_m + offs_n[None, :] * stride_gc_n
        b_ptrs = B_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

        num_n_blocks = tl.cdiv(N, BLOCK_N)
        for n_block in range(num_n_blocks):
            n_remaining = N - n_block * BLOCK_N
            gc_mask = (offs_m[:, None] < M) & (offs_n[None, :] < n_remaining)
            b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

            gc = tl.load(gc_ptrs, mask=gc_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            acc += tl.dot(gc, b, input_precision="ieee")

            gc_ptrs += BLOCK_N * stride_gc_n
            b_ptrs += BLOCK_N * stride_bn

        grad_a = acc.to(tl.bfloat16)
        ga_ptrs = grad_A_ptr + offs_m[:, None] * stride_ga_m + offs_k[None, :] * stride_ga_k
        ga_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        tl.store(ga_ptrs, grad_a, mask=ga_mask)


@triton.jit
def _backward_gemm_bt_kernel(
    # Pointers
    grad_C_ptr, A_ptr, grad_B_ptr,
    # Matrix dimensions
    M, N, K,
    # Strides
    stride_gc_m, stride_gc_n,
    stride_am, stride_ak,
    stride_gb_n, stride_gb_k,
    # Tile sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    # Grid config
    num_tiles_n, num_tiles_k,
    num_cus: tl.constexpr,
):
    """Backward pass: grad_B = grad_C^T @ A.
    
    grad_C: (M, N), A: (M, K), grad_B: (N, K)
    """
    total_tiles = num_tiles_n * num_tiles_k
    cu_id = tl.program_id(0)

    for tile_idx in range(cu_id, total_tiles, num_cus):
        tile_n_id = tile_idx // num_tiles_k
        tile_k_id = tile_idx % num_tiles_k

        offs_n = tile_n_id * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tile_k_id * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_m = tl.arange(0, BLOCK_M)

        gc_ptrs = grad_C_ptr + offs_m[:, None] * stride_gc_m + offs_n[None, :] * stride_gc_n
        a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)

        num_m_blocks = tl.cdiv(M, BLOCK_M)
        for m_block in range(num_m_blocks):
            m_remaining = M - m_block * BLOCK_M
            gc_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)

            gc = tl.load(gc_ptrs, mask=gc_mask, other=0.0)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)

            # grad_C^T @ A: transpose gc and multiply
            acc += tl.dot(tl.trans(gc), a, input_precision="ieee")

            gc_ptrs += BLOCK_M * stride_gc_m
            a_ptrs += BLOCK_M * stride_am

        grad_b = acc.to(tl.bfloat16)
        gb_ptrs = grad_B_ptr + offs_n[:, None] * stride_gb_n + offs_k[None, :] * stride_gb_k
        gb_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        tl.store(gb_ptrs, grad_b, mask=gb_mask)


def batch_invariant_backward(
    grad_C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute gradients for C = A @ B^T.
    
    Args:
        grad_C: (M, N) gradient w.r.t. output
        A: (M, K) input matrix
        B: (N, K) weight matrix
    
    Returns:
        grad_A: (M, K) gradient w.r.t. A
        grad_B: (N, K) gradient w.r.t. B
    """
    assert grad_C.dtype == torch.bfloat16
    assert A.dtype == torch.bfloat16
    assert B.dtype == torch.bfloat16
    
    M, N = grad_C.shape
    K = A.shape[1]
    
    grad_A = torch.empty(M, K, dtype=torch.bfloat16, device=A.device)
    grad_B = torch.empty(N, K, dtype=torch.bfloat16, device=A.device)
    
    # Fixed tile config for batch invariance
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 64
    
    grid = (_NUM_CU_GFX950,)
    
    # Compute grad_A = grad_C @ B
    _backward_gemm_kernel[grid](
        grad_C, B, grad_A,
        M, N, K,
        grad_C.stride(0), grad_C.stride(1),
        B.stride(0), B.stride(1),
        grad_A.stride(0), grad_A.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_cus=_NUM_CU_GFX950,
        num_tiles_m=triton.cdiv(M, BLOCK_M),
        num_tiles_k=triton.cdiv(K, BLOCK_K),
        num_warps=4,
        num_stages=2,
    )
    
    # Compute grad_B = grad_C^T @ A
    _backward_gemm_bt_kernel[grid](
        grad_C, A, grad_B,
        M, N, K,
        grad_C.stride(0), grad_C.stride(1),
        A.stride(0), A.stride(1),
        grad_B.stride(0), grad_B.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_cus=_NUM_CU_GFX950,
        num_tiles_n=triton.cdiv(N, BLOCK_N),
        num_tiles_k=triton.cdiv(K, BLOCK_K),
        num_warps=4,
        num_stages=2,
    )
    
    return grad_A, grad_B


if __name__ == "__main__":
    import time
    
    print("=" * 70)
    print("Batch-Invariant Backward Pass Test (gfx950)")
    print("=" * 70)
    
    # Accuracy test
    print("\n--- Accuracy ---")
    all_pass = True
    for M, K, N in [(128, 4096, 4096), (256, 4096, 4096), (1024, 4096, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda', requires_grad=True)
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda', requires_grad=True)
        
        # Forward
        C = torch.matmul(A.float(), B.float().T).to(torch.bfloat16)
        grad_C = torch.randn_like(C)
        
        # PyTorch backward
        C.backward(grad_C)
        grad_A_ref = A.grad
        grad_B_ref = B.grad
        
        # Our backward
        A_test = A.detach()
        B_test = B.detach()
        grad_A, grad_B = batch_invariant_backward(grad_C, A_test, B_test)
        
        # Compare
        rel_a = ((grad_A.float() - grad_A_ref.float()).abs() / (grad_A_ref.float().abs() + 1e-6)).mean().item()
        rel_b = ((grad_B.float() - grad_B_ref.float()).abs() / (grad_B_ref.float().abs() + 1e-6)).mean().item()
        
        ok = rel_a < 0.02 and rel_b < 0.02
        all_pass = all_pass and ok
        print(f"  M={M:4d} K={K} N={N}  grad_A_err={rel_a:.6f}  grad_B_err={rel_b:.6f}  {'PASS' if ok else 'FAIL'}")
    
    # Performance
    print("\n--- Performance ---")
    print(f"  {'M':>6} {'K':>6} {'N':>6} {'TFLOPS':>8} {'Time(ms)':>10}")
    print("  " + "-" * 40)
    for M, K, N in [(128, 4096, 4096), (512, 4096, 4096), (1024, 4096, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        grad_C = torch.randn(M, N, dtype=torch.bfloat16, device='cuda')
        
        # Warmup
        for _ in range(10):
            batch_invariant_backward(grad_C, A, B)
        torch.cuda.synchronize()
        
        start = time.time()
        for _ in range(50):
            batch_invariant_backward(grad_C, A, B)
        torch.cuda.synchronize()
        elapsed = (time.time() - start) / 50
        
        # Backward does 2 GEMMs
        tflops = 2 * 2.0 * M * N * K / elapsed / 1e12
        print(f"  {M:6d} {K:6d} {N:6d} {tflops:8.1f} {elapsed*1000:10.3f}")
    
    print(f"\n{'='*70}")
    print(f"  ALL TESTS: {'PASS' if all_pass else 'FAIL'}")
    print(f"{'='*70}")
