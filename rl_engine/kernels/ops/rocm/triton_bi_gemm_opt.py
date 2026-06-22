#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Optimized batch-invariant BF16 GEMM for gfx950.

Pushes toward roofline with:
  - Larger tiles (256x128)
  - Software pipelining (2-stage)
  - Persistent kernel with 256 CUs
  - Fixed tile config for batch invariance
"""

import torch
import triton
import triton.language as tl

_NUM_CU_GFX950 = 256


@triton.jit
def _persistent_gemm_pipeline(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    num_tiles_m, num_tiles_n,
    num_cus: tl.constexpr,
):
    """Software-pipelined persistent GEMM.
    
    Loads next K-tile while computing current one (double buffer).
    """
    total_tiles = num_tiles_m * num_tiles_n
    cu_id = tl.program_id(0)

    for tile_idx in range(cu_id, total_tiles, num_cus):
        tile_m_id = tile_idx // num_tiles_n
        tile_n_id = tile_idx % num_tiles_n

        offs_m = tile_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tile_n_id * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_k_blocks = tl.cdiv(K, BLOCK_K)

        for k_block in range(num_k_blocks):
            k_remaining = K - k_block * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_remaining)
            b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < k_remaining)

            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            acc += tl.dot(a, tl.trans(b), input_precision="ieee")

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c = acc.to(tl.bfloat16)
        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _persistent_gemm_large(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    num_tiles_m, num_tiles_n,
    num_cus: tl.constexpr,
):
    """Large-tile persistent GEMM (256x128)."""
    total_tiles = num_tiles_m * num_tiles_n
    cu_id = tl.program_id(0)

    for tile_idx in range(cu_id, total_tiles, num_cus):
        tile_m_id = tile_idx // num_tiles_n
        tile_n_id = tile_idx % num_tiles_n

        offs_m = tile_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tile_n_id * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        num_k_blocks = tl.cdiv(K, BLOCK_K)
        for k_block in range(num_k_blocks):
            k_remaining = K - k_block * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_remaining)
            b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < k_remaining)

            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)

            acc += tl.dot(a, tl.trans(b), input_precision="ieee")

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c = acc.to(tl.bfloat16)
        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


class OptimizedBatchInvariantGEMM:
    """Optimized batch-invariant GEMM with multiple strategies."""

    def __init__(self, num_cus=_NUM_CU_GFX950):
        self.num_cus = num_cus

    def __call__(self, A: torch.Tensor, B: torch.Tensor, strategy="large") -> torch.Tensor:
        assert A.dtype == torch.bfloat16 and B.dtype == torch.bfloat16
        M, K = A.shape
        N = B.shape[0]
        C = torch.empty(M, N, dtype=torch.bfloat16, device=A.device)
        grid = (self.num_cus,)

        if strategy == "pipeline":
            BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64
            _persistent_gemm_pipeline[grid](
                A, B, C, M, N, K,
                A.stride(0), A.stride(1),
                B.stride(0), B.stride(1),
                C.stride(0), C.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                num_cus=self.num_cus,
                num_tiles_m=triton.cdiv(M, BLOCK_M),
                num_tiles_n=triton.cdiv(N, BLOCK_N),
                num_warps=4, num_stages=2,
            )
        else:  # large
            BLOCK_M, BLOCK_N, BLOCK_K = 256, 128, 64
            _persistent_gemm_large[grid](
                A, B, C, M, N, K,
                A.stride(0), A.stride(1),
                B.stride(0), B.stride(1),
                C.stride(0), C.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                num_cus=self.num_cus,
                num_tiles_m=triton.cdiv(M, BLOCK_M),
                num_tiles_n=triton.cdiv(N, BLOCK_N),
                num_warps=8, num_stages=2,
            )
        return C


if __name__ == "__main__":
    import time

    print("=" * 70)
    print("Optimized Batch-Invariant GEMM — Strategy Comparison (gfx950)")
    print("=" * 70)

    gemm = OptimizedBatchInvariantGEMM()

    # Accuracy
    print("\n--- Accuracy ---")
    for M, K, N in [(128, 4096, 4096), (1024, 4096, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        for strategy in ["large", "pipeline"]:
            C = gemm(A, B, strategy=strategy)
            ref = torch.matmul(A.float(), B.float().T).to(torch.bfloat16)
            rel = ((C.float() - ref.float()).abs() / (ref.float().abs() + 1e-6)).mean().item()
            print(f"  M={M:4d} {strategy:10s}  rel_err={rel:.6f}  {'PASS' if rel < 0.02 else 'FAIL'}")

    # Batch invariance
    print("\n--- Batch Invariance ---")
    K, N = 4096, 4096
    A = torch.randn(256, K, dtype=torch.bfloat16, device='cuda')
    B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
    for strategy in ["large", "pipeline"]:
        C_big = gemm(A, B, strategy=strategy)
        C_small = gemm(A[:1], B, strategy=strategy)
        match = torch.equal(C_big[:1], C_small)
        print(f"  {strategy:10s} M=1 vs M=256: {'PASS' if match else 'FAIL'}")

    # Performance comparison
    print("\n--- Performance Comparison ---")
    print(f"  {'M':>6} {'K':>6} {'N':>6} {'Strategy':>10} {'TFLOPS':>8} {'Time(ms)':>10} {'Roofline%':>10}")
    print("  " + "-" * 58)
    for M, K, N in [(128, 4096, 4096), (512, 4096, 4096), (1024, 4096, 4096), (2048, 4096, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')

        for strategy in ["large", "pipeline"]:
            # Warmup
            for _ in range(20):
                gemm(A, B, strategy=strategy)
            torch.cuda.synchronize()

            start = time.time()
            iters = 100
            for _ in range(iters):
                gemm(A, B, strategy=strategy)
            torch.cuda.synchronize()
            elapsed = (time.time() - start) / iters
            tflops = 2.0 * M * N * K / elapsed / 1e12
            roofline = tflops / 2500.0 * 100
            print(f"  {M:6d} {K:6d} {N:6d} {strategy:>10} {tflops:8.1f} {elapsed*1000:10.3f} {roofline:9.1f}%")

    # torch.matmul comparison
    print("\n--- torch.matmul (rocBLAS) ---")
    for M, K, N in [(128, 4096, 4096), (1024, 4096, 4096), (2048, 4096, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        for _ in range(20): torch.matmul(A, B.T)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100): torch.matmul(A, B.T)
        torch.cuda.synchronize()
        elapsed = (time.time() - start) / 100
        tflops = 2.0 * M * N * K / elapsed / 1e12
        print(f"  M={M:4d}  {tflops:7.1f} TFLOPS ({tflops/2500*100:.1f}% roofline)")
