#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Batch-invariant BF16 GEMM for gfx950 using Triton persistent kernels.

Based on vLLM's batch-invariant approach:
  - Persistent kernel: grid size = num_CUs (fixed, 256 for gfx950)
  - Each CU iterates over multiple output tiles
  - No split-K: entire K reduction within single workgroup
  - Fixed tile config: same tiles for all batch sizes
  - tl.dot generates MFMA on gfx950

This gives both batch invariance AND near-roofline performance.
"""

import torch
import triton
import triton.language as tl

# gfx950: 256 CUs, 160 KB LDS per CU
_NUM_CU_GFX950 = 256


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 256, 'BLOCK_N': 256, 'BLOCK_K': 64,
                        'num_warps': 8, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 256, 'BLOCK_N': 128, 'BLOCK_K': 64,
                        'num_warps': 8, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64,
                        'num_warps': 8, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64,
                        'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 128,
                        'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 64,
                        'num_warps': 4, 'num_stages': 2}),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def _persistent_gemm_kernel(
    # Pointers
    A_ptr, B_ptr, C_ptr,
    # Matrix dimensions
    M, N, K,
    # Strides
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    # Tile sizes (autotuned)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    # Grid config
    num_tiles_m, num_tiles_n,
    num_cus: tl.constexpr,
):
    """Persistent GEMM: each CU processes multiple tiles sequentially."""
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

            # tl.dot on gfx950 generates MFMA instructions
            # "ieee" precision for batch invariance (exact bf16 accumulation)
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c = acc.to(tl.bfloat16)
        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _persistent_gemm_kernel_notune(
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
    """Persistent GEMM without autotuning (fixed config for batch invariance)."""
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


class BatchInvariantTritonGEMM:
    """Batch-invariant BF16 GEMM using Triton persistent kernels."""

    def __init__(self, num_cus: int = _NUM_CU_GFX950, use_autotune: bool = False):
        self.num_cus = num_cus
        self.use_autotune = use_autotune

    def __call__(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        assert A.dtype == torch.bfloat16 and B.dtype == torch.bfloat16
        assert A.is_contiguous() and B.is_contiguous()

        M, K = A.shape
        N = B.shape[0]
        C = torch.empty(M, N, dtype=torch.bfloat16, device=A.device)

        grid = (self.num_cus,)

        if self.use_autotune:
            kernel = _persistent_gemm_kernel
            # Autotuner will select BLOCK_M/N/K
            kernel[grid](
                A, B, C,
                M, N, K,
                A.stride(0), A.stride(1),
                B.stride(0), B.stride(1),
                C.stride(0), C.stride(1),
                num_cus=self.num_cus,
                num_tiles_m=triton.cdiv(M, 128),
                num_tiles_n=triton.cdiv(N, 128),
            )
        else:
            kernel = _persistent_gemm_kernel_notune
            # Fixed tile config for batch invariance
            # 128x128x64 gives best balance: 256 tiles for M=1024, N=4096
            BLOCK_M = 128
            BLOCK_N = 128
            BLOCK_K = 64
            kernel[grid](
                A, B, C,
                M, N, K,
                A.stride(0), A.stride(1),
                B.stride(0), B.stride(1),
                C.stride(0), C.stride(1),
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                num_cus=self.num_cus,
                num_tiles_m=triton.cdiv(M, BLOCK_M),
                num_tiles_n=triton.cdiv(N, BLOCK_N),
                num_warps=4,
                num_stages=2,
            )

        return C


# Global instance
_bi_gemm = None


def batch_invariant_matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Batch-invariant BF16 matmul using Triton persistent kernel."""
    global _bi_gemm
    if _bi_gemm is None:
        _bi_gemm = BatchInvariantTritonGEMM()
    return _bi_gemm(A, B)


def batch_invariant_linear(input, weight, bias=None):
    """Drop-in F.linear replacement (batch-invariant on gfx950)."""
    out = batch_invariant_matmul(input, weight)
    if bias is not None:
        out = out + bias
    return out


if __name__ == "__main__":
    import time

    print("=" * 70)
    print("Batch-Invariant Triton GEMM Test (gfx950)")
    print("=" * 70)

    # Accuracy test
    print("\n--- Accuracy ---")
    all_pass = True
    for M, K, N in [(1, 4096, 4096), (64, 4096, 4096), (128, 4096, 4096),
                     (256, 4096, 4096), (64, 8192, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        C = batch_invariant_matmul(A, B)
        ref = torch.matmul(A.float(), B.float().T).to(torch.bfloat16)
        rel = ((C.float() - ref.float()).abs() / (ref.float().abs() + 1e-6)).mean().item()
        ok = rel < 0.02
        all_pass = all_pass and ok
        print(f"  M={M:4d} K={K:5d} N={N:5d}  rel_err={rel:.6f}  {'PASS' if ok else 'FAIL'}")

    # Batch invariance
    print("\n--- Batch Invariance ---")
    K, N = 4096, 4096
    for M1, M2 in [(1, 64), (4, 128), (16, 256)]:
        A = torch.randn(M2, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        C_big = batch_invariant_matmul(A, B)
        C_small = batch_invariant_matmul(A[:M1], B)
        match = torch.equal(C_big[:M1], C_small)
        all_pass = all_pass and match
        print(f"  M={M1} vs M={M2}: {'PASS' if match else 'FAIL'}")

    # Performance
    print("\n--- Performance ---")
    print(f"  {'M':>6} {'K':>6} {'N':>6} {'TFLOPS':>8} {'Time(ms)':>10} {'Roofline%':>10}")
    print("  " + "-" * 48)
    for M, K, N in [(128, 4096, 4096), (256, 4096, 4096),
                     (512, 4096, 4096), (1024, 4096, 4096),
                     (128, 8192, 8192)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        # Warmup (includes autotune)
        for _ in range(20):
            batch_invariant_matmul(A, B)
        torch.cuda.synchronize()
        start = time.time()
        iters = 100
        for _ in range(iters):
            batch_invariant_matmul(A, B)
        torch.cuda.synchronize()
        elapsed = (time.time() - start) / iters
        tflops = 2.0 * M * N * K / elapsed / 1e12
        roofline = tflops / 2500.0 * 100
        print(f"  {M:6d} {K:6d} {N:6d} {tflops:8.1f} {elapsed*1000:10.3f} {roofline:9.1f}%")

    # Compare with torch.matmul
    print("\n--- torch.matmul Comparison ---")
    for M, K, N in [(128, 4096, 4096), (1024, 4096, 4096)]:
        A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
        for _ in range(20): torch.matmul(A, B.T)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100): torch.matmul(A, B.T)
        torch.cuda.synchronize()
        elapsed = (time.time() - start) / 100
        tflops = 2.0 * M * N * K / elapsed / 1e12
        print(f"  torch.matmul M={M}: {tflops:.1f} TFLOPS ({tflops/2500*100:.1f}% roofline)")

    print(f"\n{'='*70}")
    print(f"  ALL TESTS: {'PASS' if all_pass else 'FAIL'}")
    print(f"{'='*70}")
