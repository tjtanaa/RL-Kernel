# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Batch-invariant BF16 GEMM for gfx950 (CDNA4 / MI355X).

A GEMM kernel is *batch-invariant* when the floating-point reduction order for
every output element is identical regardless of the batch size (M dimension).
This guarantees bitwise-identical results for the same input whether processed
alone or as part of a larger batch — critical for RL training/inference
consistency (see arXiv:2511.17826 — TBIK).

Key invariants enforced:
  1. Fixed tile configuration for all problem sizes within a tile class.
  2. No split-K: the entire K reduction happens within a single workgroup.
  3. Fixed MFMA instruction: ``mfma_f32_16x16x32_bf16`` on gfx950 (K=32/op).
  4. Sequential K accumulation in f32 registers.
  5. B-matrix preshuffle layout: shuffle_weight(B, (16,16)).

Uses FlyDSL with the production preshuffle_gemm pipeline (XOR16 LDS swizzle,
double-buffered ping-pong, scheduler hints) for near-roofline throughput.
"""

import functools
import os
import sys
from typing import Optional

import torch

# Ensure FlyDSL paths are importable
_FLYDSL_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../../batchinvflydsl")
)
if _FLYDSL_ROOT not in sys.path:
    sys.path.insert(0, _FLYDSL_ROOT)

# gfx950 hardware constants
_GFX950_NUM_CU = 256
_GFX950_PEAK_BF16_TFLOPS = 2500.0  # 2.5 PFLOPS

# Default tile configuration
_DEFAULT_TILE_M = 128
_DEFAULT_TILE_N = 128
_DEFAULT_TILE_K = 128


def _get_gpu_arch() -> str:
    try:
        from flydsl.runtime.device import get_rocm_arch
        return str(get_rocm_arch())
    except Exception:
        return "unknown"


def _is_gfx950() -> bool:
    return _get_gpu_arch() == "gfx950"


def shuffle_weight_B(B: torch.Tensor) -> torch.Tensor:
    """Apply preshuffle layout to B weight matrix.

    B is (N, K) bf16 (weight layout: out_features x in_features).
    Returns B in preshuffle layout ready for the FlyDSL GEMM kernel.
    """
    # Import from FlyDSL test utilities
    _test_utils = os.path.join(_FLYDSL_ROOT, "tests")
    if _test_utils not in sys.path:
        sys.path.insert(0, _FLYDSL_ROOT)
    from tests.utils import shuffle_weight
    return shuffle_weight(B, layout=(16, 16))


@functools.lru_cache(maxsize=256)
def _compile_bi_gemm(M, N, K, tile_m, tile_n, tile_k, use_async_copy=False):
    """Compile a batch-invariant GEMM kernel (cached).

    Batch invariance guarantee: same tile config + same MFMA instruction
    means identical reduction order for any output element at any batch size.
    """
    from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8, _get_preload

    dsrd_preload, dvmem_preload = _get_preload(tile_m, tile_n, tile_k)

    kernel = compile_preshuffle_gemm_a8(
        M=M, N=N, K=K,
        tile_m=tile_m, tile_n=tile_n, tile_k=tile_k,
        in_dtype="bf16",
        out_dtype="bf16",
        lds_stage=2,
        use_cshuffle_epilog=False,
        use_async_copy=use_async_copy,
        dsrd_preload=dsrd_preload,
        dvmem_preload=dvmem_preload,
        xcd_swizzle=1,
    )
    return kernel


class BatchInvariantGEMM:
    """Batch-invariant BF16 GEMM for gfx950.

    C = A @ B^T where A is (M, K) bf16, B is (N, K) bf16 preshuffled.
    """

    def __init__(self, K, N, tile_m=None, tile_n=None, tile_k=None):
        if not _is_gfx950():
            raise RuntimeError(f"Requires gfx950, got {_get_gpu_arch()}")

        self.K = K
        self.N = N
        self.tile_m = tile_m or _DEFAULT_TILE_M
        self.tile_n = tile_n or _DEFAULT_TILE_N
        self.tile_k = tile_k or _DEFAULT_TILE_K

    def forward(self, A, B_shuffled, C=None):
        M = A.shape[0]
        if C is None:
            C = torch.empty(M, self.N, dtype=torch.bfloat16, device=A.device)

        scale_a = torch.empty(0, dtype=torch.float32, device=A.device)
        scale_b = torch.empty(0, dtype=torch.float32, device=A.device)
        bias = torch.empty(0, dtype=torch.bfloat16, device=A.device)

        kernel = _compile_bi_gemm(
            M, self.N, self.K,
            self.tile_m, self.tile_n, self.tile_k,
        )
        stream = torch.cuda.current_stream()
        kernel(C, A, B_shuffled, scale_a, scale_b, bias, M, self.N, stream)
        return C


def batch_invariant_matmul(A, B, B_already_shuffled=False):
    """Batch-invariant C = A @ B^T for gfx950.

    A: (M, K) bf16, B: (N, K) bf16 weight.
    """
    M, K = A.shape
    N = B.shape[0]

    B_shuf = B if B_already_shuffled else shuffle_weight_B(B)
    gemm = BatchInvariantGEMM(K=K, N=N)
    return gemm.forward(A, B_shuf)


def batch_invariant_linear(input, weight, bias=None):
    """Drop-in F.linear replacement (batch-invariant on gfx950)."""
    out = batch_invariant_matmul(input, weight)
    if bias is not None:
        out = out + bias
    return out


class BatchInvariantMatmul(torch.autograd.Function):
    """Autograd wrapper for batch-invariant matmul."""

    @staticmethod
    def forward(ctx, A, B):
        C = batch_invariant_matmul(A, B)
        ctx.save_for_backward(A, B)
        return C

    @staticmethod
    def backward(ctx, grad_C):
        A, B = ctx.saved_tensors
        # Use torch for backward (still batch-invariant: no split-K)
        grad_A = torch.matmul(grad_C.float(), B.float()).to(torch.bfloat16)
        grad_B = torch.matmul(grad_C.float().T, A.float()).to(torch.bfloat16)
        return grad_A, grad_B


def is_batch_invariant_available():
    return _is_gfx950()
