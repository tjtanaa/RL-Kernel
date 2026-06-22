"""
FlyDSL Batch-Invariant GEMM for gfx950.

This module provides a wrapper around the FlyDSL preshuffle_gemm kernel
to make it easier to use in training workloads.
"""

import torch
import sys
import os
from functools import lru_cache

# Add flydsl to path if needed
flydsl_path = '/app/batchinv/batchinvflydsl'
if flydsl_path not in sys.path:
    sys.path.insert(0, flydsl_path)

from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight


@lru_cache(maxsize=128)
def _get_cached_gemm(M, N, K, tile_m, tile_n, tile_k):
    """Cache compiled FlyDSL GEMM kernels."""
    return FlyDSLGEMM(M=M, N=N, K=K, tile_m=tile_m, tile_n=tile_n, tile_k=tile_k)


def _get_shuffled_weight(weight):
    """Get shuffled weight, using object id as cache key."""
    # Use a simple cache based on tensor data pointer
    if not hasattr(_get_shuffled_weight, '_cache'):
        _get_shuffled_weight._cache = {}
    
    cache_key = weight.data_ptr()
    if cache_key not in _get_shuffled_weight._cache:
        _get_shuffled_weight._cache[cache_key] = shuffle_weight(weight, layout=(16, 16))
    
    return _get_shuffled_weight._cache[cache_key]


def _pad_to_multiple(tensor, target_shape, pad_value=0):
    """Pad tensor to target shape with zeros."""
    if tensor.shape == target_shape:
        return tensor
    
    padded = torch.full(target_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
    padded[:tensor.shape[0], :tensor.shape[1]] = tensor
    return padded


def _compute_padded_shape(M, N, K, tile_m=128, tile_n=128, tile_k=128):
    """Compute padded dimensions that are multiples of tile sizes."""
    M_padded = ((M + tile_m - 1) // tile_m) * tile_m
    N_padded = ((N + tile_n - 1) // tile_n) * tile_n
    K_padded = ((K + tile_k - 1) // tile_k) * tile_k
    return M_padded, N_padded, K_padded


class FlyDSLGEMM:
    """
    FlyDSL GEMM wrapper for batch-invariant matrix multiplication.

    Computes C = A @ B^T where A is [M, K] and B is [N, K].
    """

    def __init__(self, M=None, N=4096, K=4096, tile_m=128, tile_n=128, tile_k=128):
        """
        Initialize the FlyDSL GEMM kernel.

        Args:
            M: Batch size (None for dynamic)
            N: Output features
            K: Input features
            tile_m: Tile size for M dimension
            tile_n: Tile size for N dimension
            tile_k: Tile size for K dimension
        """
        self.M = M
        self.N = N
        self.K = K
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.tile_k = tile_k

        # Compile the kernel
        self.kernel = compile_preshuffle_gemm_a8(
            M=M if M is not None else 0,  # 0 means dynamic
            N=N,
            K=K,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            in_dtype='bf16',
            out_dtype='bf16',
            dsrd_preload=4,
            dvmem_preload=8,
            waves_per_eu=3,
            use_cshuffle_epilog=True,
            force_mfma_k16=False,
            xcd_swizzle=1,
        )

    def __call__(self, A, B, stream=None):
        """
        Compute C = A @ B^T.

        Args:
            A: Input tensor [M, K] in bf16
            B: Weight tensor [N, K] in bf16
            stream: CUDA stream (None for current stream)

        Returns:
            C: Output tensor [M, N] in bf16
        """
        M = A.shape[0]

        # Get cached shuffled B matrix
        B_shuffled = _get_shuffled_weight(B)

        # Create output tensor
        C = torch.empty((M, self.N), dtype=torch.bfloat16, device=A.device)

        # Create dummy scale and bias tensors
        scale_a = torch.empty(0, dtype=torch.float32, device=A.device)
        scale_b = torch.empty(0, dtype=torch.float32, device=A.device)
        bias = torch.empty(0, dtype=torch.bfloat16, device=A.device)

        # Get stream
        if stream is None:
            stream = torch.cuda.current_stream()

        # Launch kernel
        self.kernel(C, A, B_shuffled, scale_a, scale_b, bias, M, self.N, stream)

        return C


def flydsl_gemm_forward(A, B, stream=None):
    """
    Compute C = A @ B^T with proper padding for arbitrary sizes.

    Args:
        A: Input tensor [M, K] in bf16
        B: Weight tensor [N, K] in bf16
        stream: CUDA stream

    Returns:
        C: Output tensor [M, N] in bf16
    """
    M, K = A.shape
    N = B.shape[0]

    # Compute padded dimensions
    tile_m = min(128, max(64, M))
    tile_n = min(128, max(64, N))
    tile_k = min(128, max(64, K))

    M_padded, N_padded, K_padded = _compute_padded_shape(M, N, K, tile_m, tile_n, tile_k)

    # Pad tensors
    A_padded = _pad_to_multiple(A, (M_padded, K_padded))
    B_padded = _pad_to_multiple(B, (N_padded, K_padded))

    # Get cached GEMM instance
    gemm = _get_cached_gemm(M_padded, N_padded, K_padded, tile_m, tile_n, tile_k)

    # Compute
    C_padded = gemm(A_padded, B_padded, stream)

    # Extract result
    return C_padded[:M, :N]


def flydsl_gemm_backward_input(grad_output, weight, stream=None):
    """
    Compute grad_input = grad_output @ weight.

    For forward: output = input @ weight^T
    Backward: grad_input = grad_output @ weight

    Args:
        grad_output: Gradient of output [M, N] in bf16
        weight: Weight tensor [N, K] in bf16
        stream: CUDA stream

    Returns:
        grad_input: Gradient of input [M, K] in bf16
    """
    M, N = grad_output.shape
    K = weight.shape[1]

    # grad_input = grad_output @ weight
    # This is: [M, N] @ [N, K] -> [M, K]
    # FlyDSL computes: C = A @ B^T where B is [N_out, K_in] and gets shuffled
    # So we want: A = grad_output [M, N], B = weight^T [K, N]
    # Then: C = grad_output @ (weight^T)^T = grad_output @ weight ✓

    tile_m = min(128, max(64, M))
    tile_n = min(128, max(64, K))
    tile_k = min(128, max(64, N))

    M_padded, K_padded, N_padded = _compute_padded_shape(M, K, N, tile_m, tile_n, tile_k)

    # Prepare inputs - ensure contiguous memory layout
    grad_output_padded = _pad_to_multiple(grad_output, (M_padded, N_padded))
    weight_t = weight.t().contiguous()  # [K, N]
    # Don't shuffle weight_t - it's already in the right format for FlyDSL
    # FlyDSL will shuffle it internally when it's passed as B

    # Get cached GEMM instance
    gemm = _get_cached_gemm(M_padded, K_padded, N_padded, tile_m, tile_n, tile_k)

    # Compute grad_input
    grad_input_padded = gemm(grad_output_padded, weight_t, stream)

    # Extract result
    return grad_input_padded[:M, :K]


def flydsl_gemm_backward_weight(grad_output, input, stream=None):
    """
    Compute grad_weight = grad_output^T @ input.

    For forward: output = input @ weight^T
    Backward: grad_weight = grad_output^T @ input

    Args:
        grad_output: Gradient of output [M, N] in bf16
        input: Input tensor [M, K] in bf16
        stream: CUDA stream

    Returns:
        grad_weight: Gradient of weight [N, K] in bf16
    """
    M, N = grad_output.shape
    K = input.shape[1]

    # grad_weight = grad_output^T @ input
    # This is: [N, M] @ [M, K] -> [N, K]
    # FlyDSL computes: C = A @ B^T where B is [N_out, K_in] and gets shuffled
    # So: A = grad_output^T [N, M], B = input^T [K, M]
    # Then: C = grad_output^T @ (input^T)^T = grad_output^T @ input ✓

    tile_m = min(128, max(64, N))
    tile_n = min(128, max(64, K))
    tile_k = min(128, max(64, M))

    N_padded, K_padded, M_padded = _compute_padded_shape(N, K, M, tile_m, tile_n, tile_k)

    # Prepare inputs - ensure contiguous memory layout and padding
    grad_output_t = grad_output.t().contiguous()  # [N, M]
    grad_output_t_padded = _pad_to_multiple(grad_output_t, (N_padded, M_padded))
    input_t = input.t().contiguous()  # [K, M]
    input_t_padded = _pad_to_multiple(input_t, (K_padded, M_padded))
    # Don't shuffle input_t_padded - FlyDSL will shuffle it internally

    # Get cached GEMM instance
    gemm = _get_cached_gemm(N_padded, K_padded, M_padded, tile_m, tile_n, tile_k)

    # Compute grad_weight
    grad_weight_padded = gemm(grad_output_t_padded, input_t_padded, stream)

    # Extract result
    return grad_weight_padded[:N, :K]
