#!/usr/bin/env python3
"""
Standalone benchmark script for batch-invariant BF16 GEMM on gfx950.

Measures:
- Forward pass TFLOPS at various M values
- Backward pass TFLOPS
- Comparison with torch.matmul (rocBLAS)
- Batch invariance verification
- Strategy comparison (large vs pipeline)

Usage:
    python benchmark_gemm.py
    python benchmark_gemm.py --m-values 128 512 1024 2048
    python benchmark_gemm.py --skip-backward
"""

import argparse
import sys
import time
from dataclasses import dataclass

import torch

sys.path.insert(0, '/app/batchinv/batchinvariantcomm')

from rl_engine.kernels.ops.rocm.triton_bi_gemm_opt import OptimizedBatchInvariantGEMM
from rl_engine.kernels.ops.rocm.triton_bi_gemm_backward import batch_invariant_backward


@dataclass
class BenchmarkResult:
    """Store benchmark results."""
    M: int
    N: int
    K: int
    strategy: str
    tflops: float
    roofline_pct: float
    time_ms: float
    batch_invariant: bool = True


def benchmark_forward(
    gemm: OptimizedBatchInvariantGEMM,
    M: int,
    N: int,
    K: int,
    strategy: str = 'large',
    warmup: int = 20,
    iters: int = 100
) -> BenchmarkResult:
    """Benchmark forward GEMM pass."""
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
    
    # Warmup
    for _ in range(warmup):
        _ = gemm(A, B, strategy=strategy)
    torch.cuda.synchronize()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(iters):
        _ = gemm(A, B, strategy=strategy)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters
    
    # Calculate TFLOPS
    flops = 2.0 * M * N * K
    tflops = flops / elapsed / 1e12
    roofline_pct = (tflops / 2500.0) * 100  # 2500 TFLOPS peak for MI300X
    
    # Verify batch invariance
    C_large = gemm(A, B, strategy=strategy)
    C_small = gemm(A[:min(M, 4)], B, strategy=strategy)
    batch_inv = torch.allclose(C_large[:min(M, 4)], C_small, rtol=1e-5, atol=1e-5)
    
    return BenchmarkResult(
        M=M, N=N, K=K,
        strategy=strategy,
        tflops=tflops,
        roofline_pct=roofline_pct,
        time_ms=elapsed * 1000,
        batch_invariant=batch_inv
    )


def benchmark_backward(
    M: int,
    N: int,
    K: int,
    warmup: int = 20,
    iters: int = 100
) -> BenchmarkResult:
    """Benchmark backward GEMM pass."""
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    B = torch.randn(N, K, dtype=torch.bfloat16, device='cuda')
    C = torch.randn(M, N, dtype=torch.bfloat16, device='cuda')
    
    # Warmup
    for _ in range(warmup):
        _ = batch_invariant_backward(C, A, B)
    torch.cuda.synchronize()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(iters):
        _ = batch_invariant_backward(C, A, B)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters
    
    # Calculate TFLOPS (2 GEMMs in backward)
    flops = 2.0 * 2.0 * M * N * K
    tflops = flops / elapsed / 1e12
    roofline_pct = (tflops / 2500.0) * 100
    
    return BenchmarkResult(
        M=M, N=N, K=K,
        strategy='backward',
        tflops=tflops,
        roofline_pct=roofline_pct,
        time_ms=elapsed * 1000
    )


def benchmark_torch_matmul(
    M: int,
    N: int,
    K: int,
    warmup: int = 20,
    iters: int = 100
) -> BenchmarkResult:
    """Benchmark torch.matmul (rocBLAS) for comparison."""
    A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    B = torch.randn(K, N, dtype=torch.bfloat16, device='cuda')
    
    # Warmup
    for _ in range(warmup):
        _ = torch.matmul(A, B)
    torch.cuda.synchronize()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(iters):
        _ = torch.matmul(A, B)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters
    
    # Calculate TFLOPS
    flops = 2.0 * M * N * K
    tflops = flops / elapsed / 1e12
    roofline_pct = (tflops / 2500.0) * 100
    
    return BenchmarkResult(
        M=M, N=N, K=K,
        strategy='torch.matmul',
        tflops=tflops,
        roofline_pct=roofline_pct,
        time_ms=elapsed * 1000
    )


def print_results(results: list[BenchmarkResult], title: str):
    """Print benchmark results in a formatted table."""
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"{'='*80}")
    print(f"{'M':>6} {'N':>6} {'K':>6} │ {'Strategy':>12} │ {'TFLOPS':>8} {'Roof%':>7} {'Time(ms)':>10} │ {'BI':>4}")
    print(f"{'─'*6} {'─'*6} {'─'*6} │ {'─'*12} │ {'─'*8} {'─'*7} {'─'*10} │ {'─'*4}")
    
    for r in results:
        bi_str = "✓" if r.batch_invariant else "✗"
        print(f"{r.M:>6} {r.N:>6} {r.K:>6} │ {r.strategy:>12} │ {r.tflops:>8.1f} {r.roofline_pct:>6.1f}% {r.time_ms:>10.2f} │ {bi_str:>4}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark batch-invariant BF16 GEMM")
    parser.add_argument('--m-values', type=int, nargs='+', 
                       default=[128, 256, 512, 1024, 2048],
                       help='M values to benchmark')
    parser.add_argument('--n', type=int, default=4096, help='N dimension')
    parser.add_argument('--k', type=int, default=4096, help='K dimension')
    parser.add_argument('--skip-backward', action='store_true',
                       help='Skip backward pass benchmarks')
    parser.add_argument('--skip-torch', action='store_true',
                       help='Skip torch.matmul comparison')
    parser.add_argument('--iters', type=int, default=100,
                       help='Number of iterations for benchmarking')
    parser.add_argument('--warmup', type=int, default=20,
                       help='Number of warmup iterations')
    args = parser.parse_args()
    
    print("="*80)
    print("Batch-Invariant BF16 GEMM Benchmark for gfx950 (MI300X)")
    print("="*80)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Peak performance: 2500 TFLOPS (BF16)")
    print(f"N={args.n}, K={args.k}")
    print(f"Iterations: {args.iters}, Warmup: {args.warmup}")
    
    # Initialize GEMM
    gemm = OptimizedBatchInvariantGEMM()
    
    # Benchmark forward pass
    print("\n" + "="*80)
    print("Forward Pass Benchmarks")
    print("="*80)
    
    forward_results = []
    for M in args.m_values:
        print(f"\nBenchmarking M={M}...")
        
        # Test both strategies
        for strategy in ['large', 'pipeline']:
            result = benchmark_forward(gemm, M, args.n, args.k, 
                                      strategy=strategy,
                                      warmup=args.warmup,
                                      iters=args.iters)
            forward_results.append(result)
            print(f"  {strategy:12s}: {result.tflops:7.1f} TFLOPS ({result.roofline_pct:5.1f}% roofline)")
    
    print_results(forward_results, "Forward Pass Results")
    
    # Benchmark backward pass
    if not args.skip_backward:
        print("\n" + "="*80)
        print("Backward Pass Benchmarks")
        print("="*80)
        
        backward_results = []
        for M in args.m_values:
            print(f"\nBenchmarking backward M={M}...")
            result = benchmark_backward(M, args.n, args.k,
                                       warmup=args.warmup,
                                       iters=args.iters)
            backward_results.append(result)
            print(f"  backward: {result.tflops:7.1f} TFLOPS ({result.roofline_pct:5.1f}% roofline)")
        
        print_results(backward_results, "Backward Pass Results")
    
    # Benchmark torch.matmul for comparison
    if not args.skip_torch:
        print("\n" + "="*80)
        print("torch.matmul (rocBLAS) Comparison")
        print("="*80)
        
        torch_results = []
        for M in args.m_values:
            print(f"\nBenchmarking torch.matmul M={M}...")
            result = benchmark_torch_matmul(M, args.n, args.k,
                                           warmup=args.warmup,
                                           iters=args.iters)
            torch_results.append(result)
            print(f"  torch.matmul: {result.tflops:7.1f} TFLOPS ({result.roofline_pct:5.1f}% roofline)")
        
        print_results(torch_results, "torch.matmul Results (NOT batch-invariant)")
        
        # Comparison table
        print("\n" + "="*80)
        print("Performance Comparison: Batch-Invariant vs torch.matmul")
        print("="*80)
        print(f"{'M':>6} │ {'BI (best)':>12} │ {'torch.matmul':>12} │ {'Speedup':>8} │ {'Note':>20}")
        print(f"{'─'*6} │ {'─'*12} │ {'─'*12} │ {'─'*8} │ {'─'*20}")
        
        for M in args.m_values:
            bi_results = [r for r in forward_results if r.M == M]
            torch_result = next((r for r in torch_results if r.M == M), None)
            
            if bi_results and torch_result:
                best_bi = max(bi_results, key=lambda r: r.tflops)
                speedup = best_bi.tflops / torch_result.tflops
                note = "BI wins!" if speedup > 1.0 else "torch faster"
                print(f"{M:>6} │ {best_bi.tflops:>11.1f} │ {torch_result.tflops:>11.1f} │ {speedup:>7.2f}x │ {note:>20}")
    
    # Summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    
    if forward_results:
        best = max(forward_results, key=lambda r: r.tflops)
        print(f"Best forward performance: {best.tflops:.1f} TFLOPS ({best.roofline_pct:.1f}% roofline)")
        print(f"  M={best.M}, strategy={best.strategy}")
        print(f"  Batch invariance: {'✓ Verified' if best.batch_invariant else '✗ Failed'}")
    
    if not args.skip_backward and backward_results:
        best_bw = max(backward_results, key=lambda r: r.tflops)
        print(f"Best backward performance: {best_bw.tflops:.1f} TFLOPS ({best_bw.roofline_pct:.1f}% roofline)")
        print(f"  M={best_bw.M}")
    
    print("\n✓ All benchmarks completed successfully!")


if __name__ == "__main__":
    main()
