#!/usr/bin/env python3
"""
Performance benchmark for Batch-Invariant AllReduce Python bindings
"""

import sys
import time
import numpy as np
from pathlib import Path

# Add the module to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "tests" / "kernels" / "rocm" / "gfx950"))

from batch_invariant_allreduce import BatchInvariantAllReduce

def benchmark_config(num_tiles: int, elements_per_tile: int, description: str):
    """Benchmark a specific configuration"""
    print(f"\n{description}")
    print(f"  Tiles: {num_tiles}, Tile size: {elements_per_tile} floats")
    
    total_elements = num_tiles * elements_per_tile
    total_size_mb = total_elements * 4 / (1024 * 1024)  # 4 bytes per float
    print(f"  Total size: {total_size_mb:.2f} MB")
    
    # Create allreduce instance
    allreduce_op = BatchInvariantAllReduce(8, num_tiles, elements_per_tile)
    
    # Generate test data
    inputs = []
    for rank in range(8):
        data = np.full(total_elements, (rank + 1) * 0.125, dtype=np.float32)
        inputs.append(data)
        allreduce_op.set_input(rank, data)
    
    # Warmup
    print("  Warmup (10 iterations)...")
    for _ in range(10):
        allreduce_op.run()
    
    # Benchmark
    num_iters = 100
    print(f"  Benchmarking ({num_iters} iterations)...")
    
    start = time.perf_counter()
    for _ in range(num_iters):
        allreduce_op.run()
    end = time.perf_counter()
    
    avg_time_us = (end - start) * 1e6 / num_iters
    
    # Calculate bandwidth
    bandwidth = allreduce_op.get_bandwidth_gbps(avg_time_us)
    
    print(f"  Results:")
    print(f"    Average time: {avg_time_us:.2f} us")
    print(f"    Bandwidth: {bandwidth:.2f} GB/s")
    
    # Verify correctness
    output = allreduce_op.get_output(0)
    expected = sum((rank + 1) * 0.125 for rank in range(8))
    max_error = np.max(np.abs(output - expected))
    
    print(f"    Correctness: {'PASS' if max_error < 1e-5 else 'FAIL'}")
    
    return bandwidth


def main():
    print("========================================")
    print("Batch-Invariant AllReduce Python Benchmark")
    print("========================================")
    print("Configuration:")
    print("  Ranks: 8")
    print("  RCCL baseline: 170.2 GB/s")
    
    # Define benchmark configurations
    configs = [
        (8, 256 * 1024, "Small message (8 MB)"),
        (8, 1024 * 1024, "Medium message (32 MB)"),
        (8, 4 * 1024 * 1024, "Large message (128 MB)"),
        (8, 16 * 1024 * 1024, "Extra large message (512 MB)"),
    ]
    
    # Run benchmarks
    results = []
    for num_tiles, elements_per_tile, description in configs:
        bandwidth = benchmark_config(num_tiles, elements_per_tile, description)
        results.append((description, bandwidth))
    
    # Print summary
    print("\n========================================")
    print("Benchmark Summary")
    print("========================================")
    print(f"{'Configuration':<35} {'Bandwidth (GB/s)':>20} {'vs RCCL':>15}")
    print("-" * 70)
    
    for description, bandwidth in results:
        speedup = bandwidth / 170.2
        print(f"{description:<35} {bandwidth:>20.2f} {speedup:>14.2f}x")
    
    print("========================================")
    print("Benchmark complete")
    print("========================================")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
