#!/usr/bin/env python3
"""
Unit tests for Python bindings of Batch-Invariant AllReduce
"""

import sys
import numpy as np
from pathlib import Path

# Add the module to path
sys.path.insert(0, str(Path(__file__).parent))

from batch_invariant_allreduce import BatchInvariantAllReduce, allreduce

def test_p2p_access():
    """Test 1: P2P Access Test"""
    print("Test 1: P2P Access Test")
    
    # Create instance with 8 ranks, 8 tiles, 1 MB per tile
    elements_per_tile = 256 * 1024  # 256K floats = 1 MB
    allreduce_op = BatchInvariantAllReduce(8, 8, elements_per_tile)
    
    p2p_available = allreduce_op.check_p2p_access()
    print(f"  P2P access available: {'YES' if p2p_available else 'NO'}")
    
    if p2p_available:
        print("  Result: PASS")
        return True
    else:
        print("  Result: WARN (P2P not available, performance may be degraded)")
        return True


def test_correctness():
    """Test 2: Correctness Test"""
    print("\nTest 2: Correctness Test")
    
    # Create instance with 8 ranks, 8 tiles, 1 MB per tile
    elements_per_tile = 256 * 1024  # 256K floats = 1 MB
    total_elements = 8 * elements_per_tile
    
    allreduce_op = BatchInvariantAllReduce(8, 8, elements_per_tile)
    
    # Generate test data: each rank has value (rank + 1) * 0.125
    inputs = []
    for rank in range(8):
        data = np.full(total_elements, (rank + 1) * 0.125, dtype=np.float32)
        inputs.append(data)
        allreduce_op.set_input(rank, data)
    
    # Run allreduce
    allreduce_op.run()
    
    # Get output from rank 0
    output = allreduce_op.get_output(0)
    
    # Expected value: sum of all ranks
    expected = sum((rank + 1) * 0.125 for rank in range(8))
    
    # Verify correctness
    max_error = np.max(np.abs(output - expected))
    
    print(f"  Expected value: {expected}")
    print(f"  Max error: {max_error:.6e}")
    
    if max_error < 1e-5:
        print("  Result: PASS")
        return True
    else:
        print("  Result: FAIL")
        return False


def test_batch_invariance():
    """Test 3: Batch Invariance Test"""
    print("\nTest 3: Batch Invariance Test")
    
    # Create instance with 8 ranks, 8 tiles, 1 MB per tile
    elements_per_tile = 256 * 1024  # 256K floats = 1 MB
    total_elements = 8 * elements_per_tile
    
    allreduce_op = BatchInvariantAllReduce(8, 8, elements_per_tile)
    
    # Generate test data
    inputs = []
    for rank in range(8):
        data = np.full(total_elements, (rank + 1) * 0.125, dtype=np.float32)
        inputs.append(data)
        allreduce_op.set_input(rank, data)
    
    # Run allreduce multiple times
    num_runs = 10
    outputs = []
    
    for run in range(num_runs):
        allreduce_op.run()
        output = allreduce_op.get_output(0)
        outputs.append(output.copy())
    
    # Check that all runs produce identical results
    max_error = 0.0
    for run in range(1, num_runs):
        error = np.max(np.abs(outputs[run] - outputs[0]))
        max_error = max(max_error, error)
    
    print(f"  Max error across {num_runs} runs: {max_error:.6e}")
    
    if max_error == 0.0:
        print("  Result: PASS (batch invariant)")
        return True
    else:
        print("  Result: FAIL (not batch invariant)")
        return False


def test_simple_allreduce():
    """Test 4: Simple AllReduce Function"""
    print("\nTest 4: Simple AllReduce Function")
    
    # Create test data
    data = np.full(256 * 1024, 0.5, dtype=np.float32)  # 1 MB
    
    # Run simple allreduce
    output = allreduce(data, num_tiles=8)
    
    # Expected: 8 ranks * 0.5 = 4.0
    expected = 8 * 0.5
    max_error = np.max(np.abs(output - expected))
    
    print(f"  Expected value: {expected}")
    print(f"  Max error: {max_error:.6e}")
    
    if max_error < 1e-5:
        print("  Result: PASS")
        return True
    else:
        print("  Result: FAIL")
        return False


def main():
    print("========================================")
    print("Batch-Invariant AllReduce Python Tests")
    print("========================================")
    
    try:
        results = []
        results.append(("P2P Access", test_p2p_access()))
        results.append(("Correctness", test_correctness()))
        results.append(("Batch Invariance", test_batch_invariance()))
        results.append(("Simple AllReduce", test_simple_allreduce()))
        
        print("\n========================================")
        print("Test Summary")
        print("========================================")
        
        all_passed = True
        for name, passed in results:
            status = "PASS" if passed else "FAIL"
            print(f"  {name}: {status}")
            if not passed:
                all_passed = False
        
        print("========================================")
        if all_passed:
            print("All tests PASSED")
            return 0
        else:
            print("Some tests FAILED")
            return 1
    
    except Exception as e:
        print(f"\n========================================")
        print(f"Test FAILED with exception: {e}")
        print("========================================")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
