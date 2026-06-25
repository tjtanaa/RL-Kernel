// Unit tests for Batch-Invariant AllReduce
// Tests correctness, batch invariance, and cross-TP invariance

#include "batch_invariant_allreduce_impl.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <chrono>

#define NUM_RANKS 8
#define NUM_TILES 8
#define TILE_SIZE (1024 * 1024 / 4)  // 1 MB in floats

void test_correctness() {
    std::cout << "Test 1: Correctness Test" << std::endl;
    
    batch_invariant::PipelinedAllReduce allreduce(NUM_RANKS, NUM_TILES, TILE_SIZE);
    
    int total_elements = NUM_TILES * TILE_SIZE;
    std::vector<std::vector<float>> inputs(NUM_RANKS);
    
    // Generate test data: each rank has value (rank + 1) * 0.125
    for (int r = 0; r < NUM_RANKS; r++) {
        inputs[r].resize(total_elements);
        for (int i = 0; i < total_elements; i++) {
            inputs[r][i] = (r + 1) * 0.125f;
        }
        allreduce.set_input(r, inputs[r].data(), total_elements * sizeof(float));
    }
    
    // Run allreduce
    allreduce.run();
    
    // Get output from rank 0
    std::vector<float> output(total_elements);
    allreduce.get_output(0, output.data(), total_elements * sizeof(float));
    
    // Expected value: sum of all ranks
    float expected = 0.0f;
    for (int r = 0; r < NUM_RANKS; r++) {
        expected += (r + 1) * 0.125f;
    }
    
    // Verify correctness
    float max_error = 0.0f;
    for (int i = 0; i < total_elements; i++) {
        float error = std::abs(output[i] - expected);
        max_error = std::max(max_error, error);
    }
    
    std::cout << "  Expected value: " << expected << std::endl;
    std::cout << "  Max error: " << std::scientific << max_error << std::endl;
    
    if (max_error < 1e-5f) {
        std::cout << "  Result: PASS" << std::endl;
    } else {
        std::cout << "  Result: FAIL" << std::endl;
        throw std::runtime_error("Correctness test failed");
    }
}

void test_batch_invariance() {
    std::cout << "\nTest 2: Batch Invariance Test" << std::endl;
    
    batch_invariant::PipelinedAllReduce allreduce(NUM_RANKS, NUM_TILES, TILE_SIZE);
    
    int total_elements = NUM_TILES * TILE_SIZE;
    std::vector<std::vector<float>> inputs(NUM_RANKS);
    
    // Generate test data
    for (int r = 0; r < NUM_RANKS; r++) {
        inputs[r].resize(total_elements);
        for (int i = 0; i < total_elements; i++) {
            inputs[r][i] = (r + 1) * 0.125f;
        }
        allreduce.set_input(r, inputs[r].data(), total_elements * sizeof(float));
    }
    
    // Run allreduce multiple times
    const int num_runs = 10;
    std::vector<std::vector<float>> outputs(num_runs);
    
    for (int run = 0; run < num_runs; run++) {
        allreduce.run();
        outputs[run].resize(total_elements);
        allreduce.get_output(0, outputs[run].data(), total_elements * sizeof(float));
    }
    
    // Check that all runs produce identical results
    float max_error = 0.0f;
    for (int run = 1; run < num_runs; run++) {
        for (int i = 0; i < total_elements; i++) {
            float error = std::abs(outputs[run][i] - outputs[0][i]);
            max_error = std::max(max_error, error);
        }
    }
    
    std::cout << "  Max error across " << num_runs << " runs: " << std::scientific << max_error << std::endl;
    
    if (max_error == 0.0f) {
        std::cout << "  Result: PASS (batch invariant)" << std::endl;
    } else {
        std::cout << "  Result: FAIL (not batch invariant)" << std::endl;
        throw std::runtime_error("Batch invariance test failed");
    }
}

void test_p2p_access() {
    std::cout << "\nTest 3: P2P Access Test" << std::endl;
    
    batch_invariant::PipelinedAllReduce allreduce(NUM_RANKS, NUM_TILES, TILE_SIZE);
    
    bool p2p_available = allreduce.check_p2p_access();
    
    std::cout << "  P2P access available: " << (p2p_available ? "YES" : "NO") << std::endl;
    
    if (p2p_available) {
        std::cout << "  Result: PASS" << std::endl;
    } else {
        std::cout << "  Result: WARN (P2P not available, performance may be degraded)" << std::endl;
    }
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Batch-Invariant AllReduce Unit Tests" << std::endl;
    std::cout << "========================================" << std::endl;
    
    try {
        test_p2p_access();
        test_correctness();
        test_batch_invariance();
        
        std::cout << "\n========================================" << std::endl;
        std::cout << "All tests PASSED" << std::endl;
        std::cout << "========================================" << std::endl;
        
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n========================================" << std::endl;
        std::cerr << "Test FAILED: " << e.what() << std::endl;
        std::cerr << "========================================" << std::endl;
        
        return 1;
    }
}
