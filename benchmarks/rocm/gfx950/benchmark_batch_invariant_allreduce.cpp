// Benchmark for Batch-Invariant AllReduce
// Measures performance across different message sizes

#include "batch_invariant_allreduce_impl.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>

#define NUM_RANKS 8

struct BenchmarkConfig {
    int num_tiles;
    int tile_size;
    std::string description;
};

void benchmark_config(const BenchmarkConfig& config) {
    std::cout << "\n" << config.description << std::endl;
    std::cout << "  Tiles: " << config.num_tiles << ", Tile size: " << config.tile_size << " floats" << std::endl;
    
    int total_elements = config.num_tiles * config.tile_size;
    double total_size_mb = total_elements * sizeof(float) / (1024.0 * 1024.0);
    std::cout << "  Total size: " << std::fixed << std::setprecision(2) << total_size_mb << " MB" << std::endl;
    
    batch_invariant::PipelinedAllReduce allreduce(NUM_RANKS, config.num_tiles, config.tile_size);
    
    // Generate test data
    std::vector<std::vector<float>> inputs(NUM_RANKS);
    for (int r = 0; r < NUM_RANKS; r++) {
        inputs[r].resize(total_elements);
        for (int i = 0; i < total_elements; i++) {
            inputs[r][i] = (r + 1) * 0.125f;
        }
        allreduce.set_input(r, inputs[r].data(), total_elements * sizeof(float));
    }
    
    // Warmup
    std::cout << "  Warmup (10 iterations)..." << std::endl;
    for (int i = 0; i < 10; i++) {
        allreduce.run();
    }
    
    // Benchmark
    int num_iters = 100;
    std::cout << "  Benchmarking (" << num_iters << " iterations)..." << std::endl;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < num_iters; i++) {
        allreduce.run();
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    double avg_time_us = duration.count() / (double)num_iters;
    
    // Calculate bandwidth
    double bandwidth = allreduce.get_bandwidth_gbps(avg_time_us);
    
    std::cout << "  Results:" << std::endl;
    std::cout << "    Average time: " << std::fixed << std::setprecision(2) << avg_time_us << " us" << std::endl;
    std::cout << "    Bandwidth: " << std::fixed << std::setprecision(2) << bandwidth << " GB/s" << std::endl;
    
    // Verify correctness
    std::vector<float> output(total_elements);
    allreduce.get_output(0, output.data(), total_elements * sizeof(float));
    
    float expected = 0.0f;
    for (int r = 0; r < NUM_RANKS; r++) {
        expected += (r + 1) * 0.125f;
    }
    
    float max_error = 0.0f;
    for (int i = 0; i < total_elements; i++) {
        float error = std::abs(output[i] - expected);
        max_error = std::max(max_error, error);
    }
    
    std::cout << "    Correctness: " << (max_error < 1e-5f ? "PASS" : "FAIL") << std::endl;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Batch-Invariant AllReduce Benchmark" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Ranks: " << NUM_RANKS << std::endl;
    std::cout << "  RCCL baseline: 170.2 GB/s" << std::endl;
    
    // Define benchmark configurations
    std::vector<BenchmarkConfig> configs = {
        {8, 1024 * 1024 / 4, "Small message (8 MB)"},
        {8, 4 * 1024 * 1024 / 4, "Medium message (32 MB)"},
        {8, 16 * 1024 * 1024 / 4, "Large message (128 MB)"},
        {8, 64 * 1024 * 1024 / 4, "Extra large message (512 MB)"}
    };
    
    // Run benchmarks
    for (const auto& config : configs) {
        benchmark_config(config);
    }
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Benchmark complete" << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
