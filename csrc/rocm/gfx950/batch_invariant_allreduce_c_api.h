// C API for Batch-Invariant AllReduce
// Provides a stable interface for Python bindings

#ifndef BATCH_INVARIANT_ALLREDUCE_C_API_H
#define BATCH_INVARIANT_ALLREDUCE_C_API_H

#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle to the allreduce instance
typedef void* batch_invariant_allreduce_t;

// Create a new allreduce instance
batch_invariant_allreduce_t create_allreduce(int num_ranks, int num_tiles, int elements_per_tile);

// Destroy an allreduce instance
void destroy_allreduce(batch_invariant_allreduce_t handle);

// Set input data for a specific rank
void set_input(batch_invariant_allreduce_t handle, int rank, const float* data, size_t size);

// Get output data for a specific rank
void get_output(batch_invariant_allreduce_t handle, int rank, float* data, size_t size);

// Execute the allreduce operation
void run_allreduce(batch_invariant_allreduce_t handle);

// Check if P2P access is available between all ranks
bool check_p2p_access(batch_invariant_allreduce_t handle);

#ifdef __cplusplus
}
#endif

#endif // BATCH_INVARIANT_ALLREDUCE_C_API_H
