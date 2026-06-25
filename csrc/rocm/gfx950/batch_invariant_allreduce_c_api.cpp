// C API implementation for Batch-Invariant AllReduce
// Wraps the C++ PipelinedAllReduce class

#include "batch_invariant_allreduce_c_api.h"
#include "batch_invariant_allreduce_impl.h"

extern "C" {

batch_invariant_allreduce_t create_allreduce(int num_ranks, int num_tiles, int elements_per_tile) {
    try {
        auto* instance = new batch_invariant::PipelinedAllReduce(num_ranks, num_tiles, elements_per_tile);
        return static_cast<batch_invariant_allreduce_t>(instance);
    } catch (const std::exception& e) {
        return nullptr;
    }
}

void destroy_allreduce(batch_invariant_allreduce_t handle) {
    if (handle) {
        auto* instance = static_cast<batch_invariant::PipelinedAllReduce*>(handle);
        delete instance;
    }
}

void set_input(batch_invariant_allreduce_t handle, int rank, const float* data, size_t size) {
    if (handle && data) {
        auto* instance = static_cast<batch_invariant::PipelinedAllReduce*>(handle);
        instance->set_input(rank, data, size);
    }
}

void get_output(batch_invariant_allreduce_t handle, int rank, float* data, size_t size) {
    if (handle && data) {
        auto* instance = static_cast<batch_invariant::PipelinedAllReduce*>(handle);
        instance->get_output(rank, data, size);
    }
}

void run_allreduce(batch_invariant_allreduce_t handle) {
    if (handle) {
        auto* instance = static_cast<batch_invariant::PipelinedAllReduce*>(handle);
        instance->run();
    }
}

bool check_p2p_access(batch_invariant_allreduce_t handle) {
    if (handle) {
        auto* instance = static_cast<batch_invariant::PipelinedAllReduce*>(handle);
        return instance->check_p2p_access();
    }
    return false;
}

} // extern "C"
