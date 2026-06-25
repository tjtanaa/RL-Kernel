cmake_minimum_required(VERSION 3.21)
project(BatchInvariantAllReduce LANGUAGES CXX HIP)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find HIP
find_package(HIP REQUIRED)

# Set HIP architecture
set(CMAKE_HIP_ARCHITECTURES gfx950)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/csrc/rocm/gfx950)

# HIP source files
set(HIP_SOURCES
    csrc/rocm/gfx950/batch_invariant_allreduce.hip
    csrc/rocm/gfx950/batch_invariant_allreduce_impl.hip
    csrc/rocm/gfx950/batch_invariant_allreduce_c_api.cpp
)

# Create library
add_library(batch_invariant_allreduce SHARED ${SOURCES} ${HIP_SOURCES})

# Set HIP compilation flags
set_target_properties(batch_invariant_allreduce PROPERTIES
    HIP_ARCHITECTURES gfx950
    POSITION_INDEPENDENT_CODE ON
)

# Link libraries
target_link_libraries(batch_invariant_allreduce PUBLIC hip::host)

# Install targets
install(TARGETS batch_invariant_allreduce
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install headers
install(FILES
    csrc/rocm/gfx950/batch_invariant_allreduce.hip
    csrc/rocm/gfx950/batch_invariant_allreduce_impl.h
    DESTINATION include/batch_invariant
)

# Python bindings (optional)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)

if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    
    # Find pybind11
    find_package(pybind11 QUIET)
    if(NOT pybind11_FOUND)
        message(STATUS "pybind11 not found, Python bindings will not be built")
        set(BUILD_PYTHON_BINDINGS OFF)
    endif()
endif()

if(BUILD_PYTHON_BINDINGS)
    pybind11_add_module(batch_invariant_py
        tests/kernels/rocm/gfx950/test_batch_invariant_allreduce.cpp
    )
    
    target_link_libraries(batch_invariant_py PRIVATE batch_invariant_allreduce)
    
    install(TARGETS batch_invariant_py
        LIBRARY DESTINATION ${Python3_SITEARCH}
    )
endif()

# Tests (optional)
option(BUILD_TESTS "Build unit tests" ON)

if(BUILD_TESTS)
    enable_testing()
    
    add_executable(test_allreduce
        tests/kernels/rocm/gfx950/test_batch_invariant_allreduce.cpp
    )
    
    target_link_libraries(test_allreduce PRIVATE batch_invariant_allreduce)
    
    add_test(NAME test_allreduce COMMAND test_allreduce)
endif()

# Benchmarks (optional)
option(BUILD_BENCHMARKS "Build benchmarks" ON)

if(BUILD_BENCHMARKS)
    add_executable(benchmark_allreduce
        benchmarks/rocm/gfx950/benchmark_batch_invariant_allreduce.cpp
    )
    
    target_link_libraries(benchmark_allreduce PRIVATE batch_invariant_allreduce)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "BatchInvariantAllReduce Configuration:")
message(STATUS "  HIP Architecture: ${CMAKE_HIP_ARCHITECTURES}")
message(STATUS "  Build Python bindings: ${BUILD_PYTHON_BINDINGS}")
message(STATUS "  Build tests: ${BUILD_TESTS}")
message(STATUS "  Build benchmarks: ${BUILD_BENCHMARKS}")
message(STATUS "")
