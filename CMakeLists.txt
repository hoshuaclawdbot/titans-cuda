cmake_minimum_required(VERSION 3.20)
project(titans-cuda CUDA CXX)

# CUDA settings
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Set architecture (adjust for your GPU)
# RTX 30xx: 86, RTX 40xx: 89, A100: 80, H100: 90
set(CMAKE_CUDA_ARCHITECTURES 80 86 89)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Find CUB (comes with CUDA Toolkit 11+)
# CUB is header-only, no need to link

# ============================================================================
# Library
# ============================================================================

add_library(titans STATIC
    src/kernels.cu
    src/memory.cu
)

target_link_libraries(titans
    CUDA::cudart
    CUDA::cublas
)

target_include_directories(titans PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)

# ============================================================================
# Examples
# ============================================================================

add_executable(simple_memory examples/simple_memory.cu)
target_link_libraries(simple_memory titans CUDA::cudart CUDA::cublas)

# ============================================================================
# Tests
# ============================================================================

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels titans CUDA::cudart CUDA::cublas)

add_executable(benchmarks tests/benchmarks.cu)
target_link_libraries(benchmarks titans CUDA::cudart CUDA::cublas)

# ============================================================================
# CTest
# ============================================================================

enable_testing()
add_test(NAME kernels COMMAND test_kernels)

# ============================================================================
# Output
# ============================================================================

message(STATUS "Titans CUDA Framework configured!")
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
