#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

namespace titans {

// ============================================================================
// Error Checking
// ============================================================================

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST()                                                      \
    do {                                                                       \
        cudaError_t err = cudaGetLastError();                                  \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t status = call;                                          \
        if (status != CUBLAS_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "cuBLAS Error at %s:%d - %d\n", __FILE__,          \
                    __LINE__, status);                                         \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ============================================================================
// Timer
// ============================================================================

class CudaTimer {
public:
    CudaTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~CudaTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    void stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_));
    }

    float elapsed_ms() {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_, stop_;
};

// ============================================================================
// Grid/Block Helpers
// ============================================================================

inline dim3 calc_grid_1d(int n, int block_size) {
    return dim3((n + block_size - 1) / block_size);
}

inline dim3 calc_grid_2d(int rows, int cols, dim3 block) {
    return dim3(
        (cols + block.x - 1) / block.x,
        (rows + block.y - 1) / block.y
    );
}

// ============================================================================
// Memory Helpers
// ============================================================================

template<typename T>
T* cuda_malloc(size_t count) {
    T* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

template<typename T>
void cuda_free(T* ptr) {
    if (ptr) CUDA_CHECK(cudaFree(ptr));
}

template<typename T>
void cuda_memset(T* ptr, int value, size_t count) {
    CUDA_CHECK(cudaMemset(ptr, value, count * sizeof(T)));
}

template<typename T>
void cuda_copy_h2d(T* dst, const T* src, size_t count, cudaStream_t stream = 0) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), 
                               cudaMemcpyHostToDevice, stream));
}

template<typename T>
void cuda_copy_d2h(T* dst, const T* src, size_t count, cudaStream_t stream = 0) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), 
                               cudaMemcpyDeviceToHost, stream));
}

template<typename T>
void cuda_copy_d2d(T* dst, const T* src, size_t count, cudaStream_t stream = 0) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), 
                               cudaMemcpyDeviceToDevice, stream));
}

// ============================================================================
// Device Info
// ============================================================================

inline void print_device_info() {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    
    printf("=== GPU: %s ===\n", props.name);
    printf("Compute: %d.%d | SMs: %d | Memory: %.1f GB\n",
           props.major, props.minor, 
           props.multiProcessorCount,
           props.totalGlobalMem / 1e9);
    printf("Shared/Block: %zu KB | Max Threads/Block: %d\n",
           props.sharedMemPerBlock / 1024, props.maxThreadsPerBlock);
}

} // namespace titans
