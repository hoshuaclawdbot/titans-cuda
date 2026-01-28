#pragma once

#include "cuda_utils.cuh"
#include <vector>
#include <cassert>

namespace titans {

/**
 * Simple tensor wrapper for GPU memory.
 * Not a full tensor library - just enough for Titans.
 */
template<typename T>
class Tensor {
public:
    Tensor() : data_(nullptr), size_(0), owns_memory_(false) {}
    
    // Allocate tensor with shape
    explicit Tensor(size_t size) : size_(size), owns_memory_(true) {
        data_ = cuda_malloc<T>(size);
        cuda_memset(data_, 0, size);
    }
    
    // 2D tensor
    Tensor(size_t rows, size_t cols) : Tensor(rows * cols) {
        rows_ = rows;
        cols_ = cols;
    }
    
    // Wrap existing pointer (no ownership)
    Tensor(T* data, size_t size) : data_(data), size_(size), owns_memory_(false) {}
    
    ~Tensor() {
        if (owns_memory_ && data_) {
            cuda_free(data_);
        }
    }
    
    // Move semantics
    Tensor(Tensor&& other) noexcept 
        : data_(other.data_), size_(other.size_), 
          rows_(other.rows_), cols_(other.cols_),
          owns_memory_(other.owns_memory_) {
        other.data_ = nullptr;
        other.owns_memory_ = false;
    }
    
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            if (owns_memory_ && data_) cuda_free(data_);
            data_ = other.data_;
            size_ = other.size_;
            rows_ = other.rows_;
            cols_ = other.cols_;
            owns_memory_ = other.owns_memory_;
            other.data_ = nullptr;
            other.owns_memory_ = false;
        }
        return *this;
    }
    
    // No copy (use clone() explicitly)
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    
    // Clone tensor
    Tensor clone() const {
        Tensor t(size_);
        t.rows_ = rows_;
        t.cols_ = cols_;
        cuda_copy_d2d(t.data_, data_, size_);
        return t;
    }
    
    // Accessors
    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }
    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }
    size_t numel() const { return size_; }
    
    // Copy from host
    void from_host(const T* host_data, size_t count) {
        assert(count <= size_);
        cuda_copy_h2d(data_, host_data, count);
    }
    
    void from_host(const std::vector<T>& vec) {
        from_host(vec.data(), vec.size());
    }
    
    // Copy to host
    void to_host(T* host_data, size_t count) const {
        assert(count <= size_);
        cuda_copy_d2h(host_data, data_, count);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    std::vector<T> to_host() const {
        std::vector<T> vec(size_);
        to_host(vec.data(), size_);
        return vec;
    }
    
    // Fill with value
    void fill(T value);  // Implemented in .cu file
    
    // Zero out
    void zero() {
        cuda_memset(data_, 0, size_);
    }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
    size_t rows_ = 0;
    size_t cols_ = 0;
    bool owns_memory_ = false;
};

// Convenience aliases
using TensorF = Tensor<float>;
using TensorH = Tensor<half>;

} // namespace titans
