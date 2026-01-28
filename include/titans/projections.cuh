#pragma once

#include "../common/cuda_utils.cuh"
#include "../common/tensor.cuh"

namespace titans {

/**
 * Key-Value Projections
 * 
 * Projects input tokens to keys and values for the memory module.
 * 
 * key = x @ W_K
 * value = x @ W_V
 */
class Projections {
public:
    /**
     * Create projections.
     * 
     * @param input_dim   Input dimension
     * @param key_dim     Key dimension (default: same as input)
     * @param value_dim   Value dimension (default: same as input)
     */
    Projections(int input_dim, int key_dim = -1, int value_dim = -1);
    
    ~Projections();
    
    /**
     * Forward pass: project input to keys and values.
     * 
     * @param input  Input tensor [batch, input_dim]
     * @param keys   Output keys [batch, key_dim]
     * @param values Output values [batch, value_dim]
     */
    void forward(const TensorF& input, TensorF& keys, TensorF& values);
    
    // Accessors
    int input_dim() const { return input_dim_; }
    int key_dim() const { return key_dim_; }
    int value_dim() const { return value_dim_; }

private:
    int input_dim_;
    int key_dim_;
    int value_dim_;
    
    TensorF W_K_;  // [input_dim, key_dim]
    TensorF W_V_;  // [input_dim, value_dim]
    
    cublasHandle_t cublas_handle_;
};

} // namespace titans
