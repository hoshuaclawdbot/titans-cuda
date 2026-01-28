#pragma once

#include "../common/cuda_utils.cuh"
#include "../common/tensor.cuh"
#include "config.cuh"
#include <vector>

namespace titans {

/**
 * Neural Memory Module
 * 
 * An MLP that is updated at test time via gradient descent.
 * This is the core component of the Titans architecture.
 * 
 * Architecture:
 *   Input (dim) -> Linear -> SiLU -> Linear -> ... -> Output (dim)
 * 
 * The memory learns key-value associations:
 *   Loss = ||M(key) - value||²
 * 
 * Update rule:
 *   S_t = η * S_{t-1} - θ * ∇ℓ(M; x_t)    # Surprise
 *   M_t = (1 - α) * M_{t-1} + S_t          # Memory update
 */
class NeuralMemory {
public:
    /**
     * Create a neural memory module.
     * 
     * @param dim       Input/output dimension
     * @param depth     Number of linear layers (default: 2)
     * @param hidden_mult  Hidden dimension multiplier (default: 4.0)
     */
    NeuralMemory(int dim, int depth = 2, float hidden_mult = 4.0f);
    
    NeuralMemory(const MemoryConfig& config);
    
    ~NeuralMemory();
    
    // No copy
    NeuralMemory(const NeuralMemory&) = delete;
    NeuralMemory& operator=(const NeuralMemory&) = delete;
    
    // Move OK
    NeuralMemory(NeuralMemory&&) noexcept;
    NeuralMemory& operator=(NeuralMemory&&) noexcept;
    
    /**
     * Forward pass: query memory with keys.
     * 
     * @param keys   Input tensor [batch, dim]
     * @param output Output tensor [batch, dim] (pre-allocated)
     */
    void forward(const TensorF& keys, TensorF& output);
    
    /**
     * Compute associative memory loss: ||M(key) - value||²
     * 
     * @param keys   Key tensor [batch, dim]
     * @param values Value tensor [batch, dim]
     * @return       Scalar loss value
     */
    float compute_loss(const TensorF& keys, const TensorF& values);
    
    /**
     * Update memory weights with gradient descent.
     * Implements the Titans update rule with momentum and forgetting.
     * 
     * @param keys   Key tensor [batch, dim]
     * @param values Value tensor [batch, dim]
     * @param config Update configuration (lr, momentum, forgetting)
     */
    void update(const TensorF& keys, const TensorF& values, const UpdateConfig& config);
    
    /**
     * Fused forward + update (more efficient).
     * Returns memory output while simultaneously updating weights.
     */
    void forward_and_update(const TensorF& keys, const TensorF& values,
                            TensorF& output, const UpdateConfig& config);
    
    /**
     * Reset memory to initial state.
     */
    void reset();
    
    /**
     * Reset surprise (momentum) buffers only.
     */
    void reset_surprise();
    
    // Accessors
    int dim() const { return dim_; }
    int depth() const { return depth_; }
    int hidden_dim() const { return hidden_dim_; }
    size_t num_parameters() const { return num_params_; }
    
    // Get weight/surprise tensors (for debugging/analysis)
    const std::vector<TensorF>& weights() const { return weights_; }
    const std::vector<TensorF>& biases() const { return biases_; }
    const std::vector<TensorF>& surprise_w() const { return surprise_w_; }
    const std::vector<TensorF>& surprise_b() const { return surprise_b_; }

private:
    void allocate_parameters();
    void initialize_weights();
    void compute_gradients(const TensorF& keys, const TensorF& values);
    
    int dim_;
    int depth_;
    int hidden_dim_;
    size_t num_params_;
    
    // Weights and biases for each layer
    std::vector<TensorF> weights_;      // [depth] tensors
    std::vector<TensorF> biases_;       // [depth] tensors
    
    // Initial weights (for reset)
    std::vector<TensorF> initial_weights_;
    std::vector<TensorF> initial_biases_;
    
    // Surprise buffers (momentum)
    std::vector<TensorF> surprise_w_;   // Momentum for weights
    std::vector<TensorF> surprise_b_;   // Momentum for biases
    
    // Gradient buffers
    std::vector<TensorF> grad_w_;
    std::vector<TensorF> grad_b_;
    
    // Activation cache (for backward pass)
    std::vector<TensorF> activations_;
    
    // cuBLAS handle
    cublasHandle_t cublas_handle_;
};

} // namespace titans
