#include "../include/titans/memory.cuh"
#include "../include/titans/kernels.cuh"
#include <random>
#include <cmath>

namespace titans {

NeuralMemory::NeuralMemory(int dim, int depth, float hidden_mult)
    : dim_(dim), depth_(depth), hidden_dim_(static_cast<int>(dim * hidden_mult)) {
    
    CUBLAS_CHECK(cublasCreate(&cublas_handle_));
    allocate_parameters();
    initialize_weights();
}

NeuralMemory::NeuralMemory(const MemoryConfig& config)
    : NeuralMemory(config.dim, config.depth, config.hidden_mult) {}

NeuralMemory::~NeuralMemory() {
    if (cublas_handle_) {
        cublasDestroy(cublas_handle_);
    }
}

NeuralMemory::NeuralMemory(NeuralMemory&& other) noexcept
    : dim_(other.dim_), depth_(other.depth_), hidden_dim_(other.hidden_dim_),
      num_params_(other.num_params_),
      weights_(std::move(other.weights_)),
      biases_(std::move(other.biases_)),
      initial_weights_(std::move(other.initial_weights_)),
      initial_biases_(std::move(other.initial_biases_)),
      surprise_w_(std::move(other.surprise_w_)),
      surprise_b_(std::move(other.surprise_b_)),
      grad_w_(std::move(other.grad_w_)),
      grad_b_(std::move(other.grad_b_)),
      activations_(std::move(other.activations_)),
      cublas_handle_(other.cublas_handle_) {
    other.cublas_handle_ = nullptr;
}

NeuralMemory& NeuralMemory::operator=(NeuralMemory&& other) noexcept {
    if (this != &other) {
        if (cublas_handle_) cublasDestroy(cublas_handle_);
        
        dim_ = other.dim_;
        depth_ = other.depth_;
        hidden_dim_ = other.hidden_dim_;
        num_params_ = other.num_params_;
        weights_ = std::move(other.weights_);
        biases_ = std::move(other.biases_);
        initial_weights_ = std::move(other.initial_weights_);
        initial_biases_ = std::move(other.initial_biases_);
        surprise_w_ = std::move(other.surprise_w_);
        surprise_b_ = std::move(other.surprise_b_);
        grad_w_ = std::move(other.grad_w_);
        grad_b_ = std::move(other.grad_b_);
        activations_ = std::move(other.activations_);
        cublas_handle_ = other.cublas_handle_;
        other.cublas_handle_ = nullptr;
    }
    return *this;
}

void NeuralMemory::allocate_parameters() {
    num_params_ = 0;
    
    for (int i = 0; i < depth_; i++) {
        int in_dim = (i == 0) ? dim_ : hidden_dim_;
        int out_dim = (i == depth_ - 1) ? dim_ : hidden_dim_;
        
        // Weight matrix [in_dim, out_dim]
        weights_.emplace_back(in_dim * out_dim);
        biases_.emplace_back(out_dim);
        
        // Surprise buffers (same size as weights/biases)
        surprise_w_.emplace_back(in_dim * out_dim);
        surprise_b_.emplace_back(out_dim);
        
        // Gradient buffers
        grad_w_.emplace_back(in_dim * out_dim);
        grad_b_.emplace_back(out_dim);
        
        num_params_ += in_dim * out_dim + out_dim;
    }
    
    // Initial weights for reset
    for (int i = 0; i < depth_; i++) {
        initial_weights_.push_back(weights_[i].clone());
        initial_biases_.push_back(biases_[i].clone());
    }
}

void NeuralMemory::initialize_weights() {
    // Xavier/Glorot initialization
    std::random_device rd;
    std::mt19937 gen(rd());
    
    for (int i = 0; i < depth_; i++) {
        int in_dim = (i == 0) ? dim_ : hidden_dim_;
        int out_dim = (i == depth_ - 1) ? dim_ : hidden_dim_;
        
        float std_dev = std::sqrt(2.0f / (in_dim + out_dim));
        std::normal_distribution<float> dist(0.0f, std_dev);
        
        // Initialize weights on host then copy
        std::vector<float> host_weights(in_dim * out_dim);
        for (auto& w : host_weights) {
            w = dist(gen);
        }
        weights_[i].from_host(host_weights);
        
        // Zero biases
        biases_[i].zero();
        
        // Zero surprise buffers
        surprise_w_[i].zero();
        surprise_b_[i].zero();
    }
    
    // Save initial state
    for (int i = 0; i < depth_; i++) {
        initial_weights_[i] = weights_[i].clone();
        initial_biases_[i] = biases_[i].clone();
    }
}

void NeuralMemory::forward(const TensorF& keys, TensorF& output) {
    // Simple MLP forward pass using cuBLAS
    // For now, batch size = 1 (can extend later)
    
    const float* input = keys.data();
    float alpha = 1.0f, beta = 0.0f;
    
    // Allocate intermediate activations if needed
    if (activations_.empty()) {
        for (int i = 0; i < depth_; i++) {
            int out_dim = (i == depth_ - 1) ? dim_ : hidden_dim_;
            activations_.emplace_back(out_dim);
        }
    }
    
    for (int i = 0; i < depth_; i++) {
        int in_dim = (i == 0) ? dim_ : hidden_dim_;
        int out_dim = (i == depth_ - 1) ? dim_ : hidden_dim_;
        
        const float* layer_input = (i == 0) ? input : activations_[i-1].data();
        float* layer_output = (i == depth_ - 1) ? output.data() : activations_[i].data();
        
        // Linear: output = input @ weight + bias
        // Using cuBLAS: C = alpha * A * B + beta * C
        // Note: cuBLAS is column-major, so we compute B^T @ A^T = (A @ B)^T
        
        CUBLAS_CHECK(cublasSgemv(
            cublas_handle_,
            CUBLAS_OP_T,           // Transpose weight matrix
            in_dim, out_dim,       // Matrix dimensions
            &alpha,
            weights_[i].data(), in_dim,  // Weight matrix
            layer_input, 1,              // Input vector
            &beta,
            layer_output, 1              // Output vector
        ));
        
        // Add bias
        CUBLAS_CHECK(cublasSaxpy(
            cublas_handle_,
            out_dim,
            &alpha,
            biases_[i].data(), 1,
            layer_output, 1
        ));
        
        // Apply SiLU activation (except last layer)
        if (i < depth_ - 1) {
            kernels::launch_silu_forward(layer_output, layer_output, out_dim);
        }
    }
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

float NeuralMemory::compute_loss(const TensorF& keys, const TensorF& values) {
    // Forward pass
    TensorF pred(dim_);
    forward(keys, pred);
    
    // Compute MSE loss
    TensorF loss_tensor(1);
    kernels::launch_mse_loss(pred.data(), values.data(), loss_tensor.data(), dim_);
    
    // Copy loss to host
    float loss;
    loss_tensor.to_host(&loss, 1);
    return loss;
}

void NeuralMemory::update(const TensorF& keys, const TensorF& values, 
                          const UpdateConfig& config) {
    // This is a simplified version - full implementation would need
    // proper backprop through the MLP
    
    // For now, compute gradients numerically or use a simplified approach
    // TODO: Implement full backpropagation
    
    // Placeholder: Update each weight tensor using the update kernel
    for (int i = 0; i < depth_; i++) {
        // In a full implementation, grad_w_[i] would be computed via backprop
        // For now, we'll just demonstrate the update mechanism
        
        kernels::launch_memory_update(
            weights_[i].data(),
            surprise_w_[i].data(),
            grad_w_[i].data(),  // Would need actual gradients
            config.lr,
            config.momentum,
            config.forgetting,
            weights_[i].size()
        );
        
        kernels::launch_memory_update(
            biases_[i].data(),
            surprise_b_[i].data(),
            grad_b_[i].data(),
            config.lr,
            config.momentum,
            config.forgetting,
            biases_[i].size()
        );
    }
    
    CUDA_CHECK(cudaDeviceSynchronize());
}

void NeuralMemory::forward_and_update(const TensorF& keys, const TensorF& values,
                                       TensorF& output, const UpdateConfig& config) {
    forward(keys, output);
    update(keys, values, config);
}

void NeuralMemory::reset() {
    for (int i = 0; i < depth_; i++) {
        // Restore initial weights
        cuda_copy_d2d(weights_[i].data(), initial_weights_[i].data(), 
                      weights_[i].size());
        cuda_copy_d2d(biases_[i].data(), initial_biases_[i].data(),
                      biases_[i].size());
        
        // Zero surprise buffers
        surprise_w_[i].zero();
        surprise_b_[i].zero();
    }
}

void NeuralMemory::reset_surprise() {
    for (int i = 0; i < depth_; i++) {
        surprise_w_[i].zero();
        surprise_b_[i].zero();
    }
}

} // namespace titans
