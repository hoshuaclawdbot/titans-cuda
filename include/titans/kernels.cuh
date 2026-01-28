#pragma once

#include <cuda_runtime.h>

namespace titans {
namespace kernels {

// ============================================================================
// Activation Functions
// ============================================================================

/**
 * SiLU (Swish) activation: x * sigmoid(x)
 */
__global__ void silu_forward(const float* input, float* output, int n);

/**
 * SiLU backward: computes gradient w.r.t input
 * d_input = d_output * (sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x)))
 */
__global__ void silu_backward(const float* input, const float* grad_output,
                              float* grad_input, int n);

// ============================================================================
// Loss Computation
// ============================================================================

/**
 * Compute MSE loss: mean((pred - target)^2)
 * Uses block reduction for efficiency.
 */
__global__ void mse_loss_kernel(const float* pred, const float* target,
                                float* loss, int n);

/**
 * Compute MSE gradient: 2 * (pred - target) / n
 */
__global__ void mse_grad_kernel(const float* pred, const float* target,
                                float* grad, int n);

// ============================================================================
// Memory Update Kernels
// ============================================================================

/**
 * Update memory weights with momentum and forgetting.
 * 
 * surprise = momentum * surprise - lr * grad
 * weight = (1 - forgetting) * weight + surprise
 * 
 * Fused into single kernel to minimize memory traffic.
 */
__global__ void memory_update_kernel(
    float* weight,           // Weight tensor (updated in-place)
    float* surprise,         // Surprise/momentum buffer (updated in-place)
    const float* grad,       // Gradient tensor
    float lr,                // Learning rate (θ)
    float momentum,          // Momentum coefficient (η)
    float forgetting,        // Forgetting rate (α)
    int n                    // Number of elements
);

/**
 * Vectorized version using float4 for better memory bandwidth.
 */
__global__ void memory_update_kernel_vec4(
    float4* weight,
    float4* surprise,
    const float4* grad,
    float lr,
    float momentum,
    float forgetting,
    int n  // n is number of float4 elements
);

// ============================================================================
// Utility Kernels
// ============================================================================

/**
 * Fill tensor with constant value.
 */
__global__ void fill_kernel(float* data, float value, int n);

/**
 * Scale tensor: x = x * scale
 */
__global__ void scale_kernel(float* data, float scale, int n);

/**
 * Add tensors: out = a + b
 */
__global__ void add_kernel(const float* a, const float* b, float* out, int n);

/**
 * Fused add + scale: out = a + scale * b
 */
__global__ void add_scaled_kernel(const float* a, const float* b, float scale,
                                  float* out, int n);

// ============================================================================
// Launch Helpers
// ============================================================================

void launch_silu_forward(const float* input, float* output, int n,
                         cudaStream_t stream = 0);

void launch_silu_backward(const float* input, const float* grad_output,
                          float* grad_input, int n, cudaStream_t stream = 0);

void launch_mse_loss(const float* pred, const float* target, float* loss,
                     int n, cudaStream_t stream = 0);

void launch_mse_grad(const float* pred, const float* target, float* grad,
                     int n, cudaStream_t stream = 0);

void launch_memory_update(float* weight, float* surprise, const float* grad,
                          float lr, float momentum, float forgetting, int n,
                          cudaStream_t stream = 0);

} // namespace kernels
} // namespace titans
