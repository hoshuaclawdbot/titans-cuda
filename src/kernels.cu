#include "../include/titans/kernels.cuh"
#include <cub/cub.cuh>

namespace titans {
namespace kernels {

// ============================================================================
// Activation Functions
// ============================================================================

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void silu_forward(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        output[idx] = x * sigmoid(x);
    }
}

__global__ void silu_backward(const float* input, const float* grad_output,
                              float* grad_input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        float sig = sigmoid(x);
        // d/dx [x * sigmoid(x)] = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
        //                       = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
        float grad = sig * (1.0f + x * (1.0f - sig));
        grad_input[idx] = grad_output[idx] * grad;
    }
}

// ============================================================================
// Loss Computation
// ============================================================================

__global__ void mse_loss_kernel(const float* pred, const float* target,
                                float* loss, int n) {
    // Block-level reduction using CUB
    typedef cub::BlockReduce<float, 256> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread computes squared error for its element
    float thread_sum = 0.0f;
    if (idx < n) {
        float diff = pred[idx] - target[idx];
        thread_sum = diff * diff;
    }
    
    // Block-level sum
    float block_sum = BlockReduce(temp_storage).Sum(thread_sum);
    
    // First thread adds to global result
    if (threadIdx.x == 0) {
        atomicAdd(loss, block_sum / (float)n);
    }
}

__global__ void mse_grad_kernel(const float* pred, const float* target,
                                float* grad, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Gradient of MSE: 2 * (pred - target) / n
        grad[idx] = 2.0f * (pred[idx] - target[idx]) / (float)n;
    }
}

// ============================================================================
// Memory Update Kernels
// ============================================================================

__global__ void memory_update_kernel(
    float* weight,
    float* surprise,
    const float* grad,
    float lr,
    float momentum,
    float forgetting,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Load values
        float w = weight[idx];
        float s = surprise[idx];
        float g = grad[idx];
        
        // Update surprise: S_t = η * S_{t-1} - θ * grad
        s = momentum * s - lr * g;
        
        // Update weight: M_t = (1 - α) * M_{t-1} + S_t
        w = (1.0f - forgetting) * w + s;
        
        // Store
        weight[idx] = w;
        surprise[idx] = s;
    }
}

__global__ void memory_update_kernel_vec4(
    float4* weight,
    float4* surprise,
    const float4* grad,
    float lr,
    float momentum,
    float forgetting,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Load vectors
        float4 w = weight[idx];
        float4 s = surprise[idx];
        float4 g = grad[idx];
        
        // Update surprise
        s.x = momentum * s.x - lr * g.x;
        s.y = momentum * s.y - lr * g.y;
        s.z = momentum * s.z - lr * g.z;
        s.w = momentum * s.w - lr * g.w;
        
        // Update weight
        float one_minus_forget = 1.0f - forgetting;
        w.x = one_minus_forget * w.x + s.x;
        w.y = one_minus_forget * w.y + s.y;
        w.z = one_minus_forget * w.z + s.z;
        w.w = one_minus_forget * w.w + s.w;
        
        // Store
        weight[idx] = w;
        surprise[idx] = s;
    }
}

// ============================================================================
// Utility Kernels
// ============================================================================

__global__ void fill_kernel(float* data, float value, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = value;
    }
}

__global__ void scale_kernel(float* data, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] *= scale;
    }
}

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void add_scaled_kernel(const float* a, const float* b, float scale,
                                  float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + scale * b[idx];
    }
}

// ============================================================================
// Launch Helpers
// ============================================================================

constexpr int BLOCK_SIZE = 256;

void launch_silu_forward(const float* input, float* output, int n,
                         cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    silu_forward<<<blocks, BLOCK_SIZE, 0, stream>>>(input, output, n);
}

void launch_silu_backward(const float* input, const float* grad_output,
                          float* grad_input, int n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    silu_backward<<<blocks, BLOCK_SIZE, 0, stream>>>(input, grad_output, 
                                                      grad_input, n);
}

void launch_mse_loss(const float* pred, const float* target, float* loss,
                     int n, cudaStream_t stream) {
    // Zero out loss first
    cudaMemsetAsync(loss, 0, sizeof(float), stream);
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mse_loss_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(pred, target, loss, n);
}

void launch_mse_grad(const float* pred, const float* target, float* grad,
                     int n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    mse_grad_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(pred, target, grad, n);
}

void launch_memory_update(float* weight, float* surprise, const float* grad,
                          float lr, float momentum, float forgetting, int n,
                          cudaStream_t stream) {
    // Use vectorized version if aligned
    if (n % 4 == 0) {
        int n4 = n / 4;
        int blocks = (n4 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        memory_update_kernel_vec4<<<blocks, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<float4*>(weight),
            reinterpret_cast<float4*>(surprise),
            reinterpret_cast<const float4*>(grad),
            lr, momentum, forgetting, n4
        );
    } else {
        int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        memory_update_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            weight, surprise, grad, lr, momentum, forgetting, n
        );
    }
}

} // namespace kernels
} // namespace titans
