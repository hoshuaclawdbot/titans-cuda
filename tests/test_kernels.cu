/**
 * Kernel Tests
 * 
 * Tests for individual CUDA kernels.
 */

#include <titans/kernels.cuh>
#include <common/cuda_utils.cuh>
#include <common/tensor.cuh>

#include <iostream>
#include <cmath>
#include <vector>

using namespace titans;

bool approx_equal(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

// ============================================================================
// Test SiLU
// ============================================================================

bool test_silu() {
    std::cout << "Testing SiLU..." << std::endl;
    
    const int n = 1024;
    std::vector<float> host_input(n);
    std::vector<float> host_output(n);
    std::vector<float> expected(n);
    
    // Generate test data
    for (int i = 0; i < n; i++) {
        host_input[i] = (float)(i - n/2) / (n/4);  // Range [-2, 2]
        float x = host_input[i];
        expected[i] = x / (1.0f + expf(-x));  // SiLU = x * sigmoid(x)
    }
    
    // GPU computation
    TensorF input(n);
    TensorF output(n);
    
    input.from_host(host_input);
    kernels::launch_silu_forward(input.data(), output.data(), n);
    output.to_host(host_output.data(), n);
    
    // Verify
    int errors = 0;
    for (int i = 0; i < n; i++) {
        if (!approx_equal(host_output[i], expected[i], 1e-4f)) {
            if (errors < 5) {
                std::cout << "  Error at " << i << ": got " << host_output[i] 
                          << ", expected " << expected[i] << std::endl;
            }
            errors++;
        }
    }
    
    if (errors == 0) {
        std::cout << "  PASSED" << std::endl;
        return true;
    } else {
        std::cout << "  FAILED (" << errors << " errors)" << std::endl;
        return false;
    }
}

// ============================================================================
// Test MSE Loss
// ============================================================================

bool test_mse_loss() {
    std::cout << "Testing MSE loss..." << std::endl;
    
    const int n = 1000;
    std::vector<float> pred(n);
    std::vector<float> target(n);
    
    // Generate test data
    float expected_loss = 0.0f;
    for (int i = 0; i < n; i++) {
        pred[i] = (float)i / n;
        target[i] = (float)(i + 1) / n;
        float diff = pred[i] - target[i];
        expected_loss += diff * diff;
    }
    expected_loss /= n;
    
    // GPU computation
    TensorF d_pred(n);
    TensorF d_target(n);
    TensorF d_loss(1);
    
    d_pred.from_host(pred);
    d_target.from_host(target);
    
    kernels::launch_mse_loss(d_pred.data(), d_target.data(), d_loss.data(), n);
    
    float gpu_loss;
    d_loss.to_host(&gpu_loss, 1);
    
    // Verify
    if (approx_equal(gpu_loss, expected_loss, 1e-4f)) {
        std::cout << "  PASSED (loss = " << gpu_loss << ")" << std::endl;
        return true;
    } else {
        std::cout << "  FAILED: got " << gpu_loss << ", expected " << expected_loss << std::endl;
        return false;
    }
}

// ============================================================================
// Test Memory Update Kernel
// ============================================================================

bool test_memory_update() {
    std::cout << "Testing memory update..." << std::endl;
    
    const int n = 1024;
    const float lr = 0.1f;
    const float momentum = 0.9f;
    const float forgetting = 0.01f;
    
    // Initial values
    std::vector<float> weight(n, 1.0f);
    std::vector<float> surprise(n, 0.0f);
    std::vector<float> grad(n, 0.1f);
    
    // Expected after update
    std::vector<float> expected_surprise(n);
    std::vector<float> expected_weight(n);
    
    for (int i = 0; i < n; i++) {
        expected_surprise[i] = momentum * surprise[i] - lr * grad[i];
        expected_weight[i] = (1.0f - forgetting) * weight[i] + expected_surprise[i];
    }
    
    // GPU computation
    TensorF d_weight(n);
    TensorF d_surprise(n);
    TensorF d_grad(n);
    
    d_weight.from_host(weight);
    d_surprise.from_host(surprise);
    d_grad.from_host(grad);
    
    kernels::launch_memory_update(
        d_weight.data(), d_surprise.data(), d_grad.data(),
        lr, momentum, forgetting, n
    );
    
    std::vector<float> result_weight = d_weight.to_host();
    std::vector<float> result_surprise = d_surprise.to_host();
    
    // Verify
    int errors = 0;
    for (int i = 0; i < n; i++) {
        if (!approx_equal(result_weight[i], expected_weight[i], 1e-5f)) {
            if (errors < 5) {
                std::cout << "  Weight error at " << i << ": got " << result_weight[i]
                          << ", expected " << expected_weight[i] << std::endl;
            }
            errors++;
        }
        if (!approx_equal(result_surprise[i], expected_surprise[i], 1e-5f)) {
            if (errors < 5) {
                std::cout << "  Surprise error at " << i << ": got " << result_surprise[i]
                          << ", expected " << expected_surprise[i] << std::endl;
            }
            errors++;
        }
    }
    
    if (errors == 0) {
        std::cout << "  PASSED" << std::endl;
        return true;
    } else {
        std::cout << "  FAILED (" << errors << " errors)" << std::endl;
        return false;
    }
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::cout << "=== Titans Kernel Tests ===" << std::endl;
    print_device_info();
    std::cout << std::endl;
    
    int passed = 0;
    int total = 0;
    
    total++; if (test_silu()) passed++;
    total++; if (test_mse_loss()) passed++;
    total++; if (test_memory_update()) passed++;
    
    std::cout << "\n=== Results: " << passed << "/" << total << " passed ===" << std::endl;
    
    return (passed == total) ? 0 : 1;
}
