/**
 * Simple Memory Example
 * 
 * Demonstrates basic usage of the Titans neural memory module.
 */

#include <titans/memory.cuh>
#include <titans/config.cuh>
#include <common/cuda_utils.cuh>
#include <common/tensor.cuh>

#include <iostream>
#include <vector>
#include <random>

using namespace titans;

int main() {
    std::cout << "=== Titans Neural Memory Demo ===" << std::endl;
    
    // Print GPU info
    print_device_info();
    
    // Configuration
    const int dim = 64;
    const int depth = 2;
    const float hidden_mult = 4.0f;
    const int num_steps = 100;
    
    // Create memory module
    std::cout << "\nCreating memory module..." << std::endl;
    NeuralMemory memory(dim, depth, hidden_mult);
    std::cout << "  Dimension: " << memory.dim() << std::endl;
    std::cout << "  Depth: " << memory.depth() << std::endl;
    std::cout << "  Hidden dim: " << memory.hidden_dim() << std::endl;
    std::cout << "  Parameters: " << memory.num_parameters() << std::endl;
    
    // Update config
    UpdateConfig config{
        .lr = 0.01f,
        .momentum = 0.9f,
        .forgetting = 0.01f
    };
    
    std::cout << "\nUpdate config:" << std::endl;
    std::cout << "  Learning rate: " << config.lr << std::endl;
    std::cout << "  Momentum: " << config.momentum << std::endl;
    std::cout << "  Forgetting: " << config.forgetting << std::endl;
    
    // Create random key-value pairs
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    std::vector<float> host_key(dim);
    std::vector<float> host_value(dim);
    
    for (int i = 0; i < dim; i++) {
        host_key[i] = dist(gen);
        host_value[i] = dist(gen);
    }
    
    // Create tensors
    TensorF key(dim);
    TensorF value(dim);
    TensorF output(dim);
    
    key.from_host(host_key);
    value.from_host(host_value);
    
    // Initial loss
    float initial_loss = memory.compute_loss(key, value);
    std::cout << "\nInitial loss: " << initial_loss << std::endl;
    
    // Training loop (test-time learning!)
    std::cout << "\nTraining for " << num_steps << " steps..." << std::endl;
    
    CudaTimer timer;
    timer.start();
    
    for (int step = 0; step < num_steps; step++) {
        memory.forward_and_update(key, value, output, config);
        
        if ((step + 1) % 20 == 0) {
            float loss = memory.compute_loss(key, value);
            std::cout << "  Step " << step + 1 << ": loss = " << loss << std::endl;
        }
    }
    
    timer.stop();
    float elapsed = timer.elapsed_ms();
    
    // Final loss
    float final_loss = memory.compute_loss(key, value);
    std::cout << "\nFinal loss: " << final_loss << std::endl;
    std::cout << "Loss reduction: " << (1.0f - final_loss / initial_loss) * 100.0f << "%" << std::endl;
    
    // Performance
    std::cout << "\nPerformance:" << std::endl;
    std::cout << "  Total time: " << elapsed << " ms" << std::endl;
    std::cout << "  Time per step: " << elapsed / num_steps << " ms" << std::endl;
    std::cout << "  Steps per second: " << num_steps / (elapsed / 1000.0f) << std::endl;
    
    // Reset and verify
    std::cout << "\nResetting memory..." << std::endl;
    memory.reset();
    float reset_loss = memory.compute_loss(key, value);
    std::cout << "Loss after reset: " << reset_loss << std::endl;
    
    std::cout << "\n=== Done ===" << std::endl;
    
    return 0;
}
