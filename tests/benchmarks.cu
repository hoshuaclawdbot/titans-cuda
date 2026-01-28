/**
 * Performance Benchmarks
 * 
 * Benchmarks for Titans CUDA operations.
 */

#include <titans/memory.cuh>
#include <titans/kernels.cuh>
#include <common/cuda_utils.cuh>
#include <common/tensor.cuh>

#include <iostream>
#include <vector>
#include <random>

using namespace titans;

// ============================================================================
// Benchmark Helpers
// ============================================================================

struct BenchmarkResult {
    float mean_ms;
    float std_ms;
    float throughput;  // Elements/second or ops/second
};

template<typename Func>
BenchmarkResult run_benchmark(const std::string& name, Func fn, 
                              int warmup = 10, int iterations = 100) {
    // Warmup
    for (int i = 0; i < warmup; i++) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    std::vector<float> times(iterations);
    CudaTimer timer;
    
    for (int i = 0; i < iterations; i++) {
        timer.start();
        fn();
        timer.stop();
        times[i] = timer.elapsed_ms();
    }
    
    // Compute statistics
    float sum = 0.0f;
    for (float t : times) sum += t;
    float mean = sum / iterations;
    
    float var_sum = 0.0f;
    for (float t : times) var_sum += (t - mean) * (t - mean);
    float std = std::sqrt(var_sum / iterations);
    
    std::cout << name << ": " << mean << " ± " << std << " ms" << std::endl;
    
    return {mean, std, 0.0f};
}

// ============================================================================
// Kernel Benchmarks
// ============================================================================

void benchmark_silu(int n) {
    std::cout << "\n=== SiLU (n=" << n << ") ===" << std::endl;
    
    TensorF input(n);
    TensorF output(n);
    
    run_benchmark("SiLU forward", [&]() {
        kernels::launch_silu_forward(input.data(), output.data(), n);
    });
    
    TensorF grad_out(n);
    TensorF grad_in(n);
    
    run_benchmark("SiLU backward", [&]() {
        kernels::launch_silu_backward(input.data(), grad_out.data(), 
                                       grad_in.data(), n);
    });
}

void benchmark_memory_update(int n) {
    std::cout << "\n=== Memory Update (n=" << n << ") ===" << std::endl;
    
    TensorF weight(n);
    TensorF surprise(n);
    TensorF grad(n);
    
    run_benchmark("Memory update (scalar)", [&]() {
        kernels::launch_memory_update(weight.data(), surprise.data(), grad.data(),
                                       0.01f, 0.9f, 0.01f, n);
    });
}

void benchmark_mse(int n) {
    std::cout << "\n=== MSE Loss (n=" << n << ") ===" << std::endl;
    
    TensorF pred(n);
    TensorF target(n);
    TensorF loss(1);
    TensorF grad(n);
    
    run_benchmark("MSE loss", [&]() {
        kernels::launch_mse_loss(pred.data(), target.data(), loss.data(), n);
    });
    
    run_benchmark("MSE grad", [&]() {
        kernels::launch_mse_grad(pred.data(), target.data(), grad.data(), n);
    });
}

// ============================================================================
// Memory Module Benchmarks
// ============================================================================

void benchmark_memory_module(int dim, int depth) {
    std::cout << "\n=== Neural Memory (dim=" << dim << ", depth=" << depth << ") ===" << std::endl;
    
    NeuralMemory memory(dim, depth, 4.0f);
    std::cout << "Parameters: " << memory.num_parameters() << std::endl;
    
    TensorF key(dim);
    TensorF value(dim);
    TensorF output(dim);
    
    // Random init
    std::vector<float> h_key(dim), h_value(dim);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < dim; i++) {
        h_key[i] = dist(gen);
        h_value[i] = dist(gen);
    }
    key.from_host(h_key);
    value.from_host(h_value);
    
    UpdateConfig config{0.01f, 0.9f, 0.01f};
    
    run_benchmark("Forward", [&]() {
        memory.forward(key, output);
    });
    
    run_benchmark("Compute loss", [&]() {
        memory.compute_loss(key, value);
    });
    
    run_benchmark("Forward + Update", [&]() {
        memory.forward_and_update(key, value, output, config);
    });
}

void benchmark_sequence(int dim, int depth, int seq_len) {
    std::cout << "\n=== Sequence Processing (dim=" << dim << ", depth=" << depth 
              << ", seq_len=" << seq_len << ") ===" << std::endl;
    
    NeuralMemory memory(dim, depth, 4.0f);
    
    // Generate sequence
    std::vector<TensorF> keys, values;
    std::vector<float> h_data(dim);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (int t = 0; t < seq_len; t++) {
        keys.emplace_back(dim);
        values.emplace_back(dim);
        for (int i = 0; i < dim; i++) h_data[i] = dist(gen);
        keys.back().from_host(h_data);
        for (int i = 0; i < dim; i++) h_data[i] = dist(gen);
        values.back().from_host(h_data);
    }
    
    TensorF output(dim);
    UpdateConfig config{0.01f, 0.9f, 0.01f};
    
    auto result = run_benchmark("Full sequence", [&]() {
        memory.reset();
        for (int t = 0; t < seq_len; t++) {
            memory.forward_and_update(keys[t], values[t], output, config);
        }
    }, 5, 20);
    
    float tokens_per_sec = seq_len / (result.mean_ms / 1000.0f);
    std::cout << "Throughput: " << tokens_per_sec << " tokens/sec" << std::endl;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::cout << "=== Titans CUDA Benchmarks ===" << std::endl;
    print_device_info();
    
    // Kernel benchmarks
    for (int n : {1024, 65536, 1048576}) {
        benchmark_silu(n);
        benchmark_memory_update(n);
        benchmark_mse(n);
    }
    
    // Memory module benchmarks
    for (int dim : {64, 128, 256, 512}) {
        benchmark_memory_module(dim, 2);
    }
    
    // Sequence benchmarks
    benchmark_sequence(256, 2, 100);
    benchmark_sequence(256, 2, 1000);
    benchmark_sequence(256, 2, 10000);
    
    std::cout << "\n=== Benchmarks Complete ===" << std::endl;
    
    return 0;
}
