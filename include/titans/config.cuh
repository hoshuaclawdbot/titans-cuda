#pragma once

namespace titans {

/**
 * Configuration for memory updates.
 */
struct UpdateConfig {
    float lr = 0.01f;           // θ: Learning rate for gradient
    float momentum = 0.9f;       // η: Momentum coefficient
    float forgetting = 0.01f;    // α: Weight decay / forgetting rate
};

/**
 * Configuration for neural memory module.
 */
struct MemoryConfig {
    int dim = 256;              // Input/output dimension
    int depth = 2;              // Number of MLP layers
    float hidden_mult = 4.0f;   // Hidden dimension multiplier
    bool use_bias = true;       // Use bias in linear layers
};

/**
 * Titans variant type.
 */
enum class TitansVariant {
    MAC,  // Memory as Context - concatenate memory output with input
    MAG,  // Memory as Gate - gate between memory and attention
    MAL   // Memory as Layer - memory before attention (sequential)
};

} // namespace titans
