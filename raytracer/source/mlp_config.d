/**
 * Centralized MLP architecture configuration
 * CHANGE NETWORK SHAPES HERE!
 */
module mlp_config;

/**
 * Positional encoding configuration
 */
struct PosEncConfig {
    enum L = 6;                   // Frequency levels
    enum coordsCount = 3;         // X, Y, Z
    enum funcsPerCoord = 2;       // sin, cos
    enum size = coordsCount * funcsPerCoord * L;  // Total: 36
    
    static assert(size == 36, "Positional encoding size mismatch");
}

/**
 * Coarse network architecture
 * Learns smooth/low-frequency scene features from jittered positions
 */
struct CoarseConfig {
    enum inputSize = PosEncConfig.size;  // 36 (positional encoding)
    enum outputSize = 8;                 // State vector size (bottleneck between stages)
    enum hiddenSizes = [256, 256];       // Hidden layer sizes (can add/remove layers here!)
    
    static assert(hiddenSizes.length > 0, "Coarse network must have at least one hidden layer");
    static assert(hiddenSizes.length <= 5, "Too many layers may cause shader compilation issues");
}

/**
 * Fine network architecture  
 * Adds high-frequency details using exact positions + coarse state
 */
struct FineConfig {
    enum inputSize = CoarseConfig.outputSize + PosEncConfig.size;  // State (8) + pos enc (36) = 44
    enum outputSize = 3;                 // RGB color
    enum hiddenSizes = [32, 32];         // Hidden layer sizes (can add/remove layers here!)
    
    static assert(hiddenSizes.length > 0, "Fine network must have at least one hidden layer");
    static assert(hiddenSizes.length <= 5, "Too many layers may cause shader compilation issues");
    static assert(inputSize == 44, "Fine network input size should be 44 (8 state + 36 pos_enc)");
}
