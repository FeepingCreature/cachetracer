# Plan: Centralize MLP Architecture Configuration

## Problem

Currently, the MLP architecture is hardcoded in multiple places:

1. **`mlp.d`** - D code with hardcoded sizes:
   - `enum v256 = value(256);` and other dimension enums
   - Parameter declarations: `parameter!(float, v36, v256)([posEncSize, 256], true)`
   - Forward pass code with specific layer counts
   - Weight initialization with hardcoded array sizes
   - Comments describing "36 → 256 → 256 → 8"

2. **`shaders.d`** - GLSL code with hardcoded constants:
   - Array sizes: `float h1[256];`
   - Loop bounds: `for (int i = 0; i < 256; i++)`
   - Comments describing layer dimensions

**Current architectures:**
- Coarse: `36 (pos enc) → 256 → 256 → 8 (state)`
- Fine: `44 (state + pos enc) → 32 → 32 → 3 (rgb)`

Changing the network shape requires editing ~15+ locations across 2 files.

## Goal

Define network architecture in **one centralized location** at compile time, then generate all code from that single source of truth.

## Proposed Solution

### Step 1: Create Architecture Configuration Module

Create `raytracer/source/mlp_config.d`:

```d
/**
 * Centralized MLP architecture configuration
 * CHANGE NETWORK SHAPES HERE!
 */
module mlp_config;

/**
 * Coarse network architecture
 * Learns smooth/low-frequency scene features from jittered positions
 */
struct CoarseConfig {
    enum inputSize = 36;          // Positional encoding size (3 coords × 2 funcs × 6 levels)
    enum outputSize = 8;          // State vector size (bottleneck between stages)
    enum hiddenSizes = [256, 256]; // Hidden layer sizes (can add/remove layers here!)
}

/**
 * Fine network architecture  
 * Adds high-frequency details using exact positions + coarse state
 */
struct FineConfig {
    enum inputSize = CoarseConfig.outputSize + 36;  // State (8) + pos enc (36) = 44
    enum outputSize = 3;          // RGB color
    enum hiddenSizes = [32, 32];  // Hidden layer sizes (can add/remove layers here!)
}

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
```

**Key insight**: The `hiddenSizes` array can have any length! Want a deeper network? Add more elements. Shallower? Remove elements.

### Step 2: Refactor `mlp.d` to Use Config

Changes needed:

1. **Import config**:
   ```d
   import mlp_config;
   ```

2. **Replace hardcoded enums** with generated ones:
   ```d
   // OLD:
   enum v256 = value(256);
   enum v32 = value(32);
   
   // NEW (generated from config):
   template coarseHiddenValue(size_t index) {
       enum coarseHiddenValue = value(CoarseConfig.hiddenSizes[index]);
   }
   alias v256_0 = coarseHiddenValue!0;  // First hidden layer
   alias v256_1 = coarseHiddenValue!1;  // Second hidden layer
   // etc.
   ```

3. **Generate parameters dynamically**:
   Instead of hardcoding `coarse_w1`, `coarse_w2`, etc., use compile-time loops or templates:
   
   ```d
   // Generate coarse layer parameters
   TypedParamNode!(float, ...)[] coarseWeights;
   TypedParamNode!(float, ...)[] coarseBiases;
   
   static foreach (i; 0 .. CoarseConfig.hiddenSizes.length + 1) {
       // Generate weight and bias for each layer
       // Layer 0: input → hidden[0]
       // Layer 1: hidden[0] → hidden[1]
       // Layer N: hidden[N-1] → output
   }
   ```

4. **Generate forward pass code**:
   Use compile-time loops to build the forward pass instead of hardcoded `h1 = ...; h2 = ...; etc.`

### Step 3: Generate GLSL Shaders from Config

Instead of hardcoded shader strings in `shaders.d`, generate them from the config:

```d
/**
 * Generate GLSL code for MLP forward pass
 */
string generateMLPForwardGLSL(alias Config)(string prefix) {
    import std.format : format;
    import std.array : appender;
    
    auto code = appender!string;
    
    // Generate arrays for each hidden layer
    foreach (i, hiddenSize; Config.hiddenSizes) {
        code ~= format!"    float h%d[%d];\n"(i + 1, hiddenSize);
    }
    
    // Generate layer computations
    size_t prevSize = Config.inputSize;
    
    foreach (i, hiddenSize; Config.hiddenSizes) {
        code ~= format!"\n    // Layer %d: %d → %d\n"(i + 1, prevSize, hiddenSize);
        code ~= format!"    for (int j = 0; j < %d; j++) {\n"(hiddenSize);
        code ~= format!"        float sum = %s_b%d.data[j];\n"(prefix, i + 1);
        code ~= format!"        for (int k = 0; k < %d; k++) {\n"(prevSize);
        
        if (i == 0) {
            code ~= format!"            sum += inputs[k] * %s_w%d.data[k * %d + j];\n"(
                prefix, i + 1, hiddenSize);
        } else {
            code ~= format!"            sum += h%d[k] * %s_w%d.data[k * %d + j];\n"(
                i, prefix, i + 1, hiddenSize);
        }
        
        code ~= "        }\n";
        code ~= format!"        h%d[j] = max(0.0, sum);  // ReLU\n"(i + 1);
        code ~= "    }\n";
        
        prevSize = hiddenSize;
    }
    
    // Output layer
    // ... similar logic for final layer
    
    return code.data;
}
```

Then use this in shader generation:

```d
immutable coarseComputeShader = q{
#version 430
// ... bindings and uniforms ...

void coarseMLP(float posEnc[36], out float state[8]) {
} ~ generateMLPForwardGLSL!CoarseConfig("coarse") ~ q{
}
// ... rest of shader ...
};
```

### Step 4: Dynamic Weight Buffer Bindings

Since the number of weight/bias buffers changes with network depth, we need to:

1. **Generate buffer layout indices**:
   ```d
   enum coarseW1Binding = 0;
   enum coarseB1Binding = 1;
   enum coarseW2Binding = 2;
   // ... auto-generated based on hiddenSizes.length
   enum fineW1Binding = coarseB1Binding + CoarseConfig.hiddenSizes.length + 1;
   // etc.
   ```

2. **Update `app.d` to bind correct number of SSBOs**:
   ```d
   // Bind coarse weights (auto-generated loop)
   static foreach (i; 0 .. CoarseConfig.hiddenSizes.length + 1) {
       glBindBufferBase(GL_SHADER_STORAGE_BUFFER, bindingIndex++, coarseWeights[i]);
       glBindBufferBase(GL_SHADER_STORAGE_BUFFER, bindingIndex++, coarseBiases[i]);
   }
   ```

## Implementation Steps

### Phase 1: Create Config Module (1 hour)
- [x] Create `raytracer/source/mlp_config.d`
- [x] Define `CoarseConfig`, `FineConfig`, `PosEncConfig`
- [x] Add compile-time validation (assert sizes match)

### Phase 2: Refactor `mlp.d` Data Structures (2 hours)
- [x] Replace hardcoded enums with config-driven values
- [x] Use config for all parameter sizes
- [x] Add static asserts to validate config assumptions
- [x] Update `initializeWeights()` to use config sizes

**Note**: Keeping individual parameter variables (not arrays) since each has a unique type in D's template system. The win is that all sizes now come from the config!

### Phase 3: Refactor `mlp.d` Forward Passes (2 hours)
- [x] Create `forwardNetwork()` template that works for any config
- [x] Use compile-time `static foreach` to build layers dynamically
- [x] Use string mixins to generate parameter declarations
- [x] Remove 2-layer restriction - now supports arbitrary depths!

**Implementation notes:**
- Used string mixin generation for parameter declarations (can't use tuples with `typeof(builder.parameter(...))`)
- `forwardNetwork` template uses `static foreach` to build computation graph at compile time
- All parameter access uses `mixin()` with formatted strings to reference dynamically-named variables
- Optimizer parameter list also generated dynamically

### Phase 4: Generate GLSL Shaders (3 hours)
- [ ] Create `generateMLPForwardGLSL()` template function
- [ ] Create `generateShaderBindings()` for SSBO declarations
- [ ] Update `shaders.d` to use generated code
- [ ] Test that generated shaders compile

### Phase 5: Update `app.d` Bindings (1 hour)
- [ ] Auto-generate SSBO binding indices
- [ ] Loop over weight/bias arrays instead of hardcoding
- [ ] Update cleanup code

### Phase 6: Testing (1 hour)
- [ ] Verify same results with default config
- [ ] Try different network shapes:
  - Coarse: `[128, 64]` (smaller)
  - Coarse: `[512, 512, 256]` (deeper)
  - Fine: `[64]` (single hidden layer)
  - Fine: `[128, 64, 32]` (deeper)
- [ ] Profile performance of different architectures

## Expected Benefits

1. **Single point of change**: Edit 3 lines in `mlp_config.d` to change entire architecture
2. **Compile-time safety**: Mismatched sizes caught at compile time
3. **Experimentation**: Easily try deeper/shallower networks
4. **Maintainability**: No risk of forgetting to update one of 15 hardcoded locations

## Example: Changing Network Shape

**Before** (15+ edits across 2 files):
```d
// mlp.d
enum v256 = value(256);  // Change to 512?
// ... 10 more edits ...

// shaders.d
float h1[256];  // Change to 512?
for (int i = 0; i < 256; i++)  // Change to 512?
// ... 5 more edits ...
```

**After** (1 edit):
```d
// mlp_config.d
struct CoarseConfig {
    enum hiddenSizes = [512, 512];  // Changed from [256, 256]
}
```

Everything else auto-updates!

## Alternative Approaches Considered

### Option A: Runtime Configuration
- **Pro**: Can change without recompiling
- **Con**: Lose compile-time type safety
- **Con**: Need dynamic GLSL code generation at runtime
- **Verdict**: Not worth the complexity

### Option B: Preprocessor Macros
- **Pro**: Familiar to C/C++ developers
- **Con**: D has better compile-time features (templates, CTFE)
- **Con**: Harder to debug
- **Verdict**: D templates are cleaner

### Option C: Keep It Hardcoded
- **Pro**: Simple, explicit
- **Con**: Error-prone to change (current situation)
- **Verdict**: User explicitly wants to experiment, so this fails

## Risks and Mitigations

### Risk 1: GLSL Shader Too Large
If we make the network very deep (e.g., 10 layers), the shader might exceed size limits.

**Mitigation**: Add compile-time checks for reasonable sizes (e.g., max 5 layers).

### Risk 2: Compile-Time Code Gets Complex
Template metaprogramming can be hard to debug.

**Mitigation**: 
- Use compile-time unit tests
- Add `pragma(msg, ...)` to print generated code
- Keep templates simple (just loops and conditionals)

### Risk 3: Performance Regression
Dynamic loops in GLSL might be slower than unrolled code.

**Mitigation**: 
- Profile before/after
- Use `#pragma unroll` hints in generated GLSL
- Compare against current hardcoded version

## Future Extensions

Once centralized:
- **Mixed precision**: `enum useHalfPrecision = true;` → generates `float16` types
- **Activation functions**: `enum activation = ActivationType.GELU;` → generates GELU instead of ReLU
- **Normalization**: `enum useBatchNorm = true;` → adds batch norm layers
- **Residual connections**: `enum useResiduals = true;` → adds skip connections

All configurable from one place!

## Success Criteria

✅ Can change network depth by editing 1 line  
✅ Can change layer widths by editing 1 line  
✅ Generated code matches hardcoded version (bit-for-bit)  
✅ Shaders compile without errors  
✅ Training converges as before  
✅ No performance regression (< 5% slowdown)

## Timeline

Total estimated time: **10 hours**

Could be done in 2 sessions:
- Session 1 (5 hours): Phases 1-3 (config + D refactoring)
- Session 2 (5 hours): Phases 4-6 (GLSL generation + testing)

Or incrementally:
- Week 1: Create config, refactor one stage (coarse)
- Week 2: Refactor second stage (fine), test
- Week 3: GLSL generation
- Week 4: Testing and optimization
