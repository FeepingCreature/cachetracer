/**
 * Neural network for learning SDF and color functions
 */
module mlp;

import std.stdio;

import vec3;
import backend;
import glbackend;
import builder;
import symbolic;
import evaluator;
import optimizer;
import scene;
import camera;
import gl;

/**
 * Two-stage MLP for faster rendering on low-end GPUs
 * Stage 1 (coarse): Runs at low resolution, outputs compact state vectors
 * Stage 2 (fine): Fragment shader, uses state + exact position for per-pixel color
 */
class TwoStageMLP {
    Backend backend;
    TypedBuilder builder;
    
    // Positional encoding config (shared between stages)
    enum L = 6;
    enum posEncSize = 3 * 2 * L;  // 36
    
    // State vector size (bottleneck between stages)
    enum stateSize = 8;
    
    // Coarse network: 36 (pos enc) -> 128 -> 128 -> 8 (state vec)
    enum v36 = value(posEncSize);
    enum v128 = value(128);
    enum v8 = value(stateSize);
    enum vBatch = value("batch");
    
    // Coarse stage parameters
    typeof(builder.parameter!(float, v36, v128)([posEncSize, 128], true)) coarse_w1;
    typeof(builder.parameter!(float, v128)([128], true)) coarse_b1;
    typeof(builder.parameter!(float, v128, v128)([128, 128], true)) coarse_w2;
    typeof(builder.parameter!(float, v128)([128], true)) coarse_b2;
    typeof(builder.parameter!(float, v128, v8)([128, stateSize], true)) coarse_w3;
    typeof(builder.parameter!(float, v8)([stateSize], true)) coarse_b3;
    
    // Fine network: (8 state + 36 pos enc) = 44 -> 32 -> 32 -> 3 (rgb)
    enum v44 = value(stateSize + posEncSize);  // 44
    enum v32 = value(32);
    enum v3 = value(3);
    
    typeof(builder.parameter!(float, v44, v32)([44, 32], true)) fine_w1;
    typeof(builder.parameter!(float, v32)([32], true)) fine_b1;
    typeof(builder.parameter!(float, v32, v32)([32, 32], true)) fine_w2;
    typeof(builder.parameter!(float, v32)([32], true)) fine_b2;
    typeof(builder.parameter!(float, v32, v3)([32, 3], true)) fine_w3;
    typeof(builder.parameter!(float, v3)([3], true)) fine_b3;
    
    SGD optimizer;
    
    this(Backend backend) {
        this.backend = backend;
        this.builder = TypedBuilder(backend);
        
        // Initialize coarse parameters
        coarse_w1 = builder.parameter!(float, v36, v128)([posEncSize, 128], true);
        coarse_b1 = builder.parameter!(float, v128)([128], true);
        coarse_w2 = builder.parameter!(float, v128, v128)([128, 128], true);
        coarse_b2 = builder.parameter!(float, v128)([128], true);
        coarse_w3 = builder.parameter!(float, v128, v8)([128, stateSize], true);
        coarse_b3 = builder.parameter!(float, v8)([stateSize], true);
        
        // Initialize fine parameters
        fine_w1 = builder.parameter!(float, v44, v32)([44, 32], true);
        fine_b1 = builder.parameter!(float, v32)([32], true);
        fine_w2 = builder.parameter!(float, v32, v32)([32, 32], true);
        fine_b2 = builder.parameter!(float, v32)([32], true);
        fine_w3 = builder.parameter!(float, v32, v3)([32, 3], true);
        fine_b3 = builder.parameter!(float, v3)([3], true);
        
        initializeWeights();
        optimizer = new SGD(backend, 0.001f);
    }
    
    void initializeWeights() {
        import std.random : uniform;
        import std.array : array;
        import std.range : generate, take;
        
        auto genWeights(size_t n) {
            return generate!(() => uniform(-0.1f, 0.1f)).take(n).array;
        }
        
        // Coarse stage
        builder.upload(coarse_w1, genWeights(posEncSize * 128));
        builder.upload(coarse_b1, genWeights(128));
        builder.upload(coarse_w2, genWeights(128 * 128));
        builder.upload(coarse_b2, genWeights(128));
        builder.upload(coarse_w3, genWeights(128 * stateSize));
        builder.upload(coarse_b3, genWeights(stateSize));
        
        // Fine stage
        builder.upload(fine_w1, genWeights(44 * 32));
        builder.upload(fine_b1, genWeights(32));
        builder.upload(fine_w2, genWeights(32 * 32));
        builder.upload(fine_b2, genWeights(32));
        builder.upload(fine_w3, genWeights(32 * 3));
        builder.upload(fine_b3, genWeights(3));
    }
    
    /**
     * Split positions into separate x, y, z arrays (CPU preprocessing)
     */
    static void splitPositions(float[] positions, size_t batchSize, 
                               out float[] xCoords, out float[] yCoords, out float[] zCoords) {
        xCoords.length = batchSize;
        yCoords.length = batchSize;
        zCoords.length = batchSize;
        
        foreach (i; 0 .. batchSize) {
            xCoords[i] = positions[i * 3 + 0];
            yCoords[i] = positions[i * 3 + 1];
            zCoords[i] = positions[i * 3 + 2];
        }
    }
    
    /**
     * Apply positional encoding using GPU sin/cos operations
     * Input: separate x, y, z coordinate tensors (batch, 1) each
     * Output: encoded positions (batch, 36)
     * 
     * Uses compile-time recursion - each function call has its own inferred type
     */
    auto buildPositionalEncodingGPU(XType, YType, ZType)(
        XType xCoords, YType yCoords, ZType zCoords, size_t batchSize
    ) {
        import std.math : PI;
        
        // Helper to create sin and cos features for a coordinate at a frequency level
        auto makeFeatures(CoordType)(CoordType coords, int level) {
            float freq = (1 << level) * PI;
            auto freqScalar = builder.parameter!(float, value(1))([1], false);
            builder.upload(freqScalar, [freq]);
            auto freqVec = builder.broadcast!(float, 0, vBatch)(freqScalar, batchSize);
            auto scaled = builder.mul(coords, freqVec);
            
            struct Features {
                typeof(builder.sin(scaled)) sin;
                typeof(builder.cos(scaled)) cos;
            }
            return Features(builder.sin(scaled), builder.cos(scaled));
        }
        
        // Compile-time recursive functions to build encoding
        auto appendXCoordFeatures(size_t level)() {
            static if (level == 0) {
                // Base case: sin and cos for X level 0
                auto feat = makeFeatures(xCoords, 0);
                return builder.concat!1(feat.sin, feat.cos);
            } else static if (level < L) {
                auto prev = appendXCoordFeatures!(level - 1)();
                auto feat = makeFeatures(xCoords, level);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else {
                // Done with X, move to Y
                return appendYCoordFeatures!0();
            }
        }
        
        auto appendYCoordFeatures(size_t level)() {
            static if (level == 0) {
                // Get end of X chain, add Y level 0
                auto prev = appendXCoordFeatures!(L - 1)();
                auto feat = makeFeatures(yCoords, 0);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else static if (level < L) {
                auto prev = appendYCoordFeatures!(level - 1)();
                auto feat = makeFeatures(yCoords, level);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else {
                // Done with Y, move to Z
                return appendZCoordFeatures!0();
            }
        }
        
        auto appendZCoordFeatures(size_t level)() {
            static if (level == 0) {
                // Get end of Y chain, add Z level 0
                auto prev = appendYCoordFeatures!(L - 1)();
                auto feat = makeFeatures(zCoords, 0);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else static if (level < L) {
                auto prev = appendZCoordFeatures!(level - 1)();
                auto feat = makeFeatures(zCoords, level);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else {
                static assert(false, "Should not reach here");
            }
        }
        
        // Start the recursion at the end: Z level L-1 
        return appendZCoordFeatures!(L - 1)();
    }
    
    /**
     * Coarse forward pass: pos_enc → state vector
     */
    auto forwardCoarse(Input)(Input positions, size_t batchSize) {
        auto h1 = builder.matmul(positions, coarse_w1);
        auto b1_broadcast = builder.broadcast!(float, 0, vBatch)(coarse_b1, batchSize);
        auto h1b = builder.add(h1, b1_broadcast);
        auto a1 = builder.relu(h1b);
        
        auto h2 = builder.matmul(a1, coarse_w2);
        auto b2_broadcast = builder.broadcast!(float, 0, vBatch)(coarse_b2, batchSize);
        auto h2b = builder.add(h2, b2_broadcast);
        auto a2 = builder.relu(h2b);
        
        auto state = builder.matmul(a2, coarse_w3);
        auto b3_broadcast = builder.broadcast!(float, 0, vBatch)(coarse_b3, batchSize);
        return builder.add(state, b3_broadcast);  // No activation on state vector
    }
    
    /**
     * Fine forward pass: [state, pos_enc] → RGB
     */
    auto forwardFine(ConcatInput)(ConcatInput concatenated, size_t batchSize) {
        auto h1 = builder.matmul(concatenated, fine_w1);
        auto b1_broadcast = builder.broadcast!(float, 0, vBatch)(fine_b1, batchSize);
        auto h1b = builder.add(h1, b1_broadcast);
        auto a1 = builder.relu(h1b);
        
        auto h2 = builder.matmul(a1, fine_w2);
        auto b2_broadcast = builder.broadcast!(float, 0, vBatch)(fine_b2, batchSize);
        auto h2b = builder.add(h2, b2_broadcast);
        auto a2 = builder.relu(h2b);
        
        auto output = builder.matmul(a2, fine_w3);
        auto b3_broadcast = builder.broadcast!(float, 0, vBatch)(fine_b3, batchSize);
        auto outputBias = builder.add(output, b3_broadcast);
        
        return builder.sigmoid(outputBias);
    }
    
    /**
     * End-to-end forward pass (for training)
     */
    auto forward(Input)(Input positions, size_t batchSize) {
        auto state = forwardCoarse(positions, batchSize);
        // In training, we'll concatenate state with positions for fine stage
        // For now, return just coarse output for testing
        return state;
    }
    
    /**
     * Train both stages end-to-end
     * KEY TRICK: Coarse stage gets randomly offset positions to force it to learn
     * smooth/low-frequency scene features. Fine stage gets exact positions to add details.
     */
    void train(float[] positions, float[] targets, size_t batchSize) {
        import std.random : uniform;
        import std.algorithm : map;
        import std.range : iota;
        import std.array : array;
        
        // Create jittered positions for coarse stage (offset by random amount)
        float[] jitteredPositions = new float[positions.length];
        float jitterScale = 0.02f;  // Small jitter to force smooth features (2% of 1.0 tile size)
        
        foreach (i; 0 .. batchSize) {
            jitteredPositions[i * 3 + 0] = positions[i * 3 + 0] + uniform(-jitterScale, jitterScale);
            jitteredPositions[i * 3 + 1] = positions[i * 3 + 1] + uniform(-jitterScale, jitterScale);
            jitteredPositions[i * 3 + 2] = positions[i * 3 + 2] + uniform(-jitterScale, jitterScale);
        }
        
        // Split positions into x, y, z arrays
        float[] xExact, yExact, zExact;
        float[] xJittered, yJittered, zJittered;
        splitPositions(positions, batchSize, xExact, yExact, zExact);
        splitPositions(jitteredPositions, batchSize, xJittered, yJittered, zJittered);
        
        // Upload coordinate arrays and build encoding on GPU
        auto uploadCoord(float[] data) {
            auto param = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
            builder.upload(param, data);
            return param;
        }
        
        auto xParamExact = uploadCoord(xExact);
        auto yParamExact = uploadCoord(yExact);
        auto zParamExact = uploadCoord(zExact);
        auto encodedExact = buildPositionalEncodingGPU(xParamExact, yParamExact, zParamExact, batchSize);
        
        auto xParamJittered = uploadCoord(xJittered);
        auto yParamJittered = uploadCoord(yJittered);
        auto zParamJittered = uploadCoord(zJittered);
        auto encodedJittered = buildPositionalEncodingGPU(xParamJittered, yParamJittered, zParamJittered, batchSize);
        
        // Coarse stage: uses jittered positions (forces it to learn smooth features)
        auto state = forwardCoarse(encodedJittered, batchSize);
        
        // Fine stage: uses exact positions (can learn precise details)
        
        // Concatenate state with EXACT position encoding for fine stage
        auto concatenated = builder.concat!1(state, encodedExact);  // (batch, 8+36=44)
        
        auto targetParam = builder.parameter!(float, vBatch, v3)([batchSize, 3], false);
        builder.upload(targetParam, targets);
        
        auto pred = forwardFine(concatenated, batchSize);
        auto diff = builder.sub(pred, targetParam);
        auto squaredError = builder.mul(diff, diff);
        
        // Sum to get total loss (GPU-side reduction)
        auto sumPerSample = builder.sum!1(squaredError);  // (batch, 3) -> (batch,)
        auto totalLossNode = builder.sum!0(sumPerSample); // (batch,) -> (1,)
        
        auto eval = new Evaluator(backend, totalLossNode.node);
        auto lossView = eval.materialize();
        auto lossData = cast(float[])backend.download(lossView.buffer, float.sizeof);
        
        float avgLoss = lossData[0] / (batchSize * 3);
        writefln!"Loss: %.6f"(avgLoss);
        
        eval.backward();
        
        auto params = [
            coarse_w1.node, coarse_b1.node, coarse_w2.node, coarse_b2.node, coarse_w3.node, coarse_b3.node,
            fine_w1.node, fine_b1.node, fine_w2.node, fine_b2.node, fine_w3.node, fine_b3.node
        ];
        optimizer.step(params);
        optimizer.zeroGrad(params);
        eval.cleanup();
    }
    
    /**
     * Predict state vectors at coarse resolution (for rendering)
     */
    float[] predictCoarse(float[] positions, size_t batchSize) {
        // Split positions and build encoding on GPU
        float[] xCoords, yCoords, zCoords;
        splitPositions(positions, batchSize, xCoords, yCoords, zCoords);
        
        auto xParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        auto yParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        auto zParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        builder.upload(xParam, xCoords);
        builder.upload(yParam, yCoords);
        builder.upload(zParam, zCoords);
        
        auto encoded = buildPositionalEncodingGPU(xParam, yParam, zParam, batchSize);
        auto state = forwardCoarse(encoded, batchSize);
        auto eval = new Evaluator(backend, state.node);
        auto resultView = eval.materialize();
        
        auto bytes = backend.download(resultView.buffer, batchSize * stateSize * float.sizeof);
        eval.cleanup();
        return cast(float[])bytes;
    }
    
    /**
     * GPU result for fine stage predictions (no CPU download)
     */
    struct GPUColorResult {
        BufferID buffer;
        size_t numPixels;
        Evaluator eval;
    }
    
    /**
     * Predict RGB colors using fine stage - GPU version (no download)
     * Returns GPU buffer handle for direct OpenGL usage
     */
    GPUColorResult predictFineGPU(float[] concatenatedInputs, size_t batchSize) {
        auto concatParam = builder.parameter!(float, vBatch, v44)([batchSize, 44], false);
        builder.upload(concatParam, concatenatedInputs);
        
        auto pred = forwardFine(concatParam, batchSize);
        auto eval = new Evaluator(backend, pred.node);
        auto resultView = eval.materialize();
        
        // Return GPU buffer without downloading
        return GPUColorResult(resultView.buffer, batchSize, eval);
    }
    
    /**
     * Predict RGB colors using fine stage (for rendering)
     * Input: concatenated [state, pos_enc] for each pixel
     */
    float[] predictFine(float[] concatenatedInputs, size_t batchSize) {
        auto concatParam = builder.parameter!(float, vBatch, v44)([batchSize, 44], false);
        builder.upload(concatParam, concatenatedInputs);
        
        auto pred = forwardFine(concatParam, batchSize);
        auto eval = new Evaluator(backend, pred.node);
        auto resultView = eval.materialize();
        
        auto bytes = backend.download(resultView.buffer, batchSize * 3 * float.sizeof);
        eval.cleanup();
        return cast(float[])bytes;
    }
    
    /**
     * Get fine stage weights for shader generation
     */
    auto getFineWeights() {
        struct FineWeights {
            float[] w1;  // 44x32
            float[] b1;  // 32
            float[] w2;  // 32x32
            float[] b2;  // 32
            float[] w3;  // 32x3
            float[] b3;  // 3
        }
        
        FineWeights weights;
        weights.w1 = builder.download(fine_w1);
        weights.b1 = builder.download(fine_b1);
        weights.w2 = builder.download(fine_w2);
        weights.b2 = builder.download(fine_b2);
        weights.w3 = builder.download(fine_w3);
        weights.b3 = builder.download(fine_b3);
        return weights;
    }
}

/**
 * Original single-stage MLP (kept for backwards compatibility)
 */
class SceneMLP {
    Backend backend;
    TypedBuilder builder;
    
    // Positional encoding: L frequency levels, 2 features (sin/cos) per level per dimension
    enum L = 6;  // Frequency levels: 2^0, 2^1, ..., 2^5
    enum posEncSize = 3 * 2 * L;  // 3 input dims * 2 (sin/cos) * L levels = 36
    
    // Network: 36 (pos enc) -> 128 -> 128 -> 128 -> 3 (rgb)
    enum v36 = value(posEncSize);  // positional encoding features
    enum v3 = value(3);            // output: rgb
    enum v128 = value(128);        // hidden
    enum vBatch = value("batch");
    
    // Parameters
    typeof(builder.parameter!(float, v36, v128)([posEncSize, 128], true)) w1;
    typeof(builder.parameter!(float, v128)([128], true)) b1;
    typeof(builder.parameter!(float, v128, v128)([128, 128], true)) w2;
    typeof(builder.parameter!(float, v128)([128], true)) b2;
    typeof(builder.parameter!(float, v128, v128)([128, 128], true)) w3;
    typeof(builder.parameter!(float, v128)([128], true)) b3;
    typeof(builder.parameter!(float, v128, v3)([128, 3], true)) w4;
    typeof(builder.parameter!(float, v3)([3], true)) b4;
    
    SGD optimizer;
    
    this(Backend backend) {
        this.backend = backend;
        this.builder = TypedBuilder(backend);
        
        // Initialize parameters
        w1 = builder.parameter!(float, v36, v128)([posEncSize, 128], true);
        b1 = builder.parameter!(float, v128)([128], true);
        w2 = builder.parameter!(float, v128, v128)([128, 128], true);
        b2 = builder.parameter!(float, v128)([128], true);
        w3 = builder.parameter!(float, v128, v128)([128, 128], true);
        b3 = builder.parameter!(float, v128)([128], true);
        w4 = builder.parameter!(float, v128, v3)([128, 3], true);
        b4 = builder.parameter!(float, v3)([3], true);
        
        initializeWeights();
        optimizer = new SGD(backend, 0.0005f);  // Increased learning rate
    }
    
    void initializeWeights() {
        import std.random : uniform;
        import std.array : array;
        import std.range : generate, take;
        
        auto genWeights(size_t n) {
            return generate!(() => uniform(-0.1f, 0.1f)).take(n).array;
        }
        
        builder.upload(w1, genWeights(posEncSize * 128));
        builder.upload(b1, genWeights(128));
        builder.upload(w2, genWeights(128 * 128));
        builder.upload(b2, genWeights(128));
        builder.upload(w3, genWeights(128 * 128));
        builder.upload(b3, genWeights(128));
        builder.upload(w4, genWeights(128 * 3));
        builder.upload(b4, genWeights(3));
    }
    
    /**
     * Split positions into separate x, y, z arrays (CPU preprocessing)
     */
    static void splitPositions(float[] positions, size_t batchSize, 
                               out float[] xCoords, out float[] yCoords, out float[] zCoords) {
        xCoords.length = batchSize;
        yCoords.length = batchSize;
        zCoords.length = batchSize;
        
        foreach (i; 0 .. batchSize) {
            xCoords[i] = positions[i * 3 + 0];
            yCoords[i] = positions[i * 3 + 1];
            zCoords[i] = positions[i * 3 + 2];
        }
    }
    
    /**
     * Apply positional encoding using GPU sin/cos operations
     * Input: separate x, y, z coordinate tensors (batch, 1) each
     * Output: encoded positions (batch, 36)
     * 
     * Uses compile-time recursion - each function call has its own inferred type
     */
    auto buildPositionalEncodingGPU(XType, YType, ZType)(
        XType xCoords, YType yCoords, ZType zCoords, size_t batchSize
    ) {
        import std.math : PI;
        
        // Helper to create sin and cos features for a coordinate at a frequency level
        auto makeFeatures(CoordType)(CoordType coords, int level) {
            float freq = (1 << level) * PI;
            auto freqScalar = builder.parameter!(float, value(1))([1], false);
            builder.upload(freqScalar, [freq]);
            auto freqVec = builder.broadcast!(float, 0, vBatch)(freqScalar, batchSize);
            auto scaled = builder.mul(coords, freqVec);
            
            struct Features {
                typeof(builder.sin(scaled)) sin;
                typeof(builder.cos(scaled)) cos;
            }
            return Features(builder.sin(scaled), builder.cos(scaled));
        }
        
        // Compile-time recursive functions to build encoding
        auto appendXCoordFeatures(size_t level)() {
            static if (level == 0) {
                // Base case: sin and cos for X level 0
                auto feat = makeFeatures(xCoords, 0);
                return builder.concat!1(feat.sin, feat.cos);
            } else static if (level < L) {
                auto prev = appendXCoordFeatures!(level - 1)();
                auto feat = makeFeatures(xCoords, level);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else {
                // Done with X, move to Y
                return appendYCoordFeatures!0();
            }
        }
        
        auto appendYCoordFeatures(size_t level)() {
            static if (level == 0) {
                // Get end of X chain, add Y level 0
                auto prev = appendXCoordFeatures!(L - 1)();
                auto feat = makeFeatures(yCoords, 0);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else static if (level < L) {
                auto prev = appendYCoordFeatures!(level - 1)();
                auto feat = makeFeatures(yCoords, level);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else {
                // Done with Y, move to Z
                return appendZCoordFeatures!0();
            }
        }
        
        auto appendZCoordFeatures(size_t level)() {
            static if (level == 0) {
                // Get end of Y chain, add Z level 0
                auto prev = appendYCoordFeatures!(L - 1)();
                auto feat = makeFeatures(zCoords, 0);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else static if (level < L) {
                auto prev = appendZCoordFeatures!(level - 1)();
                auto feat = makeFeatures(zCoords, level);
                auto withSin = builder.concat!1(prev, feat.sin);
                auto withCos = builder.concat!1(withSin, feat.cos);
                return withCos;
            } else {
                static assert(false, "Should not reach here");
            }
        }
        
        // Start the recursion at the end: Z level L-1 
        return appendZCoordFeatures!(L - 1)();
    }
    
    // Forward pass
    auto forward(Input)(Input positions, size_t batchSize) {
        // positions is already positionally encoded (batch, 36)
        auto h1 = builder.matmul(positions, w1);
        auto b1_broadcast = builder.broadcast!(float, 0, vBatch)(b1, batchSize);
        auto h1b = builder.add(h1, b1_broadcast);
        auto a1 = builder.relu(h1b);
        
        auto h2 = builder.matmul(a1, w2);
        auto b2_broadcast = builder.broadcast!(float, 0, vBatch)(b2, batchSize);
        auto h2b = builder.add(h2, b2_broadcast);
        auto a2 = builder.relu(h2b);
        
        auto h3 = builder.matmul(a2, w3);
        auto b3_broadcast = builder.broadcast!(float, 0, vBatch)(b3, batchSize);
        auto h3b = builder.add(h3, b3_broadcast);
        auto a3 = builder.relu(h3b);
        
        auto output = builder.matmul(a3, w4);
        auto b4_broadcast = builder.broadcast!(float, 0, vBatch)(b4, batchSize);
        auto outputBias = builder.add(output, b4_broadcast);
        
        // Sigmoid activation to clamp output to [0, 1] range (RGB colors)
        return builder.sigmoid(outputBias);
    }
    
    // Train on samples: positions (N, 3) -> targets (N, 3)
    void train(float[] positions, float[] targets, size_t batchSize) {
        import std.algorithm : map;
        import std.range : iota;
        import std.array : array;
        
        // Split positions and build encoding on GPU
        float[] xCoords, yCoords, zCoords;
        splitPositions(positions, batchSize, xCoords, yCoords, zCoords);
        
        auto xParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        auto yParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        auto zParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        builder.upload(xParam, xCoords);
        builder.upload(yParam, yCoords);
        builder.upload(zParam, zCoords);
        
        auto encoded = buildPositionalEncodingGPU(xParam, yParam, zParam, batchSize);
        
        auto targetParam = builder.parameter!(float, vBatch, v3)([batchSize, 3], false);
        builder.upload(targetParam, targets);
        
        auto pred = forward(encoded, batchSize);
        auto diff = builder.sub(pred, targetParam);
        auto squaredError = builder.mul(diff, diff);
        
        // Sum to get total loss (GPU-side reduction)
        auto sumPerSample = builder.sum!1(squaredError);  // (batch, 3) -> (batch,)
        auto totalLossNode = builder.sum!0(sumPerSample); // (batch,) -> (1,)
        
        auto eval = new Evaluator(backend, totalLossNode.node);
        auto lossView = eval.materialize();
        auto lossData = cast(float[])backend.download(lossView.buffer, float.sizeof);
        
        float avgLoss = lossData[0] / (batchSize * 3);
        writefln!"Loss: %.6f"(avgLoss);
        eval.backward();
        
        optimizer.step([w1.node, b1.node, w2.node, b2.node, w3.node, b3.node, w4.node, b4.node]);
        optimizer.zeroGrad([w1.node, b1.node, w2.node, b2.node, w3.node, b3.node, w4.node, b4.node]);
        eval.cleanup();
    }
    
    // Batch prediction - main interface
    // Input: flat array [x1,y1,z1, x2,y2,z2, ...]
    // Output: flat array [r1,g1,b1, r2,g2,b2, ...]
    float[] predictBatch(float[] positions, size_t batchSize) {
        // Split positions and build encoding on GPU
        float[] xCoords, yCoords, zCoords;
        splitPositions(positions, batchSize, xCoords, yCoords, zCoords);
        
        auto xParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        auto yParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        auto zParam = builder.parameter!(float, vBatch, value(1))([batchSize, 1], false);
        builder.upload(xParam, xCoords);
        builder.upload(yParam, yCoords);
        builder.upload(zParam, zCoords);
        
        auto encoded = buildPositionalEncodingGPU(xParam, yParam, zParam, batchSize);
        auto pred = forward(encoded, batchSize);
        auto eval = new Evaluator(backend, pred.node);
        auto resultView = eval.materialize();
        
        // Download from the materialized buffer (batch x 3 floats)
        auto bytes = backend.download(resultView.buffer, batchSize * 3 * float.sizeof);
        eval.cleanup();
        return cast(float[])bytes;
    }
}

/**
 * Generate training samples at ray hit points from current camera
 * Only samples surface colors - CPU handles raymarching
 */
struct TrainingSampler {
    static void sampleHitPoints(
        Scene groundTruth,
        Camera camera,
        int numSamples,
        out float[] positions,
        out float[] targets
    ) {
        import std.random : uniform;
        import std.math : PI, cos, sin, tan;
        
        positions.length = numSamples * 3;
        targets.length = numSamples * 3;
        
        // Camera setup
        float yawRad = camera.yaw * PI / 180.0f;
        float pitchRad = camera.pitch * PI / 180.0f;
        
        Vec3 forward = Vec3(
            cos(pitchRad) * cos(yawRad),
            sin(pitchRad),
            cos(pitchRad) * sin(yawRad)
        );
        
        Vec3 right = forward.cross(Vec3(0, 1, 0)).normalized();
        Vec3 up = right.cross(forward);
        Vec3 ro = Vec3(camera.position[0], camera.position[1], camera.position[2]);
        
        float fov = 90.0f;
        float fovScale = tan(fov * PI / 180.0f / 2.0f);
        
        // Fixed aspect ratio for training (independent of window size)
        float aspectRatio = 16.0f / 9.0f;
        
        foreach (i; 0 .. numSamples) {
            // Random point in normalized device coordinates [-1, 1]
            float u = uniform(-1.0f, 1.0f) * aspectRatio;
            float v = uniform(-1.0f, 1.0f);
            
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            
            // CPU raymarch to find hit point
            float t = raymarch(groundTruth, ro, rd);
            
            if (t > 0.0f) {
                // Hit - sample color at surface
                Vec3 hitPos = ro + rd * t;
                Vec3 color = groundTruth.color(hitPos);
                
                positions[i * 3 + 0] = hitPos.x;
                positions[i * 3 + 1] = hitPos.y;
                positions[i * 3 + 2] = hitPos.z;
                
                targets[i * 3 + 0] = color.x;
                targets[i * 3 + 1] = color.y;
                targets[i * 3 + 2] = color.z;
            } else {
                // Miss - sample sky color at far point
                Vec3 farPos = ro + rd * 100.0f;
                
                positions[i * 3 + 0] = farPos.x;
                positions[i * 3 + 1] = farPos.y;
                positions[i * 3 + 2] = farPos.z;
                
                // Sky color
                targets[i * 3 + 0] = 0.5f;
                targets[i * 3 + 1] = 0.7f;
                targets[i * 3 + 2] = 1.0f;
            }
        }
    }
    
    /**
     * CPU raymarch using ground truth SDF
     */
    private static float raymarch(Scene scene, Vec3 ro, Vec3 rd, float maxDist = 100.0f) {
        float t = 0.0f;
        
        foreach (_; 0 .. 100) {
            Vec3 p = ro + rd * t;
            float d = scene.sdf(p);
            
            if (d < 0.001f) return t;
            if (t > maxDist) break;
            
            t += d;
        }
        
        return -1.0f;  // No hit
    }
}
