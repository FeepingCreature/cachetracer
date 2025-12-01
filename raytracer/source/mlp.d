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
import scene : Scene, Ray, HitInfo, Material, shade;
import camera;
import gl;
import mlp_config;
import std.typecons : Tuple;
import std.meta : AliasSeq;

/**
 * Build a tuple type containing all layer parameters for a network
 * Uses the dirty template reassignment trick to accumulate types
 */
template NetworkParamTypes(alias Config) {
    // Start with empty tuple
    alias NetworkParamTypes = Tuple!();
    
    // Add layers one by one
    static foreach (layerIdx; 0 .. Config.hiddenSizes.length + 1) {{
        static if (layerIdx == 0) {
            // First layer: input -> hidden[0]
            enum inputSize = Config.inputSize;
            enum outputSize = Config.hiddenSizes[0];
        } else static if (layerIdx < Config.hiddenSizes.length) {
            // Hidden layer: hidden[i-1] -> hidden[i]
            enum inputSize = Config.hiddenSizes[layerIdx - 1];
            enum outputSize = Config.hiddenSizes[layerIdx];
        } else {
            // Output layer: hidden[last] -> output
            enum inputSize = Config.hiddenSizes[$ - 1];
            enum outputSize = Config.outputSize;
        }
        
        // Add (weight, bias) types to tuple
        // Note: We use AliasSeq to append to the tuple
        NetworkParamTypes = Tuple!(NetworkParamTypes.Types, size_t, size_t);
    }}
}

/**
 * Two-stage MLP for faster rendering on low-end GPUs
 * Stage 1 (coarse): Runs at low resolution, outputs compact state vectors
 * Stage 2 (fine): Fragment shader, uses state + exact position for per-pixel color
 * 
 * NOW SUPPORTS VARIABLE NETWORK DEPTHS! Just edit mlp_config.d
 */
class TwoStageMLP {
    Backend backend;
    TypedBuilder builder;
    
    // Positional encoding - now from config
    enum L = PosEncConfig.L;
    enum posEncSize = PosEncConfig.size;
    
    // Coarse network sizes from config
    enum coarseInputSize = CoarseConfig.inputSize;      // 36
    enum coarseHidden0 = CoarseConfig.hiddenSizes[0];   // 256
    enum coarseHidden1 = CoarseConfig.hiddenSizes[1];   // 256  
    enum coarseOutputSize = CoarseConfig.outputSize;    // 8
    
    // Coarse network value enums
    enum v36 = value(coarseInputSize);
    enum v256_0 = value(coarseHidden0);
    enum v256_1 = value(coarseHidden1);
    enum v8 = value(coarseOutputSize);
    enum vBatch = value("batch");
    
    // Coarse stage parameters - sizes from config
    typeof(builder.parameter!(float, v36, v256_0)([coarseInputSize, coarseHidden0], true)) coarse_w1;
    typeof(builder.parameter!(float, v256_0)([coarseHidden0], true)) coarse_b1;
    typeof(builder.parameter!(float, v256_0, v256_1)([coarseHidden0, coarseHidden1], true)) coarse_w2;
    typeof(builder.parameter!(float, v256_1)([coarseHidden1], true)) coarse_b2;
    typeof(builder.parameter!(float, v256_1, v8)([coarseHidden1, coarseOutputSize], true)) coarse_w3;
    typeof(builder.parameter!(float, v8)([coarseOutputSize], true)) coarse_b3;
    
    // Fine network sizes from config
    enum fineInputSize = FineConfig.inputSize;        // 44 (8 state + 36 pos_enc)
    enum fineHidden0 = FineConfig.hiddenSizes[0];     // 32
    enum fineHidden1 = FineConfig.hiddenSizes[1];     // 32
    enum fineOutputSize = FineConfig.outputSize;      // 3
    
    // Fine network value enums
    enum v44 = value(fineInputSize);
    enum v32_0 = value(fineHidden0);
    enum v32_1 = value(fineHidden1);
    enum v3 = value(fineOutputSize);
    
    typeof(builder.parameter!(float, v44, v32_0)([fineInputSize, fineHidden0], true)) fine_w1;
    typeof(builder.parameter!(float, v32_0)([fineHidden0], true)) fine_b1;
    typeof(builder.parameter!(float, v32_0, v32_1)([fineHidden0, fineHidden1], true)) fine_w2;
    typeof(builder.parameter!(float, v32_1)([fineHidden1], true)) fine_b2;
    typeof(builder.parameter!(float, v32_1, v3)([fineHidden1, fineOutputSize], true)) fine_w3;
    typeof(builder.parameter!(float, v3)([fineOutputSize], true)) fine_b3;
    
    AdamW optimizer;
    
    this(Backend backend) {
        this.backend = backend;
        this.builder = TypedBuilder(backend);
        
        // Initialize coarse parameters
        mixin(generateParamInits!CoarseConfig("coarse"));
        
        // Initialize fine parameters  
        mixin(generateParamInits!FineConfig("fine"));
        
        initializeWeights();
        // AdamW tuned for high-frequency features (checkerboard edges):
        // - Higher lr (10x): Adam's adaptive scaling needs more headroom
        // - Lower beta2 (0.99): Faster adaptation to changing gradient statistics
        // - Zero weight decay: Small network doesn't need regularization
        optimizer = new AdamW(backend, 
            0.01f,   // lr (was 0.001)
            0.9f,    // beta1 (default)
            0.99f,   // beta2 (was 0.999 - faster forgetting)
            1e-8f,   // eps (default)
            0.0f     // weightDecay (was 0.01 - disable for sharp features)
        );
    }
    
    void initializeWeights() {
        import std.random : uniform;
        import std.array : array;
        import std.range : generate, take;
        
        auto genWeights(size_t n) {
            return generate!(() => uniform(-0.1f, 0.1f)).take(n).array;
        }
        
        // Coarse stage
        mixin(generateWeightUploads!CoarseConfig("coarse"));
        
        // Fine stage
        mixin(generateWeightUploads!FineConfig("fine"));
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
     * Coarse forward pass: pos_enc → state vector (bounded by tanh)
     * Architecture: from config (e.g., 36 → 256 → 256 → 8)
     * 
     * Uses compile-time recursion to build the computation graph
     */
    auto forwardCoarse(Input)(Input input, size_t batchSize) {
        return forwardNetwork!CoarseConfig(input, batchSize, "coarse", true);
    }
    
    /**
     * Generic forward pass for any network configuration
     * Params:
     *   input = Input tensor
     *   batchSize = Batch size for broadcasting biases
     *   prefix = Parameter name prefix ("coarse" or "fine")
     *   useTanh = Whether to use tanh on output (for bounded state vectors)
     */
    auto forwardNetwork(alias Config)(Input)(Input input, size_t batchSize, string prefix, bool useTanh) {
        // Start with input
        auto activation = input;
        
        // Process each hidden layer
        static foreach (layerIdx; 0 .. Config.hiddenSizes.length) {{
            // Get weight and bias for this layer
            mixin(format!"auto w = %s_w%d;"(prefix, layerIdx + 1));
            mixin(format!"auto b = %s_b%d;"(prefix, layerIdx + 1));
            
            // Forward pass: h = relu(x @ w + b)
            auto h = builder.matmul(activation, w);
            auto b_broadcast = builder.broadcast!(float, 0, vBatch)(b, batchSize);
            auto h_biased = builder.add(h, b_broadcast);
            activation = builder.relu(h_biased);
        }}
        
        // Final output layer
        mixin(format!"auto w_out = %s_w%d;"(prefix, Config.hiddenSizes.length + 1));
        mixin(format!"auto b_out = %s_b%d;"(prefix, Config.hiddenSizes.length + 1));
        
        auto output = builder.matmul(activation, w_out);
        auto b_out_broadcast = builder.broadcast!(float, 0, vBatch)(b_out, batchSize);
        auto output_biased = builder.add(output, b_out_broadcast);
        
        // Apply final activation
        static if (useTanh) {
            return builder.tanh(output_biased);  // Bound to [-1,1]
        } else {
            return builder.sigmoid(output_biased);  // Bound to [0,1]
        }
    }
    
    /**
     * Fine forward pass: [state, pos_enc] → RGB 
     * Architecture: from config (e.g., 44 → 32 → 32 → 3)
     */
    auto forwardFine(ConcatInput)(ConcatInput concatenated, size_t batchSize) {
        return forwardNetwork!FineConfig(concatenated, batchSize, "fine", false);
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
    void train(float[] positions, float[] targets, size_t batchSize, float[3] cameraPos) {
        import std.random : uniform;
        import std.algorithm : map;
        import std.range : iota;
        import std.array : array;
        
        // Create jittered positions for coarse stage (offset by random amount)
        float[] jitteredPositions = new float[positions.length];
        float jitterScale = 0.1f;  // Jitter to force coarse network to learn smooth features
        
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
        
        // Distance-based weighting: prioritize closer points (capped at 1.0)
        import std.algorithm : min, max;
        import std.math : sqrt;
        float[] distanceWeights = new float[batchSize * 3];
        foreach (i; 0 .. batchSize) {
            float dx = positions[i * 3 + 0] - cameraPos[0];
            float dy = positions[i * 3 + 1] - cameraPos[1];
            float dz = positions[i * 3 + 2] - cameraPos[2];
            float dist = sqrt(dx * dx + dy * dy + dz * dz);
            // Inverse distance weighting: closer = higher weight, capped at 1.0
            // Points within 5 units get full weight, farther points get 5/dist
            float weight = min(1.0f, 5.0f / max(dist, 1.0f));
            distanceWeights[i * 3 + 0] = weight;
            distanceWeights[i * 3 + 1] = weight;
            distanceWeights[i * 3 + 2] = weight;
        }
        
        auto weightParam = builder.parameter!(float, vBatch, v3)([batchSize, 3], false);
        builder.upload(weightParam, distanceWeights);
        auto weightedError = builder.mul(squaredError, weightParam);
        
        // Sum to get total loss (GPU-side reduction)
        auto sumPerColor = builder.sum!0(weightedError);  // (batch, 3) -> (3,)
        auto totalLossNode = builder.sum!0(sumPerColor); // (3,) -> (1,)
        
        auto eval = new Evaluator(backend, totalLossNode.node);
        auto lossView = eval.materialize();
        auto lossData = backend.downloadFloats(lossView);
        
        float avgLoss = lossData[0] / (batchSize * 3);
        writefln!"Loss: %.6f"(avgLoss);
        
        eval.backward();
        
        // Collect all parameters for optimization
        import opgraph : Node;
        Node*[] params;
        mixin(generateParamList!CoarseConfig("coarse"));
        mixin(generateParamList!FineConfig("fine"));
        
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
        
        auto result = backend.downloadFloats(resultView);
        eval.cleanup();
        return result;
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
        
        auto result = backend.downloadFloats(resultView);
        eval.cleanup();
        return result;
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
 * Generate training samples at ray hit points from current camera
 * Samples shaded colors using path tracing (random bounce rays)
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
            
            // CPU ray trace to find hit point
            HitInfo hit = traceRay(groundTruth, ro, rd);
            
            // Store hit position
            positions[i * 3 + 0] = hit.point.x;
            positions[i * 3 + 1] = hit.point.y;
            positions[i * 3 + 2] = hit.point.z;
            
            // Compute shaded color using path tracing
            // shade() averages multiple samples internally to reduce variance
            Vec3 color = shade(groundTruth, hit, samples: 32);
            
            targets[i * 3 + 0] = color.x;
            targets[i * 3 + 1] = color.y;
            targets[i * 3 + 2] = color.z;
        }
    }
    
    /**
     * CPU ray trace using analytical intersection
     */
    private static HitInfo traceRay(Scene scene, Vec3 ro, Vec3 rd, float maxDist = float.infinity) {
        return scene.trace(Ray(ro, rd), 0.001f, maxDist);
    }
}
