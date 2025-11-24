/**
 * Neural network for learning SDF and color functions
 */
module mlp;

import vec3;
import backend;
import builder;
import symbolic;
import evaluator;
import optimizer;
import scene;
import camera;

/**
 * MLP that learns to predict [sdf, r, g, b] from [x, y, z]
 */
class SceneMLP {
    Backend backend;
    TypedBuilder builder;
    
    // Network: 3 -> 64 -> 64 -> 4
    enum v3 = value(3);    // input: xyz
    enum v64 = value(64);  // hidden
    enum v4 = value(4);    // output: sdf + rgb
    enum vBatch = value("batch");
    
    // Parameters
    typeof(builder.parameter!(float, v3, v64)([3, 64], true)) w1;
    typeof(builder.parameter!(float, v64)([64], true)) b1;
    typeof(builder.parameter!(float, v64, v64)([64, 64], true)) w2;
    typeof(builder.parameter!(float, v64)([64], true)) b2;
    typeof(builder.parameter!(float, v64, v4)([64, 4], true)) w3;
    typeof(builder.parameter!(float, v4)([4], true)) b3;
    
    SGD optimizer;
    
    this(Backend backend) {
        this.backend = backend;
        this.builder = TypedBuilder(backend);
        
        // Initialize parameters
        w1 = builder.parameter!(float, v3, v64)([3, 64], true);
        b1 = builder.parameter!(float, v64)([64], true);
        w2 = builder.parameter!(float, v64, v64)([64, 64], true);
        b2 = builder.parameter!(float, v64)([64], true);
        w3 = builder.parameter!(float, v64, v4)([64, 4], true);
        b3 = builder.parameter!(float, v4)([4], true);
        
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
        
        builder.upload(w1, genWeights(3 * 64));
        builder.upload(b1, genWeights(64));
        builder.upload(w2, genWeights(64 * 64));
        builder.upload(b2, genWeights(64));
        builder.upload(w3, genWeights(64 * 4));
        builder.upload(b3, genWeights(4));
    }
    
    // Forward pass
    auto forward(Input)(Input positions, size_t batchSize) {
        auto h1 = builder.matmul(positions, w1);
        auto b1_broadcast = builder.broadcast!(float, 0, vBatch)(b1, batchSize);
        auto h1b = builder.add(h1, b1_broadcast);
        auto a1 = builder.relu(h1b);
        
        auto h2 = builder.matmul(a1, w2);
        auto b2_broadcast = builder.broadcast!(float, 0, vBatch)(b2, batchSize);
        auto h2b = builder.add(h2, b2_broadcast);
        auto a2 = builder.relu(h2b);
        
        auto output = builder.matmul(a2, w3);
        auto b3_broadcast = builder.broadcast!(float, 0, vBatch)(b3, batchSize);
        return builder.add(output, b3_broadcast);
    }
    
    // Train on samples: positions (N, 3) -> targets (N, 4)
    void train(float[] positions, float[] targets, size_t batchSize) {
        auto posParam = builder.parameter!(float, vBatch, v3)([batchSize, 3], false);
        builder.upload(posParam, positions);
        
        auto targetParam = builder.parameter!(float, vBatch, v4)([batchSize, 4], false);
        builder.upload(targetParam, targets);
        
        auto pred = forward(posParam, batchSize);
        auto diff = builder.sub(pred, targetParam);
        auto loss = builder.mul(diff, diff);
        
        auto eval = new Evaluator(backend, loss.node);
        eval.materialize();
        eval.backward();
        
        optimizer.step([w1.node, b1.node, w2.node, b2.node, w3.node, b3.node]);
        optimizer.zeroGrad([w1.node, b1.node, w2.node, b2.node, w3.node, b3.node]);
    }
    
    // Predict single point
    float predictSDF(Vec3 pos) {
        float[3] posArray = [pos.x, pos.y, pos.z];
        auto result = predict(posArray, 1);
        return result[0];
    }
    
    Vec3 predictColor(Vec3 pos) {
        float[3] posArray = [pos.x, pos.y, pos.z];
        auto result = predict(posArray, 1);
        return Vec3(result[1], result[2], result[3]);
    }
    
    // Batch prediction
    private float[] predict(float[] positions, size_t batchSize) {
        auto posParam = builder.parameter!(float, vBatch, v3)([batchSize, 3], false);
        builder.upload(posParam, positions);
        
        auto pred = forward(posParam, batchSize);
        auto eval = new Evaluator(backend, pred.node);
        auto resultView = eval.materialize();
        
        // Download from the materialized buffer (batch x 4 floats)
        auto bytes = backend.download(resultView.buffer, batchSize * 4 * float.sizeof);
        return cast(float[])bytes;
    }
}

/**
 * Generate training samples along rays from current camera
 */
struct TrainingSampler {
    static void sampleAlongRays(
        Scene groundTruth,
        Camera camera,
        int width, int height,
        int numSamples,
        out float[] positions,
        out float[] targets
    ) {
        import std.random : uniform;
        import std.math : PI, cos, sin, tan;
        
        positions.length = numSamples * 3;
        targets.length = numSamples * 4;
        
        foreach (i; 0 .. numSamples) {
            // Random pixel in current view
            int x = uniform(0, width);
            int y = uniform(0, height);
            
            // Convert to NDC
            float u = (cast(float)x / cast(float)width) * 2.0f - 1.0f;
            float v = (cast(float)y / cast(float)height) * 2.0f - 1.0f;
            u *= cast(float)width / cast(float)height;
            v = -v;
            
            // Ray direction
            float yawRad = camera.yaw * PI / 180.0f;
            float pitchRad = camera.pitch * PI / 180.0f;
            
            Vec3 forward = Vec3(
                cos(pitchRad) * cos(yawRad),
                sin(pitchRad),
                cos(pitchRad) * sin(yawRad)
            );
            
            Vec3 right = forward.cross(Vec3(0, 1, 0)).normalized();
            Vec3 up = right.cross(forward);
            
            float fov = 90.0f;
            float fovScale = tan(fov * PI / 180.0f / 2.0f);
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            Vec3 ro = Vec3(camera.position[0], camera.position[1], camera.position[2]);
            
            // Sample at random distance along ray (bias towards near camera)
            float t = uniform(0.1f, 10.0f);
            Vec3 pos = ro + rd * t;
            
            // Get ground truth
            float sdf = groundTruth.sdf(pos);
            Vec3 color = groundTruth.color(pos);
            
            // Store
            positions[i * 3 + 0] = pos.x;
            positions[i * 3 + 1] = pos.y;
            positions[i * 3 + 2] = pos.z;
            
            targets[i * 4 + 0] = sdf;
            targets[i * 4 + 1] = color.x;
            targets[i * 4 + 2] = color.y;
            targets[i * 4 + 3] = color.z;
        }
    }
}
