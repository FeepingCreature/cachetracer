/**
 * CPU Raytracer with scene graph hierarchy.
 * GPU is reserved for AI workload.
 */
module app;

import std.stdio;
import std.math;
import std.string;
import core.stdc.stdlib : exit;
import std.parallelism : parallel;
import std.range : iota;
import std.datetime.stopwatch : StopWatch, AutoStart;
import core.time : Duration;
import core.thread : Thread;

// Import C headers via ImportC
import glfw;
import gl;

// Local modules
import vec3;
import scene;
import camera;
import mlp;
import backend;
import glbackend;
import builder;
import gl;
import shaders;

// Window state (replaces __gshared globals)
class WindowState {
    Camera camera;
    double lastX = 400.0;
    double lastY = 300.0;
    bool firstMouse = true;
    bool mouseCaptured = false;
    
    // Pending mouse movement (processed in main loop)
    double pendingMouseX = 0.0;
    double pendingMouseY = 0.0;
    
    this() {
        camera = new Camera();
    }
}


extern(C) void mouseCallback(GLFWwindow* window, double xpos, double ypos) {
    auto state = cast(WindowState)glfwGetWindowUserPointer(window);
    if (state is null || !state.mouseCaptured) return;
    
    if (state.firstMouse) {
        state.lastX = xpos;
        state.lastY = ypos;
        state.firstMouse = false;
        return;
    }
    
    double xoffset = xpos - state.lastX;
    double yoffset = ypos - state.lastY;
    state.lastX = xpos;
    state.lastY = ypos;
    
    // Store deltas for processing in main loop (don't call D functions from C callback)
    state.pendingMouseX += xoffset;
    state.pendingMouseY += yoffset;
}

extern(C) void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    auto state = cast(WindowState)glfwGetWindowUserPointer(window);
    if (state is null) return;
    
    // Toggle mouse capture on left click (button 0 = left button)
    if (button == GLFW_MOUSE_BUTTON_1 && action == GLFW_PRESS) {
        state.mouseCaptured = !state.mouseCaptured;
        
        if (state.mouseCaptured) {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
            state.firstMouse = true;  // Reset on capture to avoid jump
        } else {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
    }
}

// Global flag for MLP toggle (accessed from callback)
__gshared bool g_useMLPRendering = false;

extern(C) void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, GL_TRUE);
    }
    if (key == GLFW_KEY_T && action == GLFW_PRESS) {
        g_useMLPRendering = !g_useMLPRendering;
        import core.stdc.stdio : printf;
        printf("Rendering mode: %s\n", g_useMLPRendering ? "MLP".ptr : "Ground Truth".ptr);
    }
}

/**
 * Training thread - runs MLP training in parallel with rendering.
 * Uses a shared OpenGL context so weight buffers are directly accessible.
 * No synchronization needed - rendering reads weights, training writes them.
 * Worst case: a frame sees partially-updated weights (free regularization!).
 */
class TrainingThread : Thread {
    private GLFWwindow* trainingWindow;
    private Scene scene;
    private WindowState state;
    private TwoStageMLP mlp;
    private bool running = true;
    
    this(GLFWwindow* mainWindow, Scene scene, WindowState state, TwoStageMLP mlp) {
        this.scene = scene;
        this.state = state;
        this.mlp = mlp;
        
        // Create hidden window with shared GL context
        // The shared context allows both threads to access the same buffer objects
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        this.trainingWindow = glfwCreateWindow(1, 1, "Training Context", null, mainWindow);
        glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);  // Reset for future windows
        
        if (this.trainingWindow is null) {
            throw new Exception("Failed to create shared GL context for training thread");
        }
        
        super(&run);
    }
    
    void stop() {
        running = false;
    }
    
    void cleanup() {
        if (trainingWindow !is null) {
            glfwDestroyWindow(trainingWindow);
            trainingWindow = null;
        }
    }
    
    private void run() {
        // Make shared context current on this thread
        glfwMakeContextCurrent(trainingWindow);
        
        writeln("Training thread started (async)");
        
        while (running) {
            // Sample hit points using current camera position
            // Camera may be slightly stale - that's fine, adds variety to training
            float[] trainPos, trainTargets;
            TrainingSampler.sampleHitPoints(scene, state.camera, 2048, trainPos, trainTargets);
            mlp.train(trainPos, trainTargets, 2048);
        }
        
        glfwMakeContextCurrent(null);
        writeln("Training thread stopped");
    }
}

/**
 * CPU raymarcher - sphere traces the scene
 */
float raymarch(Scene scene, Vec3 ro, Vec3 rd, float maxDist = 100.0f) {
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

/**
 * Render a single pixel (ground truth)
 */
Vec3 renderPixelGroundTruth(Scene scene, Camera camera, int width, int height, int x, int y) {
    // Convert pixel to normalized device coordinates
    float u = (cast(float)x / cast(float)width) * 2.0f - 1.0f;
    float v = (cast(float)y / cast(float)height) * 2.0f - 1.0f;
    u *= cast(float)width / cast(float)height;  // Aspect ratio correction
    v = -v;  // Flip Y
    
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
    
    // Ray direction with FOV
    float fov = 90.0f;
    float fovScale = tan(fov * PI / 180.0f / 2.0f);
    Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
    
    // Ray origin
    Vec3 ro = Vec3(camera.position[0], camera.position[1], camera.position[2]);
    
    // Raymarch with ground truth
    float t = raymarch(scene, ro, rd);
    
    if (t > 0.0f) {
        Vec3 hitPos = ro + rd * t;
        return scene.color(hitPos);
    } else {
        return Vec3(0.5f, 0.7f, 1.0f);  // Sky
    }
}

/**
 * Fragment shader rendering: CPU raymarch → Coarse compute shader → Fine fragment shader
 * 
 * Pipeline:
 * 1. CPU: Sophisticated raymarching (POVRay-style) → hit positions
 * 2. GPU Coarse: Read hit positions, run coarse MLP → state vectors (64x64)
 * 3. GPU Fine: Sample state + exact hit position, run fine MLP → RGB per pixel
 */
void renderFrameFragmentShader(
    TwoStageMLP mlp,
    Scene scene,
    Camera camera,
    int width, int height,
    GLuint coarseProgram,
    GLuint fineProgram,
    GLuint stateTexture1, GLuint stateTexture2,
    GLuint hitPosTexture,
    GLuint vao
) {
    auto glBackend = cast(GLBackend)mlp.backend;
    assert(glBackend !is null);
    
    // === CPU RAYMARCHING: The sophisticated part happens here! ===
    
    // Camera setup for raymarching
    import std.math : PI, cos, sin, tan;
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
    float aspectRatio = cast(float)width / cast(float)height;
    
    // Raymarch ALL pixels on CPU (this is where the magic happens!)
    // In the future, this can be cone tracing, path tracing, etc.
    float[] hitPositions = new float[width * height * 3];
    
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            float u = (cast(float)x / cast(float)width) * 2.0f - 1.0f;
            float v = (cast(float)y / cast(float)height) * 2.0f - 1.0f;
            u *= aspectRatio;
            v = -v;
            
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            
            // CPU raymarch - can use any algorithm we want!
            float t = raymarch(scene, ro, rd);
            
            // Flip Y to match OpenGL texture coordinates (0,0 at bottom-left)
            int flippedY = height - 1 - y;
            int idx = (flippedY * width + x) * 3;
            if (t > 0.0f) {
                Vec3 hitPos = ro + rd * t;
                hitPositions[idx + 0] = hitPos.x;
                hitPositions[idx + 1] = hitPos.y;
                hitPositions[idx + 2] = hitPos.z;
            } else {
                // Sky - far point
                Vec3 farPos = ro + rd * 100.0f;
                hitPositions[idx + 0] = farPos.x;
                hitPositions[idx + 1] = farPos.y;
                hitPositions[idx + 2] = farPos.z;
            }
        }
    }
    
    // Upload hit positions to GPU texture
    glBindTexture(GL_TEXTURE_2D, hitPosTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, width, height, 0, GL_RGB, GL_FLOAT, hitPositions.ptr);
    
    // Get MLP weight buffer handles
    GLuint coarseW1 = glBackend.getGLHandle(mlp.coarse_w1.node.data.buffer);
    GLuint coarseB1 = glBackend.getGLHandle(mlp.coarse_b1.node.data.buffer);
    GLuint coarseW2 = glBackend.getGLHandle(mlp.coarse_w2.node.data.buffer);
    GLuint coarseB2 = glBackend.getGLHandle(mlp.coarse_b2.node.data.buffer);
    GLuint coarseW3 = glBackend.getGLHandle(mlp.coarse_w3.node.data.buffer);
    GLuint coarseB3 = glBackend.getGLHandle(mlp.coarse_b3.node.data.buffer);
    
    GLuint fineW1 = glBackend.getGLHandle(mlp.fine_w1.node.data.buffer);
    GLuint fineB1 = glBackend.getGLHandle(mlp.fine_b1.node.data.buffer);
    GLuint fineW2 = glBackend.getGLHandle(mlp.fine_w2.node.data.buffer);
    GLuint fineB2 = glBackend.getGLHandle(mlp.fine_b2.node.data.buffer);
    GLuint fineW3 = glBackend.getGLHandle(mlp.fine_w3.node.data.buffer);
    GLuint fineB3 = glBackend.getGLHandle(mlp.fine_b3.node.data.buffer);
    
    // === COARSE PASS: Compute shader reads hit positions, runs MLP, outputs state ===
    
    glUseProgram(coarseProgram);
    
    // Bind hit position texture as input (CPU raymarching result)
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hitPosTexture);
    glUniform1i(glGetUniformLocation(coarseProgram, "hitPosTexture"), 0);
    
    // Bind state textures as image outputs
    glBindImageTexture(0, stateTexture1, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glBindImageTexture(1, stateTexture2, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    
    // Bind MLP weight SSBOs
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, coarseW1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, coarseB1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, coarseW2);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, coarseB2);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, coarseW3);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, coarseB3);
    
    // Dispatch compute shader (64x64 / 8x8 = 8x8 workgroups)
    enum coarseRes = 64;
    glDispatchCompute(coarseRes / 8, coarseRes / 8, 1);
    
    // Wait for compute shader to finish
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    
    // === FINE PASS: Fragment shader reads state + hit pos, runs MLP, outputs RGB ===
    
    glUseProgram(fineProgram);
    
    // Bind state textures as samplers (use NEAREST filtering!)
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, stateTexture1);
    glUniform1i(glGetUniformLocation(fineProgram, "stateTexture1"), 0);
    
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, stateTexture2);
    glUniform1i(glGetUniformLocation(fineProgram, "stateTexture2"), 1);
    
    // Bind hit position texture (CPU raymarching result)
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, hitPosTexture);
    glUniform1i(glGetUniformLocation(fineProgram, "hitPosTexture"), 2);
    
    // Bind fine MLP weight SSBOs
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, fineW1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, fineB1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, fineW2);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, fineB2);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, fineW3);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, fineB3);
    
    // Draw fullscreen quad
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    
    // Unbind SSBOs to prevent state leakage to training pass
    foreach (i; 0 .. 12) {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, 0);
    }
}

/**
 * OLD Two-stage rendering: coarse MLP at low res, fine shader per-pixel
 * Stage 1: CPU raymarches at low res, MLP outputs state vectors
 * Stage 2: TODO - fragment shader with inline fine MLP
 */
void renderFrameTwoStageOld(TwoStageMLP mlp, Scene scene, Camera camera, int width, int height, ubyte[] pixels, GLuint texture) {
    // For now, just render coarse tiles as a proof of concept
    // TODO: Next step is to add fragment shader with fine MLP
    
    auto sw = StopWatch(AutoStart.yes);
    Duration coarseRaymarchTime, coarseMLPTime, fineRaymarchTime, posEncTime, concatTime, fineMLPTime, gpuTransferTime;
    
    enum coarseRes = 64;  // Fixed coarse resolution
    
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
    float aspectRatio = cast(float)width / cast(float)height;
    
    // Coarse pass: raymarch at low resolution to get average positions per tile
    sw.reset();
    sw.start();
    
    float[] coarsePositions = new float[coarseRes * coarseRes * 3];
    int coarseHits = 0;
    
    foreach (ty; 0 .. coarseRes) {
        foreach (tx; 0 .. coarseRes) {
            // Sample center of tile
            float u = (cast(float)tx / cast(float)coarseRes) * 2.0f - 1.0f;
            float v = (cast(float)ty / cast(float)coarseRes) * 2.0f - 1.0f;
            u *= aspectRatio;
            v = -v;
            
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            float t = raymarch(scene, ro, rd);
            
            int idx = (ty * coarseRes + tx) * 3;
            if (t > 0.0f) {
                Vec3 hitPos = ro + rd * t;
                coarsePositions[idx + 0] = hitPos.x;
                coarsePositions[idx + 1] = hitPos.y;
                coarsePositions[idx + 2] = hitPos.z;
                coarseHits++;
            } else {
                // Sky - use far point
                Vec3 farPos = ro + rd * 100.0f;
                coarsePositions[idx + 0] = farPos.x;
                coarsePositions[idx + 1] = farPos.y;
                coarsePositions[idx + 2] = farPos.z;
            }
        }
    }
    
    coarseRaymarchTime = sw.peek();
    
    // Predict state vectors for all coarse tiles
    sw.reset();
    sw.start();
    auto stateVectors = mlp.predictCoarse(coarsePositions, coarseRes * coarseRes);
    coarseMLPTime = sw.peek();
    
    // Fine pass: raymarch at full resolution and run fine MLP
    sw.reset();
    sw.start();
    
    float[] finePositions;
    float[] concatenatedInputs;  // [state, pos_enc] for each pixel
    int[] pixelIndices;  // Map from batch index to pixel index
    
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            // Raymarch at exact pixel position
            float u = (cast(float)x / cast(float)width) * 2.0f - 1.0f;
            float v = (cast(float)y / cast(float)height) * 2.0f - 1.0f;
            u *= aspectRatio;
            v = -v;
            
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            float t = raymarch(scene, ro, rd);
            
            Vec3 hitPos;
            if (t > 0.0f) {
                hitPos = ro + rd * t;
            } else {
                hitPos = ro + rd * 100.0f;  // Sky - far point
            }
            
            finePositions ~= hitPos.x;
            finePositions ~= hitPos.y;
            finePositions ~= hitPos.z;
            
            pixelIndices ~= y * width + x;
        }
    }
    
    fineRaymarchTime = sw.peek();
    
    // Build concatenated input: [state, pos_enc] for each pixel
    // Note: Positional encoding is now done on GPU, so we just need state vectors
    sw.reset();
    sw.start();
    
    // Split fine positions for GPU encoding
    float[] xFine, yFine, zFine;
    TwoStageMLP.splitPositions(finePositions, width * height, xFine, yFine, zFine);
    
    posEncTime = sw.peek();
    sw.reset();
    sw.start();
    
    // Upload and encode on GPU
    import evaluator;
    import symbolic : value;
    auto xParamFine = mlp.builder.parameter!(float, mlp.vBatch, value(1))([width * height, 1], false);
    auto yParamFine = mlp.builder.parameter!(float, mlp.vBatch, value(1))([width * height, 1], false);
    auto zParamFine = mlp.builder.parameter!(float, mlp.vBatch, value(1))([width * height, 1], false);
    mlp.builder.upload(xParamFine, xFine);
    mlp.builder.upload(yParamFine, yFine);
    mlp.builder.upload(zParamFine, zFine);
    
    auto encodedFineGPU = mlp.buildPositionalEncodingGPU(xParamFine, yParamFine, zParamFine, width * height);
    
    // Download encoded positions (we need to concatenate with state on CPU for now)
    auto evalEnc = new Evaluator(mlp.backend, encodedFineGPU.node);
    auto encView = evalEnc.materialize();
    auto encodedFine = cast(float[])mlp.backend.download(encView.buffer, width * height * 36 * float.sizeof);
    evalEnc.cleanup();
    
    concatenatedInputs.length = width * height * 44;  // 8 state + 36 pos_enc
    
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            int pixelIdx = y * width + x;
            
            // Map pixel to coarse tile
            int tx = (x * coarseRes) / width;
            int ty = (y * coarseRes) / height;
            int stateIdx = (ty * coarseRes + tx) * 8;
            
            int concatIdx = pixelIdx * 44;
            
            // Copy state vector (8 channels)
            concatenatedInputs[concatIdx .. concatIdx + 8] = stateVectors[stateIdx .. stateIdx + 8];
            
            // Copy position encoding (36 channels)
            int posIdx = pixelIdx * 36;
            concatenatedInputs[concatIdx + 8 .. concatIdx + 44] = encodedFine[posIdx .. posIdx + 36];
        }
    }
    
    concatTime = sw.peek();
    
    // Run fine MLP to get RGB predictions (keep on GPU!)
    sw.reset();
    sw.start();
    auto gpuResult = mlp.predictFineGPU(concatenatedInputs, width * height);
    fineMLPTime = sw.peek();
    sw.reset();
    sw.start();
    
    auto glBackend = cast(GLBackend)mlp.backend;
    assert(glBackend !is null, "TwoStageMLP requires GLBackend");
    
    // Get OpenGL buffer handle for the MLP output
    GLuint ssbo = glBackend.getGLHandle(gpuResult.buffer);
    
    // Create/resize PBO for efficient GPU-to-texture transfer
    static GLuint pbo = 0;
    static int pboWidth = 0, pboHeight = 0;
    if (pbo == 0 || pboWidth != width || pboHeight != height) {
        if (pbo != 0) glDeleteBuffers(1, &pbo);
        glGenBuffers(1, &pbo);
        pboWidth = width;
        pboHeight = height;
    }
    
    // Allocate PBO storage
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * 3 * float.sizeof, null, GL_STREAM_DRAW);
    
    // Copy from SSBO (MLP output) to PBO (pixel buffer) - all on GPU
    glBindBuffer(GL_COPY_READ_BUFFER, ssbo);
    glBindBuffer(GL_COPY_WRITE_BUFFER, pbo);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 
                        0, 0, width * height * 3 * float.sizeof);
    
    // Upload PBO to texture (asynchronous, happens on GPU)
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, width, height, 0, GL_RGB, GL_FLOAT, null);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    
    // Clean up evaluator
    gpuResult.eval.cleanup();
    
    gpuTransferTime = sw.peek();
    
    // Note: We skip filling the pixels array since we're using GPU path
    // The texture is now RGB32F (float format) instead of RGB8
    
    // Print profiling results
    writefln("Frame profile (%dx%d):", width, height);
    writefln("  Coarse raymarch:  %6.2f ms", coarseRaymarchTime.total!"usecs" / 1000.0);
    writefln("  Coarse MLP:       %6.2f ms", coarseMLPTime.total!"usecs" / 1000.0);
    writefln("  Fine raymarch:    %6.2f ms", fineRaymarchTime.total!"usecs" / 1000.0);
    writefln("  Pos encoding:     %6.2f ms", posEncTime.total!"usecs" / 1000.0);
    writefln("  Concatenation:    %6.2f ms", concatTime.total!"usecs" / 1000.0);
    writefln("  Fine MLP:         %6.2f ms", fineMLPTime.total!"usecs" / 1000.0);
    writefln("  GPU transfer:     %6.2f ms", gpuTransferTime.total!"usecs" / 1000.0);
    auto totalTime = coarseRaymarchTime + coarseMLPTime + fineRaymarchTime + posEncTime + concatTime + fineMLPTime + gpuTransferTime;
    writefln("  TOTAL:            %6.2f ms", totalTime.total!"usecs" / 1000.0);
}

/**
 * Render entire frame using MLP colors + CPU raymarching (original single-stage)
 */
void renderFrameMLP(SceneMLP mlp, Scene scene, Camera camera, int width, int height, ubyte[] pixels) {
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
    float aspectRatio = cast(float)width / cast(float)height;
    
    // CPU raymarch all pixels to get hit positions
    float[] hitPositions;
    int[] pixelIndices;  // Maps hit index -> pixel index
    int numHits = 0;
    
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            float u = (cast(float)x / cast(float)width) * 2.0f - 1.0f;
            float v = (cast(float)y / cast(float)height) * 2.0f - 1.0f;
            u *= aspectRatio;
            v = -v;
            
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            
            // CPU raymarch (fast and cache-friendly!)
            float t = raymarch(scene, ro, rd);
            
            if (t > 0.0f) {
                // Hit - add to batch
                Vec3 hitPos = ro + rd * t;
                hitPositions ~= hitPos.x;
                hitPositions ~= hitPos.y;
                hitPositions ~= hitPos.z;
                pixelIndices ~= y * width + x;
                numHits++;
            }
        }
    }
    
    // Batch evaluate MLP for all hit points (one call!)
    float[] colors;
    if (numHits > 0) {
        colors = mlp.predictBatch(hitPositions, numHits);
    }
    
    // Fill pixel buffer
    // Initialize all to sky color
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            int flippedY = height - 1 - y;
            int pixelIdx = (flippedY * width + x) * 3;
            
            pixels[pixelIdx + 0] = cast(ubyte)(0.5f * 255.0f);
            pixels[pixelIdx + 1] = cast(ubyte)(0.7f * 255.0f);
            pixels[pixelIdx + 2] = cast(ubyte)(1.0f * 255.0f);
        }
    }
    
    // Write hit colors
    foreach (i; 0 .. numHits) {
        int pixelIdx = pixelIndices[i];
        int x = pixelIdx % width;
        int y = pixelIdx / width;
        int flippedY = height - 1 - y;
        int offset = (flippedY * width + x) * 3;
        
        pixels[offset + 0] = cast(ubyte)(colors[i * 3 + 0] * 255.0f);
        pixels[offset + 1] = cast(ubyte)(colors[i * 3 + 1] * 255.0f);
        pixels[offset + 2] = cast(ubyte)(colors[i * 3 + 2] * 255.0f);
    }
}

/**
 * Render entire frame on CPU (ground truth)
 */
void renderFrameGroundTruth(Scene scene, Camera camera, int width, int height, ubyte[] pixels) {
    // Parallel rendering by rows
    foreach (y; parallel(iota(height))) {
        foreach (x; 0 .. width) {
            Vec3 color = renderPixelGroundTruth(scene, camera, width, height, x, y);
            
            // Convert to RGB bytes (flip Y for OpenGL)
            int flippedY = height - 1 - y;
            int idx = (flippedY * width + x) * 3;
            
            pixels[idx + 0] = cast(ubyte)(color.x * 255.0f);
            pixels[idx + 1] = cast(ubyte)(color.y * 255.0f);
            pixels[idx + 2] = cast(ubyte)(color.z * 255.0f);
        }
    }
}

GLuint compileShader(GLenum type, const(char)* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, null);
    glCompileShader(shader);
    
    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char[512] infoLog;
        glGetShaderInfoLog(shader, 512, null, infoLog.ptr);
        writeln("Shader compilation failed: ", infoLog);
        exit(1);
    }
    
    return shader;
}

GLuint createShaderProgram(const(char)* vertexSource, const(char)* fragmentSource) {
    GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexSource);
    GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    
    GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);
    glLinkProgram(program);
    
    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char[512] infoLog;
        glGetProgramInfoLog(program, 512, null, infoLog.ptr);
        writeln("Program linking failed: ", infoLog);
        exit(1);
    }
    
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
    
    return program;
}

GLuint createComputeProgram(const(char)* computeSource) {
    GLuint computeShader = compileShader(GL_COMPUTE_SHADER, computeSource);
    
    GLuint program = glCreateProgram();
    glAttachShader(program, computeShader);
    glLinkProgram(program);
    
    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char[512] infoLog;
        glGetProgramInfoLog(program, 512, null, infoLog.ptr);
        writeln("Compute program linking failed: ", infoLog);
        exit(1);
    }
    
    glDeleteShader(computeShader);
    
    return program;
}

/**
 * Upload camera uniforms to shader
 */
void uploadCameraUniforms(GLuint program, Camera camera, int width, int height) {
    import std.math : PI, cos, sin, tan;
    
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
    float aspectRatio = cast(float)width / cast(float)height;
    
    glUseProgram(program);
    
    GLint loc;
    loc = glGetUniformLocation(program, "cameraPos");
    glUniform3f(loc, camera.position[0], camera.position[1], camera.position[2]);
    
    loc = glGetUniformLocation(program, "cameraForward");
    glUniform3f(loc, forward.x, forward.y, forward.z);
    
    loc = glGetUniformLocation(program, "cameraRight");
    glUniform3f(loc, right.x, right.y, right.z);
    
    loc = glGetUniformLocation(program, "cameraUp");
    glUniform3f(loc, up.x, up.y, up.z);
    
    loc = glGetUniformLocation(program, "fovScale");
    glUniform1f(loc, fovScale);
    
    loc = glGetUniformLocation(program, "aspectRatio");
    glUniform1f(loc, aspectRatio);
}

void main()
{
    writeln("CPU Raytracer starting...");
    
    // Initialize GLFW
    if (!glfwInit()) {
        writeln("Failed to initialize GLFW");
        exit(1);
    }
    
    // Request OpenGL 3.3 core profile
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    
    // Create window
    immutable int initialWidth = 800;
    immutable int initialHeight = 600;
    GLFWwindow* window = glfwCreateWindow(initialWidth, initialHeight, "CPU SDF Raytracer", null, null);
    if (!window) {
        writeln("Failed to create GLFW window");
        glfwTerminate();
        exit(1);
    }
    
    glfwMakeContextCurrent(window);
    
    // Create window state and attach to window
    auto state = new WindowState();
    glfwSetWindowUserPointer(window, cast(void*)state);
    
    glfwSetCursorPosCallback(window, &mouseCallback);
    glfwSetMouseButtonCallback(window, &mouseButtonCallback);
    glfwSetKeyCallback(window, &keyCallback);
    
    // Enable raw mouse motion if supported (applied when cursor is captured)
    if (glfwRawMouseMotionSupported()) {
        glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
    }
    
    writeln("OpenGL Version: ", (cast(const(char)*)glGetString(GL_VERSION)).fromStringz);
    
    // Simple shaders that just blit a texture
    const vertexShaderSource = q{
        #version 330 core
        layout (location = 0) in vec2 aPos;
        layout (location = 1) in vec2 aTexCoord;
        out vec2 TexCoord;
        void main() {
            TexCoord = aTexCoord;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
    }.toStringz;
    
    const fragmentShaderSource = q{
        #version 330 core
        in vec2 TexCoord;
        out vec4 FragColor;
        uniform sampler2D screenTexture;
        void main() {
            FragColor = texture(screenTexture, TexCoord);
        }
    }.toStringz;
    
    GLuint shaderProgram = createShaderProgram(vertexShaderSource, fragmentShaderSource);
    
    // Fullscreen quad vertices with texture coordinates
    float[] vertices = [
        // positions   // texCoords
        -1.0f, -1.0f,  0.0f, 0.0f,
         1.0f, -1.0f,  1.0f, 0.0f,
         1.0f,  1.0f,  1.0f, 1.0f,
        -1.0f, -1.0f,  0.0f, 0.0f,
         1.0f,  1.0f,  1.0f, 1.0f,
        -1.0f,  1.0f,  0.0f, 1.0f
    ];
    
    GLuint VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    
    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.length * float.sizeof, vertices.ptr, GL_STATIC_DRAW);
    
    // Position attribute
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * float.sizeof, cast(void*)0);
    glEnableVertexAttribArray(0);
    // TexCoord attribute
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * float.sizeof, cast(void*)(2 * float.sizeof));
    glEnableVertexAttribArray(1);
    
    // Create texture for CPU-rendered image
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    
    // Build scene
    Scene scene = new Scene();
    scene.add(new Plane(0.0f));  // Plane at y=0
    
    double lastTime = glfwGetTime();
    int frameCount = 0;
    double fpsTime = lastTime;
    
    // Initialize MLP (two-stage for performance)
    writeln("Initializing two-stage neural network...");
    auto backend = new GLBackend(useExistingContext: true);
    auto twoStageMLP = new TwoStageMLP(backend);
    
    // Start training on a separate thread with shared GL context
    // Training runs continuously, rendering reads weights without sync
    auto trainingThread = new TrainingThread(window, scene, state, twoStageMLP);
    trainingThread.start();
    
    // Compile fragment shader pipeline
    writeln("Compiling fragment shader pipeline...");
    writeln("\n=== COARSE COMPUTE SHADER ===");
    writeln(coarseComputeShader);
    writeln("=== END COARSE COMPUTE SHADER ===\n");
    
    GLuint coarseComputeProgram = createComputeProgram(coarseComputeShader.toStringz);
    
    writeln("\n=== FULLSCREEN VERTEX SHADER ===");
    writeln(fullscreenVertexShader);
    writeln("=== END FULLSCREEN VERTEX SHADER ===\n");
    
    writeln("\n=== FINE FRAGMENT SHADER ===");
    writeln(fineFragmentShader);
    writeln("=== END FINE FRAGMENT SHADER ===\n");
    
    GLuint fineFragmentProgram = createShaderProgram(
        fullscreenVertexShader.toStringz,
        fineFragmentShader.toStringz
    );
    
    // Create state textures (2 RGBA32F = 8 channels at 64x64 coarse resolution)
    enum coarseRes = 64;
    GLuint stateTexture1, stateTexture2;
    glGenTextures(1, &stateTexture1);
    glGenTextures(1, &stateTexture2);
    
    glBindTexture(GL_TEXTURE_2D, stateTexture1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, coarseRes, coarseRes, 0, GL_RGBA, GL_FLOAT, null);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);  // CRITICAL: No interpolation!
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    
    glBindTexture(GL_TEXTURE_2D, stateTexture2);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, coarseRes, coarseRes, 0, GL_RGBA, GL_FLOAT, null);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    
    // Create hit position texture (RGB32F = xyz, full resolution)
    // This stores the result of CPU raymarching - the "cached geometry"
    GLuint hitPosTexture;
    glGenTextures(1, &hitPosTexture);
    glBindTexture(GL_TEXTURE_2D, hitPosTexture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // Note: Storage allocated in render loop (size can change)
    
    bool useMLPRendering = false;  // Start with ground truth
    
    writeln("Controls: Left Click to capture mouse, WASD to move, Space/Shift for up/down, ESC to exit");
    writeln("Press T to toggle between ground truth and MLP rendering");
    writeln("Training runs asynchronously on a separate thread");
    
    // Main loop
    while (!glfwWindowShouldClose(window)) {
        // Time delta
        double currentTime = glfwGetTime();
        float deltaTime = cast(float)(currentTime - lastTime);
        lastTime = currentTime;
        
        // FPS counter
        frameCount++;
        if (currentTime - fpsTime >= 1.0) {
            writefln("FPS: %d", frameCount);
            frameCount = 0;
            fpsTime = currentTime;
        }
        
        // Process input
        state.camera.processKeyboard(window, deltaTime);
        
        // Process pending mouse movement (from callback)
        if (state.pendingMouseX != 0.0 || state.pendingMouseY != 0.0) {
            state.camera.processMouse(state.pendingMouseX, state.pendingMouseY);
            state.pendingMouseX = 0.0;
            state.pendingMouseY = 0.0;
        }
        
        // Get window size
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        
        // Skip frame if window is minimized or has zero size
        if (width <= 0 || height <= 0) {
            glfwPollEvents();
            continue;
        }
        
        glViewport(0, 0, width, height);
        
        // Training happens on separate thread - just render here!
        
        // Clear screen before rendering
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        
        // Render (use global flag for mode selection)
        useMLPRendering = g_useMLPRendering;
        if (useMLPRendering) {
            // Fragment shader pipeline: CPU raymarch → GPU MLP
            // This draws directly to the screen
            renderFrameFragmentShader(
                twoStageMLP,
                scene,  // Pass scene for CPU raymarching
                state.camera,
                width, height,
                coarseComputeProgram,
                fineFragmentProgram,
                stateTexture1, stateTexture2,
                hitPosTexture,
                VAO
            );
        } else {
            // Ground truth path: uses CPU pixel buffer
            ubyte[] pixels = new ubyte[width * height * 3];
            renderFrameGroundTruth(scene, state.camera, width, height, pixels);
            
            // Upload to texture
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, pixels.ptr);
            
            // Draw the texture to screen
            glUseProgram(shaderProgram);
            glBindTexture(GL_TEXTURE_2D, texture);
            glBindVertexArray(VAO);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    
    // Stop training thread
    trainingThread.stop();
    trainingThread.join();
    trainingThread.cleanup();
    
    // Cleanup
    glDeleteTextures(1, &texture);
    glDeleteTextures(1, &stateTexture1);
    glDeleteTextures(1, &stateTexture2);
    glDeleteTextures(1, &hitPosTexture);
    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteProgram(shaderProgram);
    glDeleteProgram(coarseComputeProgram);
    glDeleteProgram(fineFragmentProgram);
    
    glfwDestroyWindow(window);
    glfwTerminate();
    
    writeln("CPU Raytracer shutdown complete");
}
