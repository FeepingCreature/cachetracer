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
 * Batched raymarch using MLP - evaluates all rays in parallel
 * Returns array of hit distances (-1 for no hit)
 */
float[] raymarchMLPBatched(SceneMLP mlp, Vec3[] rayOrigins, Vec3[] rayDirs, int numRays, float maxDist = 100.0f) {
    float[] distances = new float[numRays];
    float[] currentT = new float[numRays];
    bool[] active = new bool[numRays];
    float[] positions = new float[](numRays * 4);
    int[] activeIndices = new int[](numRays);
    
    // Initialize all rays
    foreach (i; 0 .. numRays) {
        currentT[i] = 0.0f;
        active[i] = true;
        distances[i] = -1.0f;
    }
    
    // Raymarch iterations
    foreach (iter; 0 .. 100) {
        // Build batch of current positions for active rays
        int j = 0;
        foreach (i; 0 .. numRays) {
            if (active[i]) {
                Vec3 pos = rayOrigins[i] + rayDirs[i] * currentT[i];
                positions[j * 3 + 0] = pos.x;
                positions[j * 3 + 1] = pos.y;
                positions[j * 3 + 2] = pos.z;
                activeIndices[j] = i;
                j++;
            }
        }
        
        if (j == 0) break;  // All rays done
        
        // Evaluate SDF for all active positions in one batch
        auto results = mlp.predictBatch(positions[0 .. j * 3], j);
        
        // Update ray positions based on SDF values
        foreach (k, idx; activeIndices[0 .. j]) {
            float sdf = results[k * 4 + 0];  // First component is SDF
            
            if (sdf < 0.001f) {
                // Hit!
                distances[idx] = currentT[idx];
                active[idx] = false;
            } else if (currentT[idx] > maxDist) {
                // Miss
                active[idx] = false;
            } else {
                // Step forward
                currentT[idx] += sdf;
            }
        }
    }
    
    return distances;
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
 * Render entire frame using batched MLP raymarching
 */
void renderFrameMLP(SceneMLP mlp, Camera camera, int width, int height, ubyte[] pixels) {
    int numRays = width * height;
    Vec3[] rayOrigins = new Vec3[numRays];
    Vec3[] rayDirs = new Vec3[numRays];
    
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
    
    // Generate all rays
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            int idx = y * width + x;
            
            float u = (cast(float)x / cast(float)width) * 2.0f - 1.0f;
            float v = (cast(float)y / cast(float)height) * 2.0f - 1.0f;
            u *= aspectRatio;
            v = -v;
            
            Vec3 rd = (forward + right * (u * fovScale) + up * (v * fovScale)).normalized();
            
            rayOrigins[idx] = ro;
            rayDirs[idx] = rd;
        }
    }
    
    // Batched raymarch
    auto hitDistances = raymarchMLPBatched(mlp, rayOrigins, rayDirs, numRays);
    
    // Build hit lookup: maps ray index -> result array index
    int[] hitToResult = new int[numRays];
    foreach (i; 0 .. numRays) hitToResult[i] = -1;  // -1 = no hit
    
    float[] hitPositions;
    int hitCount = 0;
    
    foreach (i; 0 .. numRays) {
        if (hitDistances[i] > 0.0f) {
            Vec3 hitPos = rayOrigins[i] + rayDirs[i] * hitDistances[i];
            hitPositions ~= hitPos.x;
            hitPositions ~= hitPos.y;
            hitPositions ~= hitPos.z;
            hitToResult[i] = hitCount;
            hitCount++;
        }
    }
    
    // Get colors in batch
    float[] colors;
    if (hitCount > 0) {
        colors = mlp.predictBatch(hitPositions, hitCount);
    }
    
    // Fill pixels
    foreach (y; 0 .. height) {
        foreach (x; 0 .. width) {
            int idx = y * width + x;
            Vec3 color;
            
            if (hitDistances[idx] > 0.0f) {
                // Direct lookup: O(1) instead of O(n) search
                auto hitIdx = hitToResult[idx];
                if (hitIdx >= 0) {
                    // Get color from batch results (skip SDF component)
                    color = Vec3(
                        colors[hitIdx * 4 + 1],
                        colors[hitIdx * 4 + 2],
                        colors[hitIdx * 4 + 3]
                    );
                } else {
                    color = Vec3(0.5f, 0.7f, 1.0f);  // Sky (fallback)
                }
            } else {
                color = Vec3(0.5f, 0.7f, 1.0f);  // Sky
            }
            
            int flippedY = height - 1 - y;
            int pixelIdx = (flippedY * width + x) * 3;
            
            pixels[pixelIdx + 0] = cast(ubyte)(color.x * 255.0f);
            pixels[pixelIdx + 1] = cast(ubyte)(color.y * 255.0f);
            pixels[pixelIdx + 2] = cast(ubyte)(color.z * 255.0f);
        }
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
    
    // Initialize MLP
    writeln("Initializing neural network...");
    auto backend = new GLBackend(useExistingContext: true);  // GPU acceleration!
    auto mlp = new SceneMLP(backend);
    bool useMLPRendering = false;  // Start with ground truth
    
    writeln("Controls: Left Click to capture mouse, WASD to move, Space/Shift for up/down, ESC to exit");
    writeln("Press T to toggle between ground truth and MLP rendering");
    writeln("Training MLP on camera view each frame...");
    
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
        glViewport(0, 0, width, height);
        
        // Train MLP on samples from current view
        float[] trainPos, trainTargets;
        TrainingSampler.sampleAlongRays(scene, state.camera, width, height, 256, trainPos, trainTargets);
        mlp.train(trainPos, trainTargets, 256);
        
        // Allocate pixel buffer
        ubyte[] pixels = new ubyte[width * height * 3];
        
        // Render (use global flag for mode selection)
        useMLPRendering = g_useMLPRendering;
        if (useMLPRendering) {
            renderFrameMLP(mlp, state.camera, width, height, pixels);
        } else {
            renderFrameGroundTruth(scene, state.camera, width, height, pixels);
        }
        
        // Upload to texture
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, pixels.ptr);
        
        // Clear and draw
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        
        glUseProgram(shaderProgram);
        glBindTexture(GL_TEXTURE_2D, texture);
        glBindVertexArray(VAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    
    // Cleanup
    glDeleteTextures(1, &texture);
    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteProgram(shaderProgram);
    
    glfwDestroyWindow(window);
    glfwTerminate();
    
    writeln("CPU Raytracer shutdown complete");
}
